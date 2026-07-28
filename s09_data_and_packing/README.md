# s09 · 数据与 Packing —— 16384 个座位的座位表

> **本章增量**:`encode_stage1_sample`(模板编码)、`process_sample_toy`(样本处理全流程)、`pos2culen` / `pack_samples`(打包 collator)、`flex_mask_dense`(FlexAttention 谓词的稠密物化)。
> **源码锚点**:`veomni/data/multimodal/multimodal_chat_template.py` L261–L317(`Qwen2VLPretrainTemplate`)、`tasks/train_genlip_stage1.py` L186–L269(`process_sample`)、`veomni/data/data_collator.py` L118–L141(`OmniDataCollatorWithPacking`)、`veomni/utils/flex_attn_utils.py` L141–L190(flex 谓词)。

s08 的样本是手搓的。真实的 Stage 1 训练管线是:**Qwen3 tokenizer + SigLIP2 image processor(224×224 → 196 token)**,样本被打包成 `[1, 16384]` 的长序列,配 FlexAttention block mask,微批 16 条这样的序列。本章用玩具词表把这条管线原样走一遍——每一步都锚在官方源码上。

## 机制:一条样本的五道工序

官方 `process_sample` 的流水(括号内为教学版函数):

```
1. 图像 → image processor → pixel_values [1,3,224,224],数出 196 个 token
2. 模板编码(encode_stage1_sample):
     input_ids = [<|image_pad|> × 196] + caption + <|im_end|>   ← 无 vision_start/end(防 sink)
     labels    = [-100 × 196]          + caption + <|im_end|>   ← caption 和 eos 都监督
     <|image_pad|> → 哨兵 -200(tokenizer 私有 id → 框架统一表示)
3. 硬校验:image_mask.sum() == 196,不等直接丢样本(s02 实验 3 的静默丢弃教训)
4. 位置 id(s05)+ flex_indicators(文本 0 / 图像 1)
5. 洗哨兵:-200 → 记 image_mask → 填 0(s02 实验 1)
```

然后是**打包**(`pack_samples` ≙ 官方 `OmniDataCollatorWithPacking`):把 ~50 条样本的 `input_ids/labels/position_ids/...` 沿序列维拼成 `[1, 16384]`,`pixel_values` 沿 batch 维摞起,并做两件关键的小事:

- **恢复边界**:`pos2culen` 从位置 id 的回落点(每个样本的 t 轴从 0 重新起步)恢复 `cu_seqlens`——打包后不需要显式传边界,位置 id 里自带;
- **边界灭口**:`labels[:, cu_seqlens[1:-1]] = -100`。shift 之后"样本 A 的最后一个 token"会去预测"样本 B 的第一个 token",这对跨样本假监督必须打掉(实验 6)。

最后是**注意力语义**。生产训练开 `use_flex_attn: true`,掩码不再物化为 `[L, L]` 矩阵,而是一个谓词:

```python
(causal AND 同样本) OR (q是视觉 AND 同图 AND 同样本)
```

教学版把它物化成稠密布尔矩阵(`flex_mask_dense`),CPU 上可以直接喂给 s04 的注意力——**数学与 FlexAttention 完全相同,只是不省算力**。

## 跑起来

```bash
python genlip.py
```

```text
打包:8 个样本 × 19 token → 一条 [1, 152] 序列(真实训练是 ~50 个样本 → [1, 16384])
cu_seqlens   = [0, 19, 38, 57, 76, 95, 114, 133, 152]
注意力掩码   = (1, 152, 152),可见格子占 10.7%

step   1  loss = 2.8413
step 100  loss = 0.0024
step 300  loss = 0.0007
```

对比 s08(逐样本 8 次前向):同一个种子下,**loss 轨迹逐位一致**(2.8413 → 0.0024 → 0.0011 → 0.0007)。打包把 8 次前向合成 1 次,数学分毫未动——这正是 packing 的全部承诺,也是本章代码正确性的最硬证据。

## 调试实验室

**实验 1:token 显微镜。** 逐座位 dump `input_id / label / image_mask / flex / (t,h,w)`:

```text
idx input_id  label  img?  flex   t   h   w   含义
  0        0   -100  True     1   0   0   0   图像patch
 15        0   -100  True     1   0   3   3   图像patch
 16        2  'red' False     0   4   4   4   文本 'red'
 18        1 '<eos>' False    0   6   6   6   文本 '<eos>'
```

接自定义数据时先 dump 这张表逐列检查,比盯 loss 曲线猜有效率得多。

**实验 3:dense 与 flex 在 Stage 1 数据下严格等价。**

```text
逐格不同的数量 = 0 / 3249
```

**实验 4(本章最重要的发现):两条路径分叉的时刻。** 一条样本里有两张图(`[V1 T1 V2 T2]`,多轮/交错图文)时:

```text
dense(pair 隔离):                     flex(样本内 causal + 图内双向):
      a0 a1 x0 x1 b0 b1 y0 y1            a0 a1 x0 x1 b0 b1 y0 y1
  b0 |  ·  ·  ·  ·  ■  ■  ·  ·        b0 |  ■  ■  ■  ■  ■  ■  ·  ·
  y0 |  ·  ·  ·  ·  ■  ■  ■  ·        y0 |  ■  ■  ■  ■  ■  ■  ■  ·
```

flex 下第二段文本能看到前一对图文(常规 MLLM 的因果语义);dense 下每个 pair 是孤岛。**生产训练走 flex 语义;`get_hybrid_attn_mask` 是 sdpa 后备路径,在 Stage 2 多轮/多图数据上并不忠实**——拿官方模型代码关掉 flex 复现 Stage 2 时,这 16 个格子就是两次训练对不上的原因。

**实验 5:打包损失 ≡ 逐样本损失的加权平均。**

```text
逐样本损失 = ['2.838907', '2.733093', '2.758328'],有效 token 数 = [3, 3, 3]
加权平均   = 2.776776
打包损失   = 2.776776   (差 2.38e-07)
```

注意是**按 token 数加权**:CE(mean) 天然放大长 caption 样本的权重——packing 训练与 per-sample 平均的一个细微语义差别。

## 常见故障与诊断

**实验 6:忘了边界灭口。**

```text
灭口后的监督对: 'red'→'solid', 'solid'→'<eos>', 'blue'→'checker', 'checker'→'<eos>'
忘灭口的监督对: ... '<eos>'→'blue' ...   ← 多出的跨样本假监督
```

样本 1 的结尾被要求预测样本 2 的开头——模型白白花容量学"数据集排列顺序"这种噪声,而且打包顺序每个 epoch 都变,假信号还自相矛盾。Stage 1 里样本第一位是图像(label 本就 -100),这行是双保险;**文本开头的样本混进来时,它是唯一的防线**。

<details>
<summary>思考题</summary>

1. `pos2culen` 靠"t 轴回落"检测边界。构造一个会让它误判的合法样本(提示:s05 完整版 `get_rope_index` 中,图**前面**有文本的样本位置是怎么排的?)。
2. 真实训练里 packing 由动态批处理完成(装箱到 16384,装不下的进缓冲区)。如果平均样本长约 320 token,一条 16384 序列约装多少样本?一个 micro batch(16 条)、一个 global batch 呢?
3. FlexAttention 要求序列长度对齐 block size(128),padding 位置 `sample_ids=-1`。谓词里 `valid_sample = sample_ids[q] >= 0` 让 padding 的 query 行全 False——对照 s04 实验 6,这些行在 SDPA 语义下输出什么?为什么不影响训练?

</details>

## 下一章

Stage 1 的 224×224 到此收官。Stage 2 换打法:**NaViT 原生宽高比**——图不再被拉成正方形,而是按原比例缩放到 16 的倍数,切成 16~1024 个 patch 直接展平。s10 拆 `smart_resize` 的数学、九维 reshape 的杂技,以及训练完的 GenLIP 如何"退役"成 MLLM 的纯视觉编码器。
