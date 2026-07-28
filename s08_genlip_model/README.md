# s08 · 端到端 GenLIPModel —— 让 ViT 开口说话

> **本章增量**:`GenLIPModel`(组装 s01–s07 全部零件)+ `initialize_weights` + shifted 交叉熵 + `greedy_decode`;配置新增 `initializer_range`。外加一个会看图说话的 107K 参数 tiny 模型。
> **源码锚点**:`genlip_modeling.py` L907–L967(`__init__`)、L864–L896 + L969–L1004(初始化)、L1408–L1523(forward 与损失)、L898–L904(输出容器)。

七章零件,一次总装。本章结束时,你训练的模型会**真的看图写出描述**——这就是论文标题的字面意思。

## 机制:一条前向的完整旅程

```
input_ids ──embeddings──in_proj──┐
pixel_values ──vision_embeddings─┤ masked_scatter (s02)
                                 ▼
image_mask ──get_hybrid_attn_mask (s03) ──┐
position_ids ──rotary_emb (s05) ──────────┤
                                          ▼
                    visual = GenLIPEncoder × N 层 (s04-s07)
                                          │
                                 ln_post → proj
                                          │
                            ┌─────────────┴─────────────┐
                     labels 存在?                  labels 为 None
                            │                            │
              lm_head → shift → CE(ignore=-100)      lm_head → logits(推理)
```

出口三件套值得注意:`ln_post`(主干出口归一化)→ `proj`(l16 时降回 text_embed_dim,so16 是 Identity)→ `lm_head`(到词表,无 bias)。s10 把 GenLIP 当纯视觉编码器时,**留下的恰好是 ln_post 之前/之后的 hidden states**,后面的 proj/lm_head 全部丢弃。

**shift 的语义**(官方 L1486–L1503):位置 i 的 logits 预测位置 i+1 的 token,所以 `logits[..., :-1]` 对 `labels[..., 1:]`。配合"图像位置 label=-100",真正的监督对只剩:

```text
  位置 15(图像token#15  ) → 预测 'red'      ← 视觉→语言的交接棒!
  位置 16(文本'red'     ) → 预测 'checker'
  位置 17(文本'checker' ) → 预测 '<eos>'
```

**最后一个图像 token 负责说出第一个词**——GenLIP 的"让 ViT 说话"在监督信号层面就是这一对。它逼着视觉表征在序列末尾就把"这图讲了什么"准备好。

## 增量代码

`GenLIPModel.__init__` 与官方同名同件(教学版不含 `llm_decoder` 借头路径与 Liger 融合核);`initialize_weights` 复刻官方 `_init_weights` 经 `apply` 后序遍历的**最终效果**:注意力四投影 xavier、`GenLIPMLP` xavier + 1e-6 bias、其余 Linear/Conv/Embedding N(0, 0.02)、LayerNorm 1/0。两个官方行为的冷知识:SwiGLUFFN 没有专属分支(三个矩阵走通用 N(0,0.02),不是 xavier);LayerScale 的 λ 不被触碰(保持 `ls_init_value`)。

损失部分,教学版对官方做了一处**修复**:

```python
# 官方 L1502(非 Liger 分支):
logits = logits.float().view(-1, self.lm_head_dim)   # ← 类别维写成了隐藏维!
# 教学版:
logits.float().view(-1, self.config.vocab_size)      # 类别维 = 词表大小
```

实验 4 会实锤这处隐患为什么从未在官方训练中引爆。

## 跑起来(本章高潮)

```bash
python genlip.py    # CPU 约 1 分钟
```

```text
tiny GenLIP 参数量: 107K (hidden 64 / 2 层 / 4 头 / patch 8 / vocab 16)

step   1  loss = 2.8413
step  50  loss = 0.0066
step 300  loss = 0.0007

=== 让 ViT 说话(greedy 解码,前 16 个 token 是图,后面全是它自己写的)===
  [训练见过]    red-solid    的图 → ViT 说:「red solid」
  [训练见过]    red-checker  的图 → ViT 说:「red checker」
  [训练见过]  green-stripes  的图 → ViT 说:「green stripes」
  [训练见过]   blue-checker  的图 → ViT 说:「blue checker」
  [没见过 ]   blue-stripes  的图 → ViT 说:「blue solid」
  [没见过 ] yellow-solid    的图 → ViT 说:「red solid」
  [没见过 ] yellow-checker  的图 → ViT 说:「red checker」
  [没见过 ] yellow-stripes  的图 → ViT 说:「red stripes」
```

8 个训练样本全部说对。更有意思的是 4 张**没见过**的图:`yellow-stripes → "red stripes"`(花纹说对了,颜色回退到最相似的 red)、`blue-stripes → "blue solid"`(颜色说对了)。107K 参数、8 个样本,颜色和花纹已经在表征里**部分解耦**——生成式目标逼出组合结构的一个小小缩影。

训练循环本身就是官方 `train_genlip_stage1.py` 主循环的极简版:AdamW + `clip_grad_norm_(1.0)`(官方 `max_grad_norm: 1.0`)+ 逐样本累积梯度(官方按 micro batch 累积后除以 batch 数,L678)。

## 调试实验室

**实验 1:一条样本的完整契约。** `input_ids`(图像位=0)/ `labels`(图像位=-100)/ `image_mask` / `position_ids [3,L]` / `pixel_values`——这五件套就是 s09 数据管线的产出规格。

**实验 3:手算 loss 对拍。**

```text
模型 loss = 2.899373
手算 loss = 2.899373
参与平均的 token 数 = 3(19 个位置里只有 3 个)
随机初始化的期望 loss ≈ ln(16) = 2.773 —— 对上了,链路无泄漏。
```

`初始 loss ≈ ln(vocab)` 是多模态 LM 最有用的一条快检:显著低于它 → 泄漏(回 s03 实验 3);显著高于它 → 初始化或数值问题。

**实验 5:梯度可达性清单。**

```text
  ✓ patch 卷积核                grad 范数 = 2.950317   (期望 >0)
  ✓ embeddings[<pad> 行]        grad 范数 = 0.000000   (期望 =0)
  ✓ LayerScale λ(第 0 层)       grad 范数 = 0.531757   (期望 >0)
  ...
```

`<pad>` 行零梯度呼应 s02:占位 id 被 masked_scatter 全量覆盖。**列一张"谁该有梯度"的清单逐项打钩**,是接新模型时最划算的十分钟。

**实验 6:20 步过拟合冒烟。** `2.95 → 0.15`。单样本快速过拟合是新链路的第一条体检标准——降不下去就是链路有断点(mask 泄漏 / label 全 -100 / 位置错乱 / lr 异常)。

## 常见故障与诊断

**实验 4(源码考古实锤):官方非 Liger 分支的 reshape 隐患。** 复刻官方 L1502 的写法:

```text
shift 后 logits: (1, 18, 16)(共 288 个元素)
官方写法 view(-1, lm_head_dim=64):
  RuntimeError: shape '[-1, 64]' is invalid for input of size 288...
```

`lm_head_dim` 是**隐藏维**(so16=1152),交叉熵的类别维应是 **vocab_size**(151936)。满血配置下 `(L-1)×151936` 通常不能被 1152 整除 → view 直接崩;碰巧整除也会在 CE 处因 batch 对不上而崩。官方从未踩雷,因为所有 yaml 都开 `use_liger_kernel: true`——融合核路径拿 hidden states 直接进核,根本不经过这行。**读源码要读到分支覆盖率:一行从没被执行过的代码,写错了也没人知道。** 想复现官方训练而手上没有 Liger 的人(比如 CPU/小卡上做冒烟),会是第一个踩响它的人。

<details>
<summary>思考题</summary>

1. 实验 2 里,`greedy_decode` 的第一步是拿**空文本**([图] 后面什么都没有)前向,取最后一个位置的 argmax。这个"最后一个位置"正好是最后一个图像 token——它与训练时的哪个监督对严格对应?
2. 把 `make_sample` 里 `labels` 的 `<eos>` 也改成 -100,重训后 greedy 解码会发生什么?跑一下验证。
3. 官方 forward 里 `labels` 的 shift 由 `get_parallel_state().sp_enabled` 控制(序列并行时不 shift,L1485–L1492)。想一想:序列并行下 shift 为什么必须移到数据侧做?

</details>

## 下一章

模型闭环了,但我们喂它的还是手搓的玩具样本。真实的 Stage 1 训练里:Qwen3 tokenizer、SigLIP2 image processor、`<|image_pad|>` 占位符、-200 哨兵、16384 长度的多样本 packing、FlexAttention block mask……s09 把 `tasks/train_genlip_stage1.py` 的数据管线从头到尾拆一遍,并用 dense 掩码在 CPU 上验证 packing 的样本隔离。
