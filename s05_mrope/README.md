# s05 · MRoPE —— 每个 token 一个 (t, h, w) 地址

> **本章增量**:`get_position_ids`(三轴位置 id)、`GenLIPRotaryEmbeddings`(cos/sin 生成)、`rotate_half` + 两个旋转应用函数;`GenLIPAttention` 接入 `position_embeddings`。配置新增 `rope_theta` / `mrope_interleaved` / `rope_scaling` / `max_position_embeddings`。
> **源码锚点**:`genlip_modeling.py` L216–L330(rotary)、L370–L434(旋转函数)、L473–L515(注意力接线)、L1018–L1176(完整版 `get_rope_index`);`tasks/train_genlip_stage1.py` L153–L182(Stage 1 实际使用的简化版位置 id)。

s04 的注意力是"排列等变"的——打乱输入,输出跟着打乱,模型不知道谁在前谁在后、谁在谁左边。GenLIP 沿用 Qwen2-VL 的方案:**不加位置向量,而是在注意力内部把位置"旋"进 q 和 k**,并且位置不是一个数,而是 **(t, h, w) 三维坐标**。

## 机制:先发地址,再旋转

**第一步:发地址**(`get_position_ids`)。对 `[图][文]` 的 Stage 1 序列:

```text
token   :  V0 V1 V2 V3 V4 V5 | T0 T1 T2 T3        (2×3 网格 + 4 文本)
t 轴    : [0, 0, 0, 0, 0, 0,   3, 4, 5, 6]
h 轴    : [0, 0, 0, 1, 1, 1,   3, 4, 5, 6]
w 轴    : [0, 1, 2, 0, 1, 2,   3, 4, 5, 6]
```

- 视觉:单帧 t 全 0;h/w 按网格展开,**w 转得最快**——与 s01 的 row-major 展平严格同序;
- 文本:三轴**同步**递增,起点 = 视觉最大位置 + 1(而不是 +6 个 token 数——位置是"逻辑距离"不是"物理下标")。

**第二步:配钟**(`GenLIPRotaryEmbeddings`)。每个头维通道 i 是一支转速为 `inv_freq[i] = θ^(-2i/d)` 的钟,位置 p 在通道 i 的角度 = `p · inv_freq[i]`。三个轴各算一份完整角度表 `[3, bs, L, d/2]`,再按通道**分赃**:

```text
tiny [3,3,2], half=8 : [T, H, W, T, H, W, T, H]
so16 [12,12,12], half=36: THWTHWTHWTHW...(×12)
```

H 覆写通道 1,4,7,...,W 覆写 2,5,8,...,剩下归 T——这就是 `mrope_interleaved=True` 的交错布局。相比 Qwen2-VL 原版的分块布局 `[TTT...HHH...WWW]`,交错让三个轴都摸得到高频段(分块版里 W 只能分到最慢的那几支钟)。

**第三步:旋转**(`apply_mrope_interleaved_rotary_pos_emb`)。对 q、k(**不动 v**)做逐通道对的二维旋转:

```python
q_embed = (q * cos) + (rotate_half(q) * sin)   # (x1,x2) 旋转 → (x1cosθ - x2sinθ, x2cosθ + x1sinθ)
```

旋转后 `q_m · k_n` 只依赖**位置差**——这是 RoPE 系的灵魂,实验 5 用数值验证。

## 增量代码

除上述三件套外,`GenLIPAttention` 有两处修改(对应官方 L473–L475、L511–L515):

```python
# __init__ 里:按配置选旋转函数
self.rotary_func = (apply_mrope_interleaved_rotary_pos_emb if config.mrope_interleaved
                    else apply_multimodal_rotary_pos_emb)

# forward 里:点积之前旋转 q、k
if position_embeddings is not None:
    cos, sin = position_embeddings
    q, k = self.rotary_func(q, k, cos, sin, self.rope_scaling["mrope_section"])
```

本章实现的是 Stage 1 实际使用的简化版位置 id(数据侧预计算,`process_sample` 调它);官方还有一个完整版 `get_rope_index`(L1018–L1176,Qwen2.5-VL 原版),额外处理图前文本、多图、视频 fps——机制相同,只是切段更繁琐,README 末尾的思考题带你读它。

## 跑起来

```bash
python genlip.py
```

```text
t 轴: [0, 0, 0, 0, 0, 0, 3, 4, 5, 6]
h 轴: [0, 0, 0, 1, 1, 1, 3, 4, 5, 6]
w 轴: [0, 1, 2, 0, 1, 2, 3, 4, 5, 6]
cos/sin 形状: (1, 10, 16)  (bs, L, head_dim)
带 MRoPE 的注意力输出: (1, 10, 64)
```

## 调试实验室

**实验 2:inv_freq 频谱。**

```text
inv_freq   : ['1.00000', '0.31623', '0.10000', ..., '0.00032']
波长(2π/f): ['6.3', '19.9', '62.8', ..., '19869.2']  (单位:位置步)
```

高频钟分辨相邻 token,低频钟看大局。官方给 MRoPE 用 θ=1e4(源码 L108 注释),比 Qwen 文本侧的 1e6 小:图像网格最多百步量级,不需要两万步波长的钟。

**实验 4:纯文本退化(本章最重要的一条性质)。**

```text
MRoPE cos 与 1D RoPE cos 最大差: 0.00e+00
```

当 t=h=w 时三份角度表相同,"分赃"分到的都是同一份——**文本部分的 MRoPE 就是普通 RoPE**,GenLIP 的文本侧与标准 LLM 无异。这也是 s11 里"从纯文本 LLM 借 lm_head"合理性的根基。

**实验 5:平移不变性。**

```text
旋转前后范数最大变化       : 2.38e-07  (旋转不改长度)
平移 (Δh=7, Δw=3) 后注意力 logits 最大差: 1.91e-06
```

把整张图的坐标平移,patch 之间的注意力分毫不变——`q_m·k_n` 只认相对位移。s10 的 NaViT 变分辨率训练靠的就是这条:不管图多大,局部几何关系的编码方式不变。

## 常见故障与诊断

**实验 6:l16 的 [8,12,12] 之谜。** l16 的 head_dim=72(half=36),但配置里 `mrope_section=[8,12,12]`(和=32≠36)。这配置怎么能跑?

```text
interleaved 路径: 正常,输出 (1, 16, 5, 72)
分块路径       : RuntimeError: split_with_sizes expects split_sizes to sum exactly to 72 ...
证据:[8,12,12] 与 [12,12,12] 的 cos 最大差 = 0.00e+00
```

答案:交错版里 H/W 按 `section*3` 步长覆写、T 拿"剩下的通道",`section[0]=8` **从未被代码读过**;分块版(`mrope_interleaved=False`)则要求 `sum(section)*2 == head_dim`,l16 当场崩。**读配置不能只看数字,要看这个数字有没有被代码读到**——l16 靠 `mrope_interleaved=True` 活着。

**实验 7:位置轴贴错。** 把 h/w 生成写成 column-major(与 patch 展平不同序):

```text
正确:patch1→patch2 相对位移 (Δh, Δw) = (0, 1)   ← 右移一格
错误:patch1→patch2 相对位移 (Δh, Δw) = (1, -1)  ← 变成了下一行、左一格?!
```

每个 patch 都贴错门牌号:不报错、能训练、空间归纳偏置全毁。自检一行:`assert h[k]==k//gw and w[k]==k%gw`。

<details>
<summary>思考题</summary>

1. 文本起点为什么是 `max(视觉位置)+1` 而不是"视觉 token 数"?对一张 10×10 的图,两种起点差多少?这对超长图文的外推有什么影响?
2. 完整版 `get_rope_index`(L1018–L1176)在图**前面**有文本时,把文本位置排在图前面、图的三轴再整体偏移 `text_len`。对照 s03 实验 5 的"孤岛"行为想一想:位置上连续、注意力上隔离,会发生什么?
3. 视频的 t 轴间隔是 `tokens_per_second × temporal_patch_size / fps`(源码 L1049 注释),so16 配置 `tokens_per_second=2`。一段 4 秒 1fps 的视频,4 帧的 t 分别是多少?

</details>

## 下一章

注意力现在既懂"谁能看谁",也懂"谁在哪"。但 GenLIP 的单塔还有一个隐患:softmax 每行必须归一到 1,哪怕某个 query 无话可说,它也被迫把概率倒给几个"垃圾桶" token(attention sink)。s06 给注意力装一个**输入相关的阀门**——gated attention,让每个头、每个通道都能自己决定"这次输出放多少出去"。
