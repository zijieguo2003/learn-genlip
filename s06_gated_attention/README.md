# s06 · 门控注意力 —— 给注意力装一个阀门

> **本章增量**:`GenLIPAttention` 的门控分支——`q_proj` 翻倍为 2D、`chunk` 出 gate_score、注意力输出乘 `sigmoid(gate)`。配置新增 `gated_attention`。
> **源码锚点**:`genlip_modeling.py` L94(配置)、L466–L470(q_proj 翻倍)、L497–L500(chunk 与 reshape)、L546–L547(乘门)。官方三个尺寸的模型 json 全部 `gated_attention: true`。

s05 之后,注意力已经"懂位置、守规矩"。但 softmax 有个先天缺陷:**每行概率必须加和为 1,没有弃权票**。一个和所有 key 都不相关的 query,也被迫输出一份 value 的加权平均——这份"被迫发言"的噪声直接进残差流。大模型的应对方式是自发地把概率倒进某个"垃圾桶" token(通常是序列第一个),这就是 **attention sink**,伴随而来的是巨幅激活值(massive activations)和训练不稳。

GenLIP 的解法来自 Qwen 团队的 Gated Attention 工作(arXiv:2505.06708):**在注意力输出上加一个输入相关的 sigmoid 门**,给"不想说话"的 query 第二条出路——不必倒垃圾,把自己的输出阀门关小即可。

## 机制:一次矩阵乘,两份产出

```
                    hidden_states [bs, L, D]
                          │ q_proj: Linear(D, 2D)      ← 唯一的新参数
                          ▼
             ┌────── chunk(2, dim=-1) ──────┐
             ▼                              ▼
        q [bs, L, D]              gate_score [bs, L, D]
             │ (照常走注意力)          │ reshape [bs, L, nh, hd]
             ▼                              │
   attn_output [bs, L, nh, hd] ──────► × sigmoid(gate_score)
                                            │
                                            ▼ reshape + out_proj
```

三个设计细节:

1. **门挂在 q_proj 上而不是单独一个 Linear**:同一次 GEMM 顺便产出,少一次 kernel 调用(源码注释:"also generate gate_score for gated attention");
2. **粒度是每 token × 每头 × 每通道**:`gate_score` reshape 成 `[bs, L, nh, hd]` 后与注意力输出逐元素相乘——不是一个头一个标量,而是整整 D 个独立阀门;
3. **门乘在 out_proj 之前**:关门时残差流里只剩 `out_proj.bias`,注意力分支近似退出计算。

## 增量代码

```python
# __init__(官方 L466-L470)
if config.gated_attention:
    self.q_proj = nn.Linear(self.embed_dim, self.embed_dim * 2)
else:
    self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)

# forward(官方 L497-L500 / L546-L547)
if self.gated_attention:
    q, gate_score = self.q_proj(hidden_states).chunk(2, dim=-1)
    gate_score = gate_score.reshape(bs, seq_length, self.num_heads, self.head_dim)
...
attn_output = attn_output.transpose(1, 2)          # [bs, L, nh, hd]
if self.gated_attention:
    attn_output = attn_output * torch.sigmoid(gate_score)
```

## 跑起来

```bash
python genlip.py
```

```text
q_proj 权重形状: (128, 64)  ← 2D×D,上半是 q,下半是 gate
初始 gate 统计 : mean=0.505, std=0.129  (随机初始化 → 一半开度)
```

## 调试实验室

**实验 2:阀门的极限刻度。** 造一对"除门以外权重完全相同"的注意力,把 gate 偏置拧到两个极端:

```text
gate=sigmoid(+10)≈1.000:与无门注意力最大差 = 3.31e-05   (门形同虚设)
gate=sigmoid(-10)≈0.000:与 out_proj.bias 最大差 = 3.30e-05   (注意力被静音,只剩偏置)
```

门全开 ≡ 普通注意力,门全关 ≡ 注意力分支退出。这条"全开等价性"是 s11 移植无门权重的理论依据。

**实验 3:softmax 的先天缺陷(本章核心)。** 造一个"无话可说"的 query(hidden 置零):

```text
query4 与各 key 的注意力分布: [0.202, 0.21, 0.187, 0.203, 0.199]
行和 = 1.000  ← 就算无话可说,softmax 也强迫它把 1.0 分完
无门输出范数(token4) = 1.208  ← 被迫输出一坨 value 的加权平均
门控输出范数(token4) = 0.000  ← 阀门一关,噪声不进残差流
```

GenLIP 还有一半配套动作:Stage 1 模板**干脆不放** `<|vision_start|>` 等特殊 token(`no_special_tokens=True`,官方注释"a simplified version to mitigate attention sink problem")——不给 sink 提供天然垃圾桶。门控 + 无特殊 token,双管齐下。

**实验 4:门也在学习。**

```text
q 那一半的梯度范数    = 5.3633
gate 那一半的梯度范数 = 3.9939
```

训练时值得监控:每层 `sigmoid(gate)` 的均值与直方图。健康状态是缓慢分化(有的通道常开、有的常关);全部趋同到 0(信息断流)或 1(门失效)都是警报。

## 常见故障与诊断

**实验 5(s11 预演):把无门 checkpoint 装进门控模型。**

```text
size mismatch for q_proj.weight: copying a param with shape torch.Size([64, 64]) from chec...
```

无门权重的 q_proj 是 `[D, D]`,门控模型要 `[2D, D]`——**少了 gate 那一半**。这正是 s11 移植 AIMv2(无门 ViT)要面对的第一类"缺失件"。处理方式:上半装载预训练 q,下半 `weight=0、bias=+4` → 门恒为 sigmoid(4)≈0.982,先当普通注意力用,微调时再让门学会关。记住这个技巧:**给缺失参数找一个"保持原功能"的初始化,而不是随机初始化**。

<details>
<summary>思考题</summary>

1. 门放在 `attn_output`(out_proj 前)与放在 `out_proj 之后`,反向传播时对 v_proj 的梯度有何不同?哪种能更直接地抑制"massive activation"?
2. 如果把 sigmoid 换成 tanh(值域 (-1,1)),会发生什么质变?(提示:门还能"反转"输出符号)
3. gate_score 由 hidden_states 线性映射而来,与 q 共享输入。构造一个场景说明"每头一个标量门"与"每通道一个门"的表达力差异。

</details>

## 下一章

注意力模块至此五脏俱全(掩码、MRoPE、门控)。但把它裸叠 27 层,训练大概率会翻车——深度 Transformer 需要一套稳定性组合拳。s07 补齐 Block 的其余零件:SwiGLU FFN、LayerScale、DropPath、Pre-LN 双残差,拼出完整的 `GenLIPEncoderLayer`,并竖着摞成 `GenLIPEncoder`。
