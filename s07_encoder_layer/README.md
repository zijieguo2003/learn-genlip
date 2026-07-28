# s07 · 完整 Block —— 稳定地叠 27 层

> **本章增量**:`GenLIPMLP` / `GenLIPSwiGLUFFN` / `GenLIPLayerScale` / 手写 `DropPath` / `GenLIPEncoderLayer` / `GenLIPEncoder`。配置新增 `intermediate_size` / `hidden_act` / `use_swiglu_ffn` / `ls_init_value` / `drop_path_rate` / `layer_norm_eps` / `num_hidden_layers`。
> **源码锚点**:`genlip_modeling.py` L643–L655(MLP)、L657–L669(SwiGLU)、L671–L678(LayerScale)、L680–L733(EncoderLayer)、L735–L792(Encoder)。DropPath 官方 `from timm.layers import DropPath`,教学版手写等价实现,免装 timm。

注意力五脏俱全了,但裸叠 27 层训练大概率翻车。源码 L74 的注释说得直白:*"we further add swigluffn, layerscale, droppath, qknorm to improve training efficiency and stability"*(qknorm 说了但没做,又一处"注释先行")。本章把这套稳定性组合拳装进 Block。

## 机制:一个 Block 的完整旅程

```
x ──┬─ ln1 ── self_attn ── layer_scale1 ── drop_path ──(+)──┬─ ln2 ── mlp ── layer_scale2 ── drop_path ──(+)──> out
    └───────────────────── 残差 ────────────────────────────┘└──────────────────── 残差 ──────────────────────┘
```

- **Pre-LN**:归一化在分支**入口**(而非出口),主干是一条从不被归一化打断的"信息高速路"——深网稳定训练的基石;
- **SwiGLU FFN**(`use_swiglu_ffn=true`):`fc2(silu(gate_fc(x)) * fc1(x))`。命名对照 LLaMA:`fc1`=up_proj(被门乘的上投影)、`gate_fc`=gate_proj(过激活的门)。三个矩阵比两个多 50% 参数,所以官方把中间维压到 ~2/3:so16 用 3072、l16 用 2752,而不是普通 MLP 的 4304;
- **LayerScale**(`ls_init_value=0.1`):残差分支在相加前乘一个逐通道可学的 λ,初值 0.1。刚初始化的分支是纯噪声,λ 让 27 层深网开局像浅网一样安静;
- **DropPath / 随机深度**(`drop_path_rate=0.1`):训练时每个样本以 10% 概率**跳过整条残差分支**,幸存分支乘 1/0.9 保持期望;eval 时恒等。

## 增量代码

Block 前向(与官方 L695–L733 逐行对应):

```python
residual = hidden_states
hidden_states = self.layer_norm1(hidden_states)
hidden_states, _ = self.self_attn(hidden_states, ..., position_embeddings=...)
hidden_states = self.drop_path(self.layer_scale1(hidden_states))
hidden_states = hidden_states + residual

residual = hidden_states
hidden_states = self.layer_norm2(hidden_states)
hidden_states = self.mlp(hidden_states)
hidden_states = self.drop_path(self.layer_scale2(hidden_states))
hidden_states = hidden_states + residual
```

两个容易忽略的开关细节(官方 L690–L693):`ls_init_value > 1e-6` 才装 LayerScale、`drop_path_rate > 1e-6` 才装 DropPath,否则直接 `nn.Identity()`——所以 Config 默认值(0.0)下这两个模块**不存在**,只有模型 json 里的 0.1 才把它们唤醒。加载 checkpoint 时 `layer_scale1.lambda1` 是否在 state_dict 里,取决于当时的配置——s11 移植时要小心这个"结构随配置变形"的特性。

手写 DropPath(等价 timm 版):

```python
def forward(self, x):
    if self.drop_prob == 0.0 or not self.training:
        return x
    keep_prob = 1.0 - self.drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)      # 每个样本一枚硬币
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    return x * random_tensor / keep_prob
```

## 跑起来

```bash
python genlip.py
```

```text
2 层 encoder 输出: (1, 21, 64),参数量 92.2K
满血 so16 单层参数量: 17.27M × 27 层 ≈ 466M(即论文的 ~0.4B 视觉主干)
```

## 调试实验室

**实验 1:SwiGLU 解剖。** 手写公式与模块逐元素一致(0.00e+00);参数量对齐验证:

```text
SwiGLU(inter=128, 3 个矩阵)参数量: 24896
普通MLP(inter=192, 2 个矩阵)参数量: 24832
```

**实验 2:LayerScale 的静音效果。**

```text
注意力分支范数: 缩放前 2.110 → 缩放后 0.211  (×0.1)
λ 参数形状: (64,)  —— 逐通道,可训练
```

⚠️ 面向 s11 的重要伏笔:**移植预训练权重时 λ 必须初始化为 1.0**——预训练分支不是噪声,0.1 等于把人家学好的输出砍到十分之一。

**实验 3:DropPath 的硬币。**

```text
train 模式: 丢弃率实测 0.102(名义 0.1);幸存分支被放大为 1.1111(=1/0.9)
            输出均值 0.9978 ≈ 输入均值 1.0(期望守恒)
eval  模式: 与输入逐元素相同 = True
```

丢的是**整条分支**(整层跳过),不是单个神经元——27 层的网训练时平均只有 ~24.3 层在工作,所以叫"随机深度"。

**实验 4:残差流显微镜。** 逐层打印主干范数与两条分支的贡献:

```text
层         输入范数    attn分支     mlp分支      输出范数
0        22.63      0.21      0.28     22.62
1        22.62      0.20      0.28     22.66
...
```

主干缓慢生长、分支细水长流,是 Pre-LN + LayerScale 想要的形态;**某层分支范数突然超过主干 = 不稳定前兆**,这个显微镜值得移植进你的训练监控。

**实验 5:27 层深压测试。** 用 gain=2 的 xavier 初始化模拟"分支长大后"(训练中后期)的时刻:

```text
配置                   输出std放大        输入梯度范数
LayerScale=0.1          2.5×          1.51
LayerScale=off         21.4×        816.34
```

同样的权重,关掉 LayerScale:激活放大 20+ 倍、反传梯度大 500+ 倍。bf16 只有 ~8 位尾数,这种逐层复利的膨胀就是深网 loss 尖刺的温床。

## 常见故障与诊断

**实验 6:推理时忘了 `model.eval()`。**

```text
train 模式下同一输入跑两次,输出最大差 = 0.0429
eval  模式下同一输入跑两次,输出最大差 = 0.0000
```

"同一张图两次编码结果不一样"的头号嫌疑人。评测指标飘忽、检索结果不稳定时,先查 `model.training`。

<details>
<summary>思考题</summary>

1. LayerScale 的 `inplace=True`(`hidden_states.mul_(λ)`)为什么在这里对 autograd 是安全的?什么情况下 in-place 会炸出 "a leaf Variable that requires grad is being used in an in-place operation"?
2. DropPath 的硬币按 **batch 样本**掷。GenLIP 训练时一个 micro batch 是 16 条 16384 长的打包序列——一枚硬币决定 16384 个 token(几十个样本)同时跳层。这对"随机深度"的正则效果有什么影响?
3. 官方 `GenLIPEncoder` 支持 `gradient_checkpointing`(L767–L777)。对 27 层 × 16384 序列,激活显存大约省多少?代价是什么?

</details>

## 下一章

零件齐了:图像分词器(s01)、文本嵌入(s02)、掩码(s03)、带位置和门的注意力(s04–s06)、能安全堆叠的 Block(s07)。s08 把它们拧成完整的 `GenLIPModel`,接上 LM head 和 shifted 交叉熵,在合成数据上过拟合一个 tiny 模型——然后让它**真的开口说话**。
