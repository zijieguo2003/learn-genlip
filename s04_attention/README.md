# s04 · 最小注意力 —— 掩码真正生效的地方

> **本章增量**:`GenLIPAttention`(eager 多头注意力,暂不含 MRoPE 与门控)、配置新增 `num_attention_heads` / `attention_dropout`。
> **源码锚点**:`genlip_modeling.py` L447–L551(`GenLIPAttention`)、L553–L636(`GenLIPSdpaAttention`,debug 中与之对拍)、L638–L641(注意力实现注册表)。

s03 画好了可见性表,本章把它接进真正的计算。注意力本体只有一行数学:`softmax(q·kᵀ/√d)·v`——本章的重点不在公式,而在**掩码如何进入公式**,以及不同实现对同一个掩码的三种脾气。

## 机制:三态掩码接线

官方 `GenLIPAttention.forward` 的掩码有三种来源,教学版原样保留这个三态设计:

```
attention_mask 是什么?
├─ None + cu_seqlens      → 自建块对角掩码:每个样本内部全可见
│                            (纯视觉编码器路径,s10 的 GenLIPVisionTransformer 用它)
├─ bool [B, L, L]          → s03 的混合掩码,True=可见
│                            (GenLIPModel.forward 传进来的主路径)
└─ float 加性掩码          → 0=可见 / -3.4e38=不可见,直接加在 logits 上
```

计算主体与源码逐行对应:

```python
q = self.q_proj(hidden_states)                       # [bs, L, D]
q = q.view(bs, L, self.num_heads, self.head_dim).transpose(1, 2)   # [bs, nh, L, hd]
# ...k、v 同理

attn_weights = torch.matmul(q, k.transpose(-1, -2)) * self.scale   # [bs, nh, L, L]
attn_weights = attn_weights + attention_mask                       # 掩码在这里生效
attn_weights = softmax(attn_weights, dim=-1, dtype=torch.float32)  # 强制 fp32 做 softmax
attn_output = torch.matmul(attn_weights, v).transpose(1, 2)        # [bs, L, nh, hd]
attn_output = self.out_proj(attn_output.reshape(bs, L, D))
```

两处细节值得停留:

1. **softmax 强制 fp32**(源码 L541)。bf16 只有 8 位尾数,长序列 softmax 的归一化在 bf16 下误差可观;先升 fp32 算完再降回去,是所有现代实现的标配。
2. **教学版对源码的一处修正**:官方 eager 分支拿到 bool 掩码时直接 `attn_weights + attention_mask`——bool 被隐式转成 0/1,"可见"只比"不可见"多 1 分 logit,**掩码形同虚设**(实验 5 量化这件事)。官方所有 yaml 都写 `attn_implementation: sdpa`(SDPA 正确处理 bool 掩码),eager 分支实际只在 cu_seqlens 路径下是对的。教学版补上 `bool → -inf` 转换,让 eager 在两种喂法下都正确。

## 跑起来

```bash
python genlip.py
```

```text
输入        : (1, 6, 64)
注意力输出  : (1, 6, 64)
注意力权重  : (1, 4, 6, 6)  (bs, n_heads, L, L)
T0(第3行) 对 T2(第5列) 的注意力概率 = 0.000000  (被掩码 → 0)
```

## 调试实验室

**实验 1:单头 2×2 手算对拍。** 把四个投影全部设成单位矩阵,只留公式本体,和纸上算的数逐位对比:

```text
手算 softmax : [[0.6698, 0.3302], [0.0558, 0.9442]]
模块权重     : [[0.6698, 0.3302], [0.0558, 0.9442]]
```

**实验 2:概率的两条铁律。** 套上 s03 混合掩码后:

```text
所有行和与 1 的最大偏差    : 1.19e-07
所有被掩码位置的最大概率   : 0.00e+00
```

行和恒为 1、被掩码处精确为 0——以后任何时候怀疑注意力有问题,先验这两条。

**实验 3:与 PyTorch SDPA 对拍。**

```text
eager 与 SDPA 输出最大差: 1.34e-07
```

SDPA 接受 bool 掩码(True=可见)并在内部转 -inf,与教学版 eager 数学等价。官方训练走的就是 SDPA(以及它之上的 FlexAttention,s09)。

**实验 4:cu_seqlens 路径。** `cu_seqlens=[0,5,8]` 表示打包了 5+3 两张图:

```text
跨图注意力概率总和 = 0.00e+00
```

## 常见故障与诊断

**实验 5:官方 eager 的 bool 掩码陷阱。** 复刻源码 L540 的写法(bool 直接相加):

```text
正确写法:被掩码位置概率上界 = 0.00e+00
官方eager:被掩码位置概率上界 = 0.1776   ← 泄漏!
官方eager:T0 看未来 T2 的概率 = 0.0607
```

不崩、能训、指标怪——三类掩码 bug 里最难抓的一类。诊断口诀:**打印被掩码位置的概率上界**,一行代码,立刻现形。

**实验 6:全遮 query 行的三种死法。** 把某行掩码全部关掉(padding 行、空样本、错位 image_mask 都会造出这种行),三种实现三种结局:

```text
eager(finfo.min)第 5 行权重 = [0.1667, 0.1667, ...]   ← 均匀泄漏(无声)
手写 -inf       第 5 行权重 = [nan, nan, nan] ...      ← NaN 向后污染一切
SDPA            第 5 行输出 = [0.0, 0.0, 0.0, 0.0]     ← 全零向量(torch≥2.5 定义行为)
```

`finfo.min` 全行相同 → softmax 减最大值后全为 0 → 均匀分布;真 `-inf` → NaN;SDPA 被 PyTorch 官方"救活"成全零。**换个 attention 实现后 NaN "消失",不代表 bug 修好了——它只是换了件衣服。**

**实验 7:官方 SDPA 的 `q.unsqueeze(0)` 只对 bs=1 成立。** 源码 L627 给 q/k/v 多套一维,`[bs,L,L]` 的掩码右对齐广播时 bs 会对上 head 维:

```text
bs=2, nh=4 → RuntimeError: The size of tensor a (4) must match the size of tensor b (2) ...
```

官方训练永远是 bs=1 的打包长序列(s09),从没踩到;拿官方代码直接跑 bs>1 的 padded batch,这就是第一个雷。教学版显式 `unsqueeze(1)` 到 `[bs,1,L,L]`,任意 bs 都正确。

<details>
<summary>思考题</summary>

1. `self.scale = head_dim ** -0.5` 如果忘了乘,tiny 配置(head_dim=16)下 softmax 会"尖"多少?打印一下有无 scale 的注意力熵对比。
2. 实验 6 中 SDPA 的全零输出行,反向传播时这一行的 query 会拿到什么梯度?这比 NaN 更好还是更坏?
3. 官方 `GenLIPSdpaAttention` 支持 KV cache(`past_key_value`),而 eager 版直接 `raise NotImplementedError`。从掩码形状的角度想一想:增量解码时为什么 `attention_mask` 变成了全 True 的 `[1, L_new, L_kv]`(L620–L624)?

</details>

## 下一章

现在的注意力对 token 的**位置**一无所知——把序列打乱,输出也只是同样打乱(排列等变)。文本需要知道先后,图像需要知道上下左右。s05 引入 GenLIP 的位置方案:三维 MRoPE——每个 token 一个 (t, h, w) 地址,文本三轴同步递增退化为普通 RoPE,图像的 h/w 轴各自展开。
