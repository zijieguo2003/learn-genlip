# s04 调试实验:手算对拍、概率性质、SDPA 等价,以及两处官方实现的暗坑
# 运行:python debug.py
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import torch.nn.functional as F

from genlip import GenLIPAttention, get_hybrid_attn_mask, tiny_config


def section(title):
    print(f"\n{'═' * 62}\n  {title}\n{'═' * 62}")


torch.manual_seed(0)


# ────────────────────────────────────────────────────────────────
section("实验 1:单头 2×2 手算对拍 —— 模块出的数就是纸上算的数")
cfg1 = tiny_config(hidden_size=2, num_attention_heads=1)   # head_dim=2, scale=1/sqrt(2)
attn = GenLIPAttention(cfg1)
with torch.no_grad():                                       # 投影全部设成单位映射,只留核心公式
    for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.out_proj):
        proj.weight.copy_(torch.eye(2))
        proj.bias.zero_()
x = torch.tensor([[[1.0, 0.0], [0.0, 2.0]]])                # 两个 token
out, w = attn(x)                                            # 无掩码 → 全可见
s = 2 ** -0.5
logits = torch.tensor([[1 * 1 * s, 0.0], [0.0, 4 * s]])     # q·k^T * scale 手算
expect = torch.softmax(torch.tensor([[s, 0.0], [0.0, 4 * s]]), dim=-1)
print(f"手算 logits  : {[[round(v, 4) for v in row] for row in logits.tolist()]}")
print(f"手算 softmax : {[[round(v, 4) for v in row] for row in expect.tolist()]}")
print(f"模块权重     : {[[round(v, 4) for v in row] for row in w[0, 0].tolist()]}")
assert torch.allclose(w[0, 0], expect, atol=1e-6)
print("=> 完全一致:attention = softmax(q·k^T/√d)·v,没有别的魔法")


# ────────────────────────────────────────────────────────────────
section("实验 2:概率的两条铁律 —— 行和为 1,被掩码处为 0")
cfg = tiny_config()
attn = GenLIPAttention(cfg)
image_mask = torch.tensor([[1, 1, 1, 0, 0, 0]], dtype=torch.bool)
hybrid = get_hybrid_attn_mask(image_mask)
x = torch.randn(1, 6, cfg.hidden_size)
_, w = attn(x, attention_mask=hybrid)
row_sums = w.sum(-1)
masked_probs = w[0][:, ~hybrid[0]]
print(f"所有行和与 1 的最大偏差    : {(row_sums - 1).abs().max().item():.2e}")
print(f"所有被掩码位置的最大概率   : {masked_probs.max().item():.2e}")
print(f"T2(行5)的注意力分布       : {[round(v, 3) for v in w[0, 0, 5].tolist()]}")
print("=> 行和恒为 1;掩码位置精确为 0(-inf 过 softmax);T2 把概率分给 3 个视觉词+3 个文本词")


# ────────────────────────────────────────────────────────────────
section("实验 3:与 PyTorch SDPA 对拍 —— 两种写法,一种数学")
q = attn.q_proj(x).view(1, 6, 4, 16).transpose(1, 2)
k = attn.k_proj(x).view(1, 6, 4, 16).transpose(1, 2)
v = attn.v_proj(x).view(1, 6, 4, 16).transpose(1, 2)
sdpa_out = F.scaled_dot_product_attention(q, k, v, attn_mask=hybrid.unsqueeze(1), scale=attn.scale)
sdpa_out = attn.out_proj(sdpa_out.transpose(1, 2).reshape(1, 6, -1))
eager_out, _ = attn(x, attention_mask=hybrid)
print(f"eager 与 SDPA 输出最大差: {(eager_out - sdpa_out).abs().max().item():.2e}")
print("=> SDPA 接受 bool 掩码(True=可见)并在内部转 -inf,与教学版 eager 等价;")
print("   官方训练配置 attn_implementation: sdpa 走的就是这条语义。")


# ────────────────────────────────────────────────────────────────
section("实验 4:cu_seqlens 路径 —— 纯视觉打包的块对角掩码")
packed = torch.randn(1, 8, cfg.hidden_size)          # 两张图(5 token + 3 token)打包
cu = torch.tensor([0, 5, 8])
_, w = attn(packed, cu_seqlens=cu)
cross = w[0, :, 5:, :5].sum() + w[0, :, :5, 5:].sum()
print(f"跨图注意力概率总和 = {cross.item():.2e}")
print(f"图1 内部行和       = {w[0, 0, :5, :5].sum(-1).tolist()}")
print("=> cu_seqlens=[0,5,8] 自动铺出两个全可见块;这是 s10 纯视觉编码器的注意力形态")


# ────────────────────────────────────────────────────────────────
section("实验 5(故障注入):官方 eager 的 bool 掩码陷阱 —— +1 不是 -inf")
# 官方 L540:attn_weights = attn_weights + attention_mask(bool 被隐式转成 0/1)
q_, k_ = q, k
logits = torch.matmul(q_, k_.transpose(-1, -2)) * attn.scale
wrong = torch.softmax((logits + hybrid.unsqueeze(1).float()), dim=-1)   # bool→0/1,可见位 +1
right = torch.softmax(logits.masked_fill(~hybrid.unsqueeze(1), float("-inf")), dim=-1)
leak = wrong[0][:, ~hybrid[0]]
print(f"正确写法:被掩码位置概率上界 = {right[0][:, ~hybrid[0]].max().item():.2e}")
print(f"官方eager:被掩码位置概率上界 = {leak.max().item():.4f}   ← 泄漏!")
print(f"官方eager:T0 看未来 T2 的概率 = {wrong[0, 0, 3, 5].item():.4f}")
print("=> bool + float 的隐式转换让'可见'只比'不可见'多 1 分 logit,掩码形同虚设。")
print("   不崩、能训、指标怪 —— 这是三类掩码 bug 里最难抓的一类。")
print("   官方所有 yaml 都写 sdpa,eager 分支只在 cu_seqlens 路径(自建 -inf 掩码)下是对的。")


# ────────────────────────────────────────────────────────────────
section("实验 6(故障注入):全遮的 query 行 —— 三种截然不同的死法")
dead_mask = hybrid.clone()
dead_mask[0, 5, :] = False            # 第 5 行一个 key 都看不见

# 死法一(eager,官方与教学版都用 finfo.min 而非 -inf):无声地活着,但活错了
_, w = attn(x, attention_mask=dead_mask)
print(f"eager(finfo.min)第 5 行权重 = {[round(v, 4) for v in w[0, 0, 5].tolist()]}")
print("  ↑ 全行 logit 同为 -3.4e38,softmax 减最大值后全为 0 → 均匀分布 1/6!")
print("    没有 NaN,却均匀地看了所有本不该看的 key —— 无声的泄漏。")

# 死法二(手写 softmax + 真 -inf):响亮地死
q6 = attn.q_proj(x).view(1, 6, 4, 16).transpose(1, 2)
k6 = attn.k_proj(x).view(1, 6, 4, 16).transpose(1, 2)
v6 = attn.v_proj(x).view(1, 6, 4, 16).transpose(1, 2)
logits6 = (q6 @ k6.transpose(-1, -2)) * attn.scale
naive = torch.softmax(logits6.masked_fill(~dead_mask.unsqueeze(1), float("-inf")), dim=-1)
print(f"手写 -inf       第 5 行权重 = {naive[0, 0, 5].tolist()[:3]} ...  ← NaN,向后污染一切")

# 死法三(torch≥2.5 的 SDPA):被官方"救活"成全零输出
sdpa_dead = F.scaled_dot_product_attention(q6, k6, v6, attn_mask=dead_mask.unsqueeze(1), scale=attn.scale)
print(f"SDPA            第 5 行输出 = {sdpa_dead[0, 0, 5, :4].tolist()} ...  ← 全零(定义行为)")
print("=> 同一个坏掩码,三种实现三种结局:")
print("   eager(finfo.min) → 均匀泄漏;手写 -inf → NaN;SDPA → 全零向量。")
print("   换个 attention 实现后 NaN '消失',不代表 bug 修好了 —— 它只是换了件衣服。")
print("   多模态训练 loss 异常时,先找'看不到任何 key 的 query 行'(padding 行、")
print("   空样本、错位的 image_mask);s03 的 pair 结构保证正常数据不会出现这种行。")


# ────────────────────────────────────────────────────────────────
section("实验 7(读源码抠细节):官方 SDPA 的 q.unsqueeze(0) 只对 bs=1 成立")
# 官方 L627:F.scaled_dot_product_attention(q.unsqueeze(0), ..., attention_mask)
# q [bs,nh,L,hd] 多套一维后,[bs,L,L] 的掩码要右对齐广播到 (1,bs,nh,L,L):
# (bs,L,L) → (1,1,bs,L,L),第 2 维的 bs 对上的是 nh —— bs≠nh 直接报错,bs==nh 时"悄悄错"
bs2_mask = get_hybrid_attn_mask(torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.bool))
x2 = torch.randn(2, 4, cfg.hidden_size)
q2 = attn.q_proj(x2).view(2, 4, 4, 16).transpose(1, 2)
try:
    F.scaled_dot_product_attention(
        q2.unsqueeze(0), q2.unsqueeze(0), q2.unsqueeze(0), bs2_mask, scale=attn.scale
    )
    print("bs=2, nh=4:没报错?!")
except RuntimeError as e:
    print(f"bs=2, nh=4 → RuntimeError: {str(e)[:74]}...")
print("=> 官方训练永远是 bs=1 的打包长序列(s09),所以从没踩到;")
print("   若拿官方模型代码直接跑 bs>1 的 padded batch,这里就是第一个雷。")
print("   教学版在 forward 里显式 unsqueeze(1) 到 [bs,1,L,L],任意 bs 都正确。")

print("\ns04 调试实验全部通过 ✓")
