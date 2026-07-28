# s06 调试实验:阀门的极限行为、被迫发言的 softmax、梯度检查,和一次"移植预演"
# 运行:python debug.py
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import torch

from genlip import GenLIPAttention, tiny_config


def section(title):
    print(f"\n{'═' * 62}\n  {title}\n{'═' * 62}")


torch.manual_seed(0)
cfg_gated = tiny_config()                          # gated_attention=True
cfg_plain = tiny_config(gated_attention=False)


def make_twins():
    """造一对'除门以外完全相同'的注意力:把门控版 q_proj 的上半复制给普通版。"""
    torch.manual_seed(42)
    gated = GenLIPAttention(cfg_gated)
    plain = GenLIPAttention(cfg_plain)
    with torch.no_grad():
        D = cfg_gated.hidden_size
        plain.q_proj.weight.copy_(gated.q_proj.weight[:D])
        plain.q_proj.bias.copy_(gated.q_proj.bias[:D])
        for a, b in ((plain.k_proj, gated.k_proj), (plain.v_proj, gated.v_proj),
                     (plain.out_proj, gated.out_proj)):
            a.weight.copy_(b.weight)
            a.bias.copy_(b.bias)
    return gated, plain


# ────────────────────────────────────────────────────────────────
section("实验 1:q_proj 的双重身份 —— 一次矩阵乘,两份产出")
gated = GenLIPAttention(cfg_gated)
plain = GenLIPAttention(cfg_plain)
print(f"普通 q_proj : {tuple(plain.q_proj.weight.shape)}")
print(f"门控 q_proj : {tuple(gated.q_proj.weight.shape)}  ← 上 64 行算 q,下 64 行算 gate_score")
x = torch.randn(1, 5, 64)
q, gate_score = gated.q_proj(x).chunk(2, dim=-1)
print(f"chunk 之后  : q {tuple(q.shape)}, gate_score {tuple(gate_score.shape)}")
print(f"gate 作用粒度: reshape 成 {tuple(gate_score.reshape(1, 5, 4, 16).shape)} —— 每 token、每头、每通道一个阀门")


# ────────────────────────────────────────────────────────────────
section("实验 2:阀门的三个刻度 —— 全开 ≈ 无门,半开 = 初始,全关 = 静音")
gated, plain = make_twins()
x = torch.randn(1, 6, 64)
D = 64
out_plain, _ = plain(x)

results = {}
for name, bias_val in [("全开(+10)", 10.0), ("全关(-10)", -10.0)]:
    with torch.no_grad():
        gated.q_proj.weight[D:].zero_()          # gate 不依赖输入
        gated.q_proj.bias[D:].fill_(bias_val)    # 只由 bias 决定开度
    out_gated, _ = gated(x)
    results[name] = out_gated

diff_open = (results["全开(+10)"] - out_plain).abs().max().item()
mute = results["全关(-10)"]
with torch.no_grad():
    pure_bias = gated.out_proj.bias.expand_as(mute)
diff_mute = (mute - pure_bias).abs().max().item()
print(f"gate=sigmoid(+10)≈1.000:与无门注意力最大差 = {diff_open:.2e}   (门形同虚设)")
print(f"gate=sigmoid(-10)≈0.000:与 out_proj.bias 最大差 = {diff_mute:.2e}   (注意力被静音,只剩偏置)")
print("=> sigmoid 门在 (0,1) 连续滑动,模型可以逐 token、逐通道决定'这次说多少'。")
print("   s11 移植无门权重时,会把 gate 偏置初始化成 +4(开度 0.982)来'装死'。")


# ────────────────────────────────────────────────────────────────
section("实验 3:softmax 的先天缺陷 —— 没有弃权票")
# 造一个'无话可说'的 query:它与所有 key 的相似度都极低
torch.manual_seed(1)
gated, plain = make_twins()
h = torch.randn(1, 5, 64)
with torch.no_grad():
    # 让第 4 个 token 的 q 与所有 k 都近乎正交(直接把它的 hidden 置零 → q=bias)
    h[0, 4] = 0.0
_, w_plain = plain(h)
print(f"query4 与各 key 的注意力分布: {[round(v, 3) for v in w_plain[0, 0, 4].tolist()]}")
print(f"行和 = {w_plain[0, 0, 4].sum().item():.3f}  ← 就算无话可说,softmax 也强迫它把 1.0 分完")
out_plain, _ = plain(h)
print(f"无门输出范数(token4) = {out_plain[0, 4].norm().item():.3f}  ← 被迫输出一坨 value 的加权平均")
with torch.no_grad():
    gated.q_proj.weight[64:].zero_()
    gated.q_proj.bias[64:].fill_(-10.0)
out_gated, _ = gated(h)
print(f"门控输出范数(token4) = {(out_gated[0, 4] - gated.out_proj.bias).norm().item():.3f}  ← 阀门一关,噪声不进残差流")
print("=> 这就是 attention sink 的根源与解法:softmax 行和恒为 1,'不想说话'的 query")
print("   只能把概率倒进垃圾桶 token(通常是第一个);gate 给了它第二条出路 —— 输出门直接关小。")
print("   GenLIP 的另一半配套动作:Stage 1 模板干脆不放 <|vision_start|> 等特殊 token,")
print("   不给 sink 提供天然的垃圾桶(multimodal_chat_template.py 的 no_special_tokens=True)。")


# ────────────────────────────────────────────────────────────────
section("实验 4:梯度检查 —— 门那一半也在学习")
gated = GenLIPAttention(cfg_gated)
x = torch.randn(1, 6, 64)
out, _ = gated(x)
out.sum().backward()
g = gated.q_proj.weight.grad
print(f"q 那一半的梯度范数    = {g[:64].norm().item():.4f}")
print(f"gate 那一半的梯度范数 = {g[64:].norm().item():.4f}")
assert g[:64].norm() > 0 and g[64:].norm() > 0
print("=> 两半都拿到非零梯度。训练时值得监控的量:每层 sigmoid(gate) 的均值/直方图 ——")
print("   训练健康时它会缓慢分化(有的通道常开、有的常关),全部趋同到 0 或 1 都是警报。")


# ────────────────────────────────────────────────────────────────
section("实验 5(故障注入 & s11 预演):把无门 checkpoint 装进门控模型")
plain_sd = GenLIPAttention(cfg_plain).state_dict()
gated = GenLIPAttention(cfg_gated)
try:
    gated.load_state_dict(plain_sd)
except RuntimeError as e:
    msg = str(e)
    print("RuntimeError(节选):")
    for line in msg.splitlines():
        if "q_proj" in line:
            print(f"  {line.strip()[:90]}")
print("=> 无门权重的 q_proj 是 [64, 64],门控模型要 [128, 64] —— 少了 gate 那一半。")
print("   s11 移植 AIMv2(无门 ViT)时的处理:上半装载预训练 q,下半 weight=0、")
print("   bias=+4 → 门全程 0.982 开度,先当普通注意力用,微调时再让门学会关。")

print("\ns06 调试实验全部通过 ✓")
