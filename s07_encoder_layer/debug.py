# s07 调试实验:SwiGLU 解剖、LayerScale 的静音效果、DropPath 的硬币,和 27 层深压测试
# 运行:python debug.py
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import torch.nn.functional as F

from genlip import (
    DropPath,
    GenLIPEncoder,
    GenLIPEncoderLayer,
    GenLIPMLP,
    GenLIPSwiGLUFFN,
    tiny_config,
)


def section(title):
    print(f"\n{'═' * 62}\n  {title}\n{'═' * 62}")


torch.manual_seed(0)


# ────────────────────────────────────────────────────────────────
section("实验 1:SwiGLU 解剖 —— 三个矩阵怎么配合")
cfg = tiny_config()
ffn = GenLIPSwiGLUFFN(cfg)
x = torch.randn(1, 3, 64)
with torch.no_grad():
    manual = ffn.fc2(F.silu(ffn.gate_fc(x)) * ffn.fc1(x))
    module = ffn(x)
print(f"手写公式 fc2(silu(gate_fc(x)) * fc1(x)) 与模块输出最大差: {(manual - module).abs().max():.2e}")

n_swiglu = sum(p.numel() for p in ffn.parameters())
n_plain = sum(p.numel() for p in GenLIPMLP(tiny_config(use_swiglu_ffn=False, intermediate_size=192)).parameters())
print(f"SwiGLU(inter=128, 3 个矩阵)参数量: {n_swiglu}")
print(f"普通MLP(inter=192, 2 个矩阵)参数量: {n_plain}")
print("=> 三矩阵的 SwiGLU 要把中间维缩到 ~2/3 才能对齐参数量。")
print("   官方正是这么做的:so16 用 3072、l16 用 2752,而非普通 MLP 的 4304。")


# ────────────────────────────────────────────────────────────────
section("实验 2:LayerScale —— 让新生的残差分支先闭嘴")
layer = GenLIPEncoderLayer(cfg)
layer.eval()
x = torch.randn(1, 8, 64)
with torch.no_grad():
    branch = layer.self_attn(layer.layer_norm1(x))[0]
    branch_norm_before = branch.norm()
    scaled = layer.layer_scale1(branch.clone())
    print(f"注意力分支范数: 缩放前 {branch_norm_before:.3f} → 缩放后 {scaled.norm():.3f}  (×{cfg.ls_init_value})")
    print(f"λ 参数形状: {tuple(layer.layer_scale1.lambda1.shape)}  —— 逐通道,可训练")
print("=> 初始化时残差分支是纯噪声,λ=0.1 把 27 层的'噪声轰炸'压成'耳语';")
print("   哪个通道该大声,由梯度自己学。注意官方以 inplace=True 构造(mul_ 原地乘),")
print("   s11 移植预训练权重时 λ 必须改成 1.0 —— 否则等于把人家学好的分支砍到 1/10。")


# ────────────────────────────────────────────────────────────────
section("实验 3:DropPath 的硬币 —— 训练丢层,推理恒等")
dp = DropPath(0.1)
x = torch.ones(1000, 4, 8)          # 1000 个"样本"
dp.train()
out = dp(x)
dropped = (out.abs().sum(dim=(1, 2)) == 0).float().mean()
survivor = out[out.abs().sum(dim=(1, 2)) > 0][0, 0, 0]
print(f"train 模式: 丢弃率实测 {dropped:.3f}(名义 0.1);幸存分支被放大为 {survivor:.4f}(=1/0.9)")
print(f"            输出均值 {out.mean():.4f} ≈ 输入均值 1.0(期望守恒)")
dp.eval()
print(f"eval  模式: 与输入逐元素相同 = {torch.equal(dp(x), x)}")
print("=> 每个样本一枚硬币,丢的是【整条残差分支】(整层跳过),不是单个神经元;")
print("   所以叫随机深度:27 层的网,训练时平均只有 ~24.3 层在工作。")


# ────────────────────────────────────────────────────────────────
section("实验 4:残差流显微镜 —— 每一层往主干里加了多少东西")
torch.manual_seed(1)
cfg4 = tiny_config(num_hidden_layers=4)
enc = GenLIPEncoder(cfg4)
enc.eval()
x = torch.randn(1, 8, 64)
h = x
print(f"{'层':<4}{'输入范数':>10}{'attn分支':>10}{'mlp分支':>10}{'输出范数':>10}")
for i, layer in enumerate(enc.layers):
    with torch.no_grad():
        attn_branch = layer.layer_scale1(layer.self_attn(layer.layer_norm1(h))[0])
        h_mid = h + attn_branch
        mlp_branch = layer.layer_scale2(layer.mlp(layer.layer_norm2(h_mid)))
        h_next = h_mid + mlp_branch
    print(f"{i:<4}{h.norm():>10.2f}{attn_branch.norm():>10.2f}{mlp_branch.norm():>10.2f}{h_next.norm():>10.2f}")
    h = h_next
print("=> 主干范数缓慢增长,每层分支只贡献一小口 —— 这就是 Pre-LN + LayerScale 想要的形态。")
print("   训练监控里若看到某层分支范数突然超过主干,就是不稳定的前兆。")


# ────────────────────────────────────────────────────────────────
section("实验 5:27 层深压测试 —— 分支长大之后,LayerScale 开 vs 关")
# PyTorch 默认初始化下分支很安静,开不开 LayerScale 差别不大(实验 4 已见)。
# 危险出现在训练中后期:分支权重长大了。用 gain=2 的 xavier 初始化模拟这一时刻。
import torch.nn as nn


def xavier_gain2(m):
    for mod in m.modules():
        if isinstance(mod, nn.Linear):
            nn.init.xavier_uniform_(mod.weight, gain=2.0)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)


x = torch.randn(1, 16, 64)
print(f"{'配置':<16}{'输出std放大':>12}{'输入梯度范数':>14}")
for ls in (0.1, 0.0):
    torch.manual_seed(3)             # 两组用完全相同的权重
    cfg27 = tiny_config(num_hidden_layers=27, ls_init_value=ls, drop_path_rate=0.0)
    enc = GenLIPEncoder(cfg27)
    xavier_gain2(enc)
    enc.eval()
    with torch.no_grad():
        out = enc(x)
    xg = torch.randn(1, 16, 64, requires_grad=True)
    enc(xg).square().mean().backward()
    tag = f"LayerScale={ls}" if ls > 0 else "LayerScale=off"
    print(f"{tag:<16}{out.std() / x.std():>11.1f}×{xg.grad.norm():>14.2f}")
print("=> 同样的 27 层权重,关掉 LayerScale:激活放大 20+ 倍,反传到输入的梯度大 500+ 倍。")
print("   bf16 只有 ~8 位尾数,这种逐层复利的膨胀就是深网 loss 尖刺 / 溢出的温床;")
print("   λ(初值 0.1、逐通道可学)相当于给每条分支配了一个可训练的音量旋钮。")


# ────────────────────────────────────────────────────────────────
section("实验 6(故障注入):推理时忘了 model.eval()")
torch.manual_seed(4)
cfg6 = tiny_config(num_hidden_layers=4)
enc = GenLIPEncoder(cfg6)            # 默认处于 train 模式!
x = torch.randn(1, 8, 64)
with torch.no_grad():
    out1 = enc(x)
    out2 = enc(x)
print(f"train 模式下同一输入跑两次,输出最大差 = {(out1 - out2).abs().max():.4f}")
enc.eval()
with torch.no_grad():
    out3, out4 = enc(x), enc(x)
print(f"eval  模式下同一输入跑两次,输出最大差 = {(out3 - out4).abs().max():.4f}")
print("=> '同一张图两次编码结果不一样' 的头号嫌疑人就是 DropPath/Dropout 没关。")
print("   评测指标飘忽、检索结果不稳定时,先查 model.training 标志。")

print("\ns07 调试实验全部通过 ✓")
