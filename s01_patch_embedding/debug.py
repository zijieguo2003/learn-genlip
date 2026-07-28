# s01 调试实验:把 patch embedding 拆开看,再故意弄坏一次
# 运行:python debug.py
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")   # Windows GBK 控制台兼容

import torch
import torch.nn.functional as F

from genlip import GenLIPVisionEmbeddings, tiny_config


def section(title):
    print(f"\n{'═' * 62}\n  {title}\n{'═' * 62}")


torch.manual_seed(0)
cfg = tiny_config()          # patch 8, hidden 64
embed = GenLIPVisionEmbeddings(cfg)


# ────────────────────────────────────────────────────────────────
section("实验 1:形状追踪 —— 32×32 的图如何变成 16 个 token")
x = torch.randn(2, 3, 32, 32)
with torch.no_grad():
    conv_out = embed.patch_embedding(x)
    tokens = embed(x)
print(f"输入图像        : {tuple(x.shape)}          (B, C, H, W)")
print(f"Conv2d 输出     : {tuple(conv_out.shape)}   (B, D, H/p, W/p)")
print(f"flatten+transpose: {tuple(tokens.shape)}      (B, N=H/p*W/p, D)")
print(f"token 数 = (32/8) * (32/8) = {tokens.shape[1]}")


# ────────────────────────────────────────────────────────────────
section("实验 2:patch 的展平顺序 —— 先行后列(row-major)")
# 构造一张"编号图":第 k 个 8×8 patch 的所有像素都是 k(k=0..15)
numbered = torch.zeros(1, 3, 32, 32)
k = 0
for r in range(4):
    for c in range(4):
        numbered[:, :, r * 8:(r + 1) * 8, c * 8:(c + 1) * 8] = k
        k += 1
# 把卷积核手动设成"求平均"(所有权重 = 1/(3*8*8),bias=0),
# 这样每个 token 的每一维都等于该 patch 的像素均值,也就是它的编号
with torch.no_grad():
    embed.patch_embedding.weight.fill_(1.0 / (3 * 8 * 8))
    embed.patch_embedding.bias.zero_()
    tokens = embed(numbered)
print(f"每个 token 的取值(取第 0 维): {tokens[0, :, 0].round().to(torch.int64).tolist()}")
print("=> 与写入编号 0..15 完全一致:patch 按 从左到右、从上到下 展平")


# ────────────────────────────────────────────────────────────────
section("实验 3:NaViT 路径 ≡ 固定分辨率路径(同一个卷积,两种喂法)")
torch.manual_seed(1)
embed = GenLIPVisionEmbeddings(cfg)   # 恢复随机初始化
img = torch.randn(1, 3, 32, 32)
with torch.no_grad():
    out_fixed = embed(img)[0]                          # [16, 64]
    # 手动把图切成 16 个 8×8 patch(row-major),走 NaViT 分支
    p = cfg.patch_size
    patches = (
        img.reshape(1, 3, 4, p, 4, p)                  # [1,3,gh,p,gw,p]
           .permute(0, 2, 4, 1, 3, 5)                  # [1,gh,gw,3,p,p]
           .reshape(16, 3, p, p)                       # [N,3,p,p]
    )
    out_navit = embed(patches)                         # [16, 64]
diff = (out_fixed - out_navit).abs().max().item()
print(f"固定分辨率路径输出: {tuple(out_fixed.shape)}")
print(f"NaViT 路径输出    : {tuple(out_navit.shape)}")
print(f"逐元素最大差      : {diff:.2e}   (两条路径只是喂法不同,数学上同一个卷积)")
assert diff < 1e-5


# ────────────────────────────────────────────────────────────────
section("实验 4:梯度检查 —— 像素和卷积核都拿到有限非零梯度")
img = torch.randn(1, 3, 32, 32, requires_grad=True)
embed.zero_grad()
embed(img).sum().backward()
w_grad = embed.patch_embedding.weight.grad
print(f"输入梯度  : shape={tuple(img.grad.shape)}, |grad|均值={img.grad.abs().mean():.4f}, 全有限={torch.isfinite(img.grad).all().item()}")
print(f"卷积核梯度: shape={tuple(w_grad.shape)}, |grad|均值={w_grad.abs().mean():.4f}, 全有限={torch.isfinite(w_grad).all().item()}")


# ────────────────────────────────────────────────────────────────
section("实验 5(故障注入):把 channels-last 的图直接喂进来")
bad = torch.randn(1, 32, 32, 3)      # [B, H, W, C] —— numpy/PIL 世界的默认布局
try:
    embed(bad)
except RuntimeError as e:
    print(f"RuntimeError: {e}")
print("诊断:Conv2d 期望 [B, C, H, W]。看到 'expected input ... to have 3 channels' 时,")
print("      先怀疑图像布局(HWC vs CHW),这是接入自定义数据管线时最常见的一步错。")


# ────────────────────────────────────────────────────────────────
section("实验 6(读源码抠细节):官方 _init_weights 里那个够不着的分支")
# 官方 _init_weights(L864-L896)先写了
#     if isinstance(module, (nn.Linear, nn.Conv2d)):  module.weight ~ N(0, 0.02)
# 后面又写了
#     elif isinstance(module, nn.Conv2d):             trunc_normal(std=sqrt(1/fan_in))
# 但 Conv2d 永远先命中第一个分支 —— 精心设计的 fan-in 截断初始化其实是 dead code。
import torch.nn as nn
conv = nn.Conv2d(3, 64, 8, 8)
std = 0.02
conv.weight.data.normal_(mean=0.0, std=std)   # 官方实际生效的初始化
fan_in = 3 * 8 * 8
print(f"实际生效: N(0, 0.02)            -> 实测 std = {conv.weight.std().item():.4f}")
print(f"够不着的: trunc_normal(std=sqrt(1/fan_in)) 本想给 std = {(1 / fan_in) ** 0.5:.4f}")
print("=> 结论:GenLIP 的 patch 卷积实际用 N(0, 0.02) 初始化;读 if/elif 链要按顺序读。")

print("\ns01 调试实验全部通过 ✓")
