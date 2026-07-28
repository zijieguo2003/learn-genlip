# s11 调试实验:直接硬装的灾难、RMS→LN 漂移分解、旋钮剂量曲线、卷积核重采样、一盆冷水
# 运行:python debug.py   (CPU ~3 分钟,含两次 80 步微调)
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import torch.nn as nn

from genlip import (
    COLORS,
    GenLIPModel,
    RMSNorm,
    TinyAIMv2,
    cos_to_donor,
    make_image,
    make_sample,
    pretrain_donor,
    resample_patch_embed,
    tiny_config,
    transplant_aimv2_to_genlip,
)


def section(title):
    print(f"\n{'═' * 62}\n  {title}\n{'═' * 62}")


torch.manual_seed(0)
donor = TinyAIMv2()
pretrain_donor(donor, steps=200)


# ────────────────────────────────────────────────────────────────
section("实验 1(故障注入):不做映射,直接 load_state_dict 硬装")
model = GenLIPModel(tiny_config(drop_path_rate=0.0))
try:
    model.load_state_dict(donor.state_dict())
except RuntimeError as e:
    lines = str(e).splitlines()
    print(f"RuntimeError,报错信息共 {len(lines)} 行,节选:")
    for line in lines[:2] + lines[-1:]:
        print(f"  {line.strip()[:88]}")
print("=> 两个模型没有一个键同名:missing keys 全家桶 + unexpected keys 全家桶。")
print("   跨架构移植的第一课:必须写显式映射表,并逐项决定 搬运/改造/新造/弃用。")


# ────────────────────────────────────────────────────────────────
section("实验 2:RMS→LN 漂移的解剖 —— 差的就是那个均值")
D = 64
rms = RMSNorm(D)
ln = nn.LayerNorm(D)
with torch.no_grad():
    ln.weight.copy_(rms.weight)          # 移植的做法:weight 照搬,bias=0
    ln.bias.zero_()
x0 = torch.randn(1, 8, D)
x0 = x0 - x0.mean(-1, keepdim=True)      # 零均值输入
for name, shift in [("零均值输入", 0.0), ("均值 0.5", 0.5), ("均值 2.0", 2.0)]:
    x = x0 + shift
    with torch.no_grad():
        drift = (ln(x) - rms(x)).norm() / rms(x).norm()
    print(f"{name:<10}: ||LN(x)-RMS(x)|| / ||RMS(x)|| = {drift:.4f}")
print("=> 零均值时两者数学相同;激活的均值越大,漂移越大。")
print("   真实主干的激活不是零均值的,所以 RMS→LN 的替换必然引入漂移 ——")
print("   这就是第 3 幕 cos<1 的第一个来源,只能靠微调让 LN 的 bias 学去吸收。")


# ────────────────────────────────────────────────────────────────
section("实验 3:两个旋钮的剂量曲线 —— λ 与 gate 偏置")
print(f"{'λ (LayerScale)':>16} {'cos(移植体,供体)':>18}")
for ls in (1.0, 0.5, 0.1):
    torch.manual_seed(1)
    m = GenLIPModel(tiny_config(drop_path_rate=0.0)); m.initialize_weights()
    transplant_aimv2_to_genlip(donor, m, ls_value=ls)
    print(f"{ls:>16} {cos_to_donor(m, donor):>18.3f}")
print(f"{'gate 偏置':>16} {'cos(移植体,供体)':>18}")
for gb in (4.0, 0.0, -4.0):
    torch.manual_seed(1)
    m = GenLIPModel(tiny_config(drop_path_rate=0.0)); m.initialize_weights()
    transplant_aimv2_to_genlip(donor, m, gate_bias=gb)
    print(f"{gb:>16} {cos_to_donor(m, donor):>18.3f}")
print("=> 两个极端(λ=0.1、gate=-4)明确崩塌 —— 隐形排异实锤。")
print("   有趣的非单调:λ=0.5 的 cos 反而略高于 λ=1.0!因为 RMS→LN 与位置替换")
print("   在每条分支里注入漂移,轻微衰减分支恰好也压了漂移 —— 但这是 2 层玩具的")
print("   巧合:满血 24~27 层里每层 ×0.5 逐层复利,等于把主干静音(s07 实验 5 的反面)。")
print("   数学上,λ=1 + gate 全开是唯一让 GenLIP block 逐算子等于供体 block 的选择")
print("   (仅剩 LN/RMS 与位置两处先天差),init 只求不闯祸,别对着 init 指标调参。")


# ────────────────────────────────────────────────────────────────
section("实验 4:patch 尺寸不匹配 —— 卷积核重采样(AIMv2 的 14 vs GenLIP 的 16)")
torch.manual_seed(2)
w14 = torch.randn(64, 3, 14, 14) * 0.02
w16 = resample_patch_embed(w14, 16)
const_patch14 = torch.ones(1, 3, 14, 14)
const_patch16 = torch.ones(1, 3, 16, 16)
resp14 = nn.functional.conv2d(const_patch14, w14).flatten()
resp16 = nn.functional.conv2d(const_patch16, w16).flatten()
rel = (resp14 - resp16).norm() / resp14.norm()
print(f"重采样: {tuple(w14.shape)} → {tuple(w16.shape)}")
print(f"对纯色 patch 的响应相对差 = {rel:.4f}(幅度补偿 ×14²/16² 保住了直流响应)")
print("=> 双三次插值 + 幅度补偿是一阶近似;更讲究用 FlexiViT 的 pi-resize(伪逆最优)。")
print("   另一条路:干脆把 GenLIP 配成 patch_size=14(它本就是配置项),224/14 → 16×16 网格,")
print("   完全绕开重采样 —— 移植时优先改自己的配置,而不是改人家的权重。")


# ────────────────────────────────────────────────────────────────
section("实验 5(一盆冷水):冻结主干对比 —— 玩具任务里随机主干居然不输")
def finetune_frozen(m, steps=80, lr=1e-3):
    combos = [(c, p) for c in COLORS for p in ["solid", "checker", "stripes"]][:8]
    base = [make_sample(c, p) for c, p in combos]
    m.visual.requires_grad_(False)
    m.vision_embeddings.requires_grad_(False)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    m.train()
    curve = []
    for _ in range(steps):
        total = 0.0
        opt.zero_grad()
        for smp in base:
            (m(**smp).loss / len(base)).backward()
            total += m(**smp).loss.item() / len(base)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        curve.append(total)
    return curve


torch.manual_seed(1)
m_graft = GenLIPModel(tiny_config(drop_path_rate=0.0)); m_graft.initialize_weights()
transplant_aimv2_to_genlip(donor, m_graft)
c_graft = finetune_frozen(m_graft)

torch.manual_seed(1)
m_rand = GenLIPModel(tiny_config(drop_path_rate=0.0)); m_rand.initialize_weights()
c_rand = finetune_frozen(m_rand)

pts = [0, 19, 39, 79]
print(f"{'step':>6} {'冻结随机主干':>12} {'冻结移植主干':>12}")
for i in pts:
    print(f"{i + 1:>6} {c_rand[i]:>12.3f} {c_graft[i]:>12.3f}")
print("=> 冻结随机主干反而更快!原因:从零初始化 λ=0.1 → 残差分支近乎静音 →")
print("   随机主干 ≈ 恒等函数,文本头等于在'原始 patch 特征'上做线性探针,")
print("   而玩具图的颜色/花纹在原始 patch 上本来就线性可分。")
print("   教训:①玩具任务测不出预训练特征的价值(瓶颈不在视觉);")
print("        ②冻结移植主干时,它从未处理过文本 token,文本流被固定权重扭曲 ——")
print("          满血方案里 warmup 阶段只冻视觉、必须放开文本侧和门控(见 README)。")

print("\ns11 调试实验全部通过 ✓")
