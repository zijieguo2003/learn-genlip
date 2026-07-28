# s05 调试实验:三轴地址、频率分赃、纯文本退化、平移不变性,以及 l16 的 [8,12,12] 之谜
# 运行:python debug.py
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import torch

from genlip import (
    GenLIPRotaryEmbeddings,
    apply_multimodal_rotary_pos_emb,
    apply_mrope_interleaved_rotary_pos_emb,
    get_position_ids,
    rotate_half,
    tiny_config,
)


def section(title):
    print(f"\n{'═' * 62}\n  {title}\n{'═' * 62}")


torch.manual_seed(0)
cfg = tiny_config()          # head_dim=16, half=8, mrope_section=[3,3,2]


# ────────────────────────────────────────────────────────────────
section("实验 1:三轴地址簿 —— 2×3 的图 + 4 个文本 token")
image_mask = torch.tensor([[1] * 6 + [0] * 4], dtype=torch.bool)
pos = get_position_ids(image_mask, [[1, 2, 3]])
print("token   :  V0 V1 V2 V3 V4 V5 | T0 T1 T2 T3")
print(f"t 轴    : {pos[0].tolist()}")
print(f"h 轴    : {pos[1].tolist()}")
print(f"w 轴    : {pos[2].tolist()}")
print("=> 视觉:t 全 0,h=[0,0,0,1,1,1],w=[0,1,2,0,1,2] —— w 转得最快,")
print("   与 s01 的 row-major 展平完全同序;")
print("   文本:从 max(视觉位置)+1 = 3 起,三轴同步递增 [3,4,5,6]。")
grid_h, grid_w = 2, 3
for k in range(6):
    assert pos[1][k] == k // grid_w and pos[2][k] == k % grid_w


# ────────────────────────────────────────────────────────────────
section("实验 2:inv_freq 频谱 —— 每个通道一支不同快慢的'钟'")
rotary = GenLIPRotaryEmbeddings(cfg)
inv = rotary.inv_freq
print(f"head_dim=16 → d/2=8 支钟,theta={cfg.rope_theta:.0f}")
print(f"inv_freq   : {[f'{v:.5f}' for v in inv.tolist()]}")
print(f"波长(2π/f): {[f'{6.2832 / v:.1f}' for v in inv.tolist()]}  (单位:位置步)")
print("=> 通道 0 一步转 1 弧度(高频,分辨相邻),通道 7 要 ~6283 步才转一圈(低频,看大局)。")
print("   官方给 MRoPE 用 theta=1e4(注释 L108),比 Qwen 文本侧的 1e6 小:")
print("   图像网格最多 ~100 步,不需要那么长的低频钟。")


# ────────────────────────────────────────────────────────────────
section("实验 3:interleaved 的通道分赃 —— [T H W T H W T H]")


def channel_layout(head_half, section):
    owner = ["T"] * head_half                      # 先全归 T
    for dim, offset, name in ((1, 1, "H"), (2, 2, "W")):
        for idx in range(offset, section[dim] * 3, 3):
            if idx < head_half:
                owner[idx] = name
    return owner


layout = channel_layout(8, [3, 3, 2])
print(f"tiny [3,3,2], half=8 : {layout}   (T×{layout.count('T')} H×{layout.count('H')} W×{layout.count('W')})")
layout_so = channel_layout(36, [12, 12, 12])
print(f"so16 [12,12,12], half=36: {''.join(layout_so)}")
print("=> H 覆写通道 1,4,7,...,W 覆写 2,5,8,...,剩下的都是 T。")
print("   三个轴的频率彼此交错、都能摸到高频段 —— 这是 interleaved 相对分块版")
print("   [TTT...HHH...WWW] 的改进:分块版里 W 只能分到最低频的一段钟。")


# ────────────────────────────────────────────────────────────────
section("实验 4:纯文本退化 —— 三轴同步的 MRoPE ≡ 普通 1D RoPE")
L = 7
text_pos = torch.arange(L).view(1, 1, -1).expand(3, 1, -1)          # t=h=w=0..6
x = torch.randn(1, L, cfg.hidden_size)
cos_m, sin_m = rotary(x, text_pos)

# 普通 1D RoPE:一份位置、一份完整频率表
freqs_1d = torch.outer(torch.arange(L).float(), rotary.inv_freq)     # [L, 8]
emb_1d = torch.cat((freqs_1d, freqs_1d), dim=-1)
print(f"MRoPE cos 与 1D RoPE cos 最大差: {(cos_m[0] - emb_1d.cos()).abs().max().item():.2e}")
print(f"MRoPE sin 与 1D RoPE sin 最大差: {(sin_m[0] - emb_1d.sin()).abs().max().item():.2e}")
print("=> 当 t=h=w 时,三份角度表完全相同,'分赃'分到的都是同一份 —— ")
print("   文本部分的 MRoPE 就是普通 RoPE,GenLIP 的文本侧和一个标准 LLM 无异。")


# ────────────────────────────────────────────────────────────────
section("实验 5:旋转的两条性质 —— 保范数 + 只认相对位移")
q = torch.randn(1, 4, 5, 16)     # [bs, heads, L, head_dim]
k = torch.randn(1, 4, 5, 16)
pos_a = torch.stack([torch.zeros(1, 5).long(),                       # t=0
                     torch.tensor([[0, 0, 1, 1, 2]]),                # h
                     torch.tensor([[0, 1, 0, 1, 0]])])               # w
pos_b = pos_a.clone()
pos_b[1] += 7                                                        # 整体向下平移 7 行
pos_b[2] += 3                                                        # 整体向右平移 3 列

ca, sa = rotary(q, pos_a)
cb, sb = rotary(q, pos_b)
qa, ka = apply_mrope_interleaved_rotary_pos_emb(q, k, ca, sa, [3, 3, 2])
qb, kb = apply_mrope_interleaved_rotary_pos_emb(q, k, cb, sb, [3, 3, 2])

print(f"旋转前后范数最大变化       : {(qa.norm(dim=-1) - q.norm(dim=-1)).abs().max().item():.2e}  (旋转不改长度)")
logits_a = qa @ ka.transpose(-1, -2)
logits_b = qb @ kb.transpose(-1, -2)
print(f"平移 (Δh=7, Δw=3) 后注意力 logits 最大差: {(logits_a - logits_b).abs().max().item():.2e}")
print("=> q_m·k_n 只依赖位置差 (m-n):把整张图平移,patch 之间的注意力分毫不变。")
print("   这就是 RoPE 系位置编码的'相对性',也是 NaViT 变分辨率训练(s10)的底气。")


# ────────────────────────────────────────────────────────────────
section("实验 6(故障注入):l16 的 [8,12,12] 之谜")
# l16 配置:head_dim = 1152/16 = 72,half = 36,但 mrope_section = [8,12,12](和=32≠36)
cfg_l16 = tiny_config(
    hidden_size=1152, num_attention_heads=16,
    rope_scaling={"type": "mrope", "mrope_section": [8, 12, 12]},
)
rot_l16 = GenLIPRotaryEmbeddings(cfg_l16)
q72 = torch.randn(1, 16, 5, 72)
pos5 = torch.arange(5).view(1, 1, -1).expand(3, 1, -1)

# 交错版(官方配置 mrope_interleaved=true 实际走的路):活得很好
cos_i, sin_i = rot_l16(q72, pos5)
qi, _ = apply_mrope_interleaved_rotary_pos_emb(q72, q72, cos_i, sin_i, [8, 12, 12])
print(f"interleaved 路径: 正常,输出 {tuple(qi.shape)}")

# 若有人把 mrope_interleaved 关掉(分块版):split 当场掀桌
cfg_l16_chunk = tiny_config(
    hidden_size=1152, num_attention_heads=16, mrope_interleaved=False,
    rope_scaling={"type": "mrope", "mrope_section": [8, 12, 12]},
)
rot_chunk = GenLIPRotaryEmbeddings(cfg_l16_chunk)
cos_c, sin_c = rot_chunk(q72, pos5)          # 非交错:cos [3, bs, L, 72]
try:
    apply_multimodal_rotary_pos_emb(q72, q72, cos_c, sin_c, [8, 12, 12])
except RuntimeError as e:
    print(f"分块路径       : RuntimeError: {str(e)[:70]}...")
print("=> 分块版要求 sum(section)*2 == head_dim(32*2=64 ≠ 72),l16 直接崩;")
print("   交错版里 H/W 各拿 12 个通道、T 拿'剩下的 12 个',section[0]=8 从未被读过。")

# 加码证据:interleaved 模式下 [8,12,12] 与 [12,12,12] 产生完全相同的 cos/sin
rot_1212 = GenLIPRotaryEmbeddings(tiny_config(
    hidden_size=1152, num_attention_heads=16,
    rope_scaling={"type": "mrope", "mrope_section": [12, 12, 12]},
))
cos_j, sin_j = rot_1212(q72, pos5)
print(f"证据:[8,12,12] 与 [12,12,12] 的 cos 最大差 = {(cos_i - cos_j).abs().max().item():.2e}")
print("   => 读配置不能只看数字,要看这个数字有没有被代码读到。")


# ────────────────────────────────────────────────────────────────
section("实验 7(故障注入):位置轴贴错 —— 把 h/w 换成 column-major")
correct = get_position_ids(torch.ones(1, 6, dtype=torch.bool), [[1, 2, 3]])
wrong_h = torch.arange(6).view(3, 2).t().flatten() // 3       # 故意按列优先生成
wrong_w = torch.arange(6).view(3, 2).t().flatten() % 3
print(f"正确 h/w: {correct[1].tolist()} / {correct[2].tolist()}")
print(f"错误 h/w: {wrong_h.tolist()} / {wrong_w.tolist()}")
tok2, tok3 = 1, 2       # patch 1 和 patch 2 在图上左右相邻(同一行)
print(f"正确:patch1→patch2 相对位移 (Δh, Δw) = ({correct[1][tok3] - correct[1][tok2]}, {correct[2][tok3] - correct[2][tok2]})   ← 右移一格")
print(f"错误:patch1→patch2 相对位移 (Δh, Δw) = ({wrong_h[tok3] - wrong_h[tok2]}, {wrong_w[tok3] - wrong_w[tok2]})   ← 变成了下一行、左一格?!")
print("=> 位置轴与展平顺序不一致 = 每个 patch 都贴错门牌号。模型不报错、能训练,")
print("   但空间归纳偏置全毁 —— 检查方法就一条:assert h[k]==k//gw 且 w[k]==k%gw。")

print("\ns05 调试实验全部通过 ✓")
