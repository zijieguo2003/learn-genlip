# s03 调试实验:段与 pair 的解剖、packing 隔离、两个隐蔽行为、一次穷举考古
# 运行:python debug.py
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import itertools

import torch

from genlip import _create_single_modality_attn_mask, get_hybrid_attn_mask, render_mask


def section(title):
    print(f"\n{'═' * 62}\n  {title}\n{'═' * 62}")


# ────────────────────────────────────────────────────────────────
section("实验 1:段(segment)与配对(pair)的解剖")
mask = torch.tensor([[0, 0, 1, 1, 1, 0, 0, 1, 1, 0]], dtype=torch.bool)
is_modality = mask.int()
prepended = torch.cat((torch.zeros(1, 1, dtype=torch.int), is_modality), dim=-1)
diffs = torch.diff(prepended, dim=-1)
segment_ids = torch.cumsum((diffs != 0).int(), dim=-1)
pair_ids = (segment_ids + 1) // 2
print(f"模态掩码    : {mask[0].int().tolist()}   (1=图像, 0=文本)")
print(f"差分 diffs  : {diffs[0].tolist()}   (±1 处 = 段边界)")
print(f"segment_ids : {segment_ids[0].tolist()}")
print(f"pair_ids    : {pair_ids[0].tolist()}")
print("=> 段 (1,2) 捆成 pair1,段 (3,4) 捆成 pair2:每张图和它后面的文字是一对;")
print("   开头的纯文本自己占 pair0 —— 记住这一点,实验 5 它会闹脾气。")


# ────────────────────────────────────────────────────────────────
section("实验 2:两个样本打包后的 12×12 可见性 —— pair 就是隔离墙")
# 样本 A:2 个视觉 + 3 个文本;样本 B:3 个视觉 + 2 个文本;背靠背拼进一条序列
packed = torch.tensor([[1, 1, 0, 0, 0, 1, 1, 1, 0, 0]], dtype=torch.bool)
hybrid = get_hybrid_attn_mask(packed)
labels = ["a0", "a1", "x0", "x1", "x2", "b0", "b1", "b2", "y0", "y1"]
print("[样本A: a=图 x=文] + [样本B: b=图 y=文]\n")
print(render_mask(hybrid[0], labels))
cross = hybrid[0, 5:, :5].any() or hybrid[0, :5, 5:].any()
print(f"\n跨样本可见格子数 = {int(hybrid[0, 5:, :5].sum() + hybrid[0, :5, 5:].sum())}")
assert not cross
print("=> 不用显式传样本边界,pair 结构天然把两个样本隔开 —— 这就是 s09 packing 的地基。")


# ────────────────────────────────────────────────────────────────
section("实验 3:文本为什么必须因果 —— 用 mask 直接检定")


def find_text_leaks(hybrid_2d, modality_1d):
    """扫描所有 (文本 query, 文本 key, k>q) 的亮格 —— 任何一个都是未来泄漏。"""
    L = hybrid_2d.shape[0]
    leaks = []
    for q in range(L):
        for k in range(q + 1, L):
            if (not modality_1d[q]) and (not modality_1d[k]) and hybrid_2d[q, k]:
                leaks.append((q, k))
    return leaks


mask = torch.tensor([[1, 1, 1, 0, 0, 0]], dtype=torch.bool)
hybrid = get_hybrid_attn_mask(mask)
print(f"正常 mask 的文本未来泄漏: {find_text_leaks(hybrid[0], mask[0])}")

bad = hybrid.clone()
bad[0, 3, 5] = True          # 手抖:让 T0 看到 T2
print(f"手动打穿 (q=3,k=5) 后    : {find_text_leaks(bad[0], mask[0])}")
print("=> 训练自己写的 mask 前,先跑一遍这个 8 行的泄漏检测器;")
print("   有泄漏时的典型症状:loss 低得离谱(文本抄未来答案),下游一塌糊涂。")


# ────────────────────────────────────────────────────────────────
section("实验 4(隐蔽行为一):相邻的两张图会被焊成一张")
# 数据是"两张 2-token 的图背靠背 + 文本",但 mask 只是连续的 1,段检测分不开它们
two_imgs = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.bool)
hybrid = get_hybrid_attn_mask(two_imgs)
labels = ["a0", "a1", "b0", "b1", "t0", "t1"]
print(render_mask(hybrid[0], labels))
print("\n=> 图 a 和图 b 的 token 互相全可见(4×4 全亮)——dense 掩码只认'连续段',")
print("   分不清段里有几张图。官方的 FlexAttention 路径(s09)给每张图发独立的")
print("   frame_indicator,能把它们隔开:这是 dense 路径与 flex 路径一个真实的语义差异。")
print("   Stage 1 每样本只有一张图,两条路径等价;多图对话数据(Stage 2)就有区别了。")


# ────────────────────────────────────────────────────────────────
section("实验 5(隐蔽行为二):开头的纯文本是'孤岛'")
lead_text = torch.tensor([[0, 0, 1, 1, 0, 0]], dtype=torch.bool)
hybrid = get_hybrid_attn_mask(lead_text)
labels = ["s0", "s1", "V0", "V1", "t0", "t1"]
print(render_mask(hybrid[0], labels))
print("\n=> 开头文本 s0 s1(pair0)对后面所有 token 不可见,后面的文本 t 也看不到 s!")
print("   若把 system prompt 或指令放在图前面,它会被隔离在孤岛上。")
print("   官方数据模板把指令放在图后面(<image>Describe this image...),恰好避开;")
print("   自定义数据时这是最容易踩中的暗礁。")


# ────────────────────────────────────────────────────────────────
section("实验 6(穷举考古):官方那行'最后一行修补'是不是死代码?")


def build_mask_without_patch(mask):
    """复刻官方函数,但删掉最后的 hybrid_mask[:, -1, :] |= is_in_last_pair。"""
    bs, seq_len = mask.shape
    is_modality = mask.int()
    prepended = torch.cat((torch.zeros(bs, 1, dtype=is_modality.dtype), is_modality), dim=-1)
    diffs = torch.diff(prepended, dim=-1)
    segment_ids = torch.cumsum((diffs != 0).int(), dim=-1)
    pair_ids = (segment_ids + 1) // 2
    same_pair = pair_ids.unsqueeze(2) == pair_ids.unsqueeze(1)
    hybrid = same_pair & mask.unsqueeze(1)
    q_text, k_text = (~mask).unsqueeze(2), (~mask).unsqueeze(1)
    causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool)).unsqueeze(0)
    return hybrid | (same_pair & q_text & k_text & causal)


L = 12
diff_count = 0
for bits in itertools.product([0, 1], repeat=L):
    m = torch.tensor([bits], dtype=torch.bool)
    with_patch = _create_single_modality_attn_mask(m)
    without = build_mask_without_patch(m)
    if not torch.equal(with_patch, without):
        diff_count += 1
        print(f"发现差异的 mask: {bits}")
print(f"穷举 2^{L} = {2 ** L} 种模态排布,修补前后结果不同的:{diff_count} 种")
print("=> 0 种。原因:最后一个 query 已是序列末尾 ——")
print("   同 pair 的模态 key 本就可见,同 pair 的文本 key 全在它'过去'、因果也已放行,")
print("   所以'补看整个最后 pair'永远补不进新格子。这是一行防御性死代码。")
print("   (工程启示:对 mask 这类正确性攸关的代码,官方宁可多补一行保险。)")

print("\ns03 调试实验全部通过 ✓")
