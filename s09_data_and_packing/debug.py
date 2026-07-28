# s09 调试实验:token 显微镜、打包解剖、dense/flex 语义对拍、打包损失等价性、边界泄漏
# 运行:python debug.py
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import torch

from genlip import (
    IGNORE_INDEX,
    TOK,
    VOCAB,
    GenLIPModel,
    flex_mask_dense,
    get_hybrid_attn_mask,
    pack_samples,
    process_sample_toy,
    render_mask,
    tiny_config,
)


def section(title):
    print(f"\n{'═' * 62}\n  {title}\n{'═' * 62}")


torch.manual_seed(0)


# ────────────────────────────────────────────────────────────────
section("实验 1:token 显微镜 —— 一条样本的每个座位")
s = process_sample_toy("red", "checker")
print(f"{'idx':>3} {'input_id':>8} {'label':>6} {'img?':>5} {'flex':>5} {'t':>3} {'h':>3} {'w':>3}   含义")
for i in range(s["input_ids"].shape[0]):
    iid, lab = int(s["input_ids"][i]), int(s["labels"][i])
    meaning = "图像patch" if s["image_mask"][i] else f"文本 '{VOCAB[iid]}'"
    lab_s = "-100" if lab == IGNORE_INDEX else f"'{VOCAB[lab]}'"
    if i in (2, 13):
        print("  ⋮      (中间省略)")
    if 2 <= i <= 13:
        continue
    print(f"{i:>3} {iid:>8} {lab_s:>6} {str(bool(s['image_mask'][i])):>5} {int(s['flex_indicators'][i]):>5} "
          f"{int(s['position_ids'][0, i]):>3} {int(s['position_ids'][1, i]):>3} {int(s['position_ids'][2, i]):>3}   {meaning}")
print("=> 这张表就是官方 process_sample 的完整产出规格。接自定义数据时,")
print("   先 dump 这张表逐列检查,比盯 loss 曲线猜有效率得多。")


# ────────────────────────────────────────────────────────────────
section("实验 2:打包解剖 —— 三个样本进一条序列")
samples = [process_sample_toy(*cp) for cp in [("red", "solid"), ("green", "checker"), ("blue", "stripes")]]
packed = pack_samples(samples)
cu = packed["cu_seqlens"]
print(f"cu_seqlens = {cu.tolist()}   (由 position_ids 的 t 轴回落恢复,pos2culen)")
print(f"sample_ids(每 19 一采样)= {packed['sample_ids'][0, ::19].tolist()}")
print(f"边界位置 {cu[1:-1].tolist()} 的 label 被强制置 -100(官方 collator L139)")
print(f"打包后 pixel_values: {tuple(packed['pixel_values'].shape)}  (3 张图沿 batch 维摞起)")
print("=> 为什么要灭口边界 label:shift 后'样本 A 的最后一个 token'会去预测")
print("   '样本 B 的第一个 token'—— 这对是跨样本的假监督,必须打掉。实验 5 演示后果。")
print("   (Stage 1 里每个样本第一位是图像、label 本来就是 -100,这行是双保险;")
print("    文本开头的样本混进来时它才是唯一的防线。)")


# ────────────────────────────────────────────────────────────────
section("实验 3:dense(s03) 与 flex 谓词 —— Stage 1 数据下严格等价")
dense = get_hybrid_attn_mask(packed["image_mask"])
flex = flex_mask_dense(packed["sample_ids"], packed["flex_indicators"])
print(f"dense 掩码: {tuple(dense.shape)},flex 谓词物化: {tuple(flex.shape)}")
print(f"逐格不同的数量 = {int((dense != flex).sum())} / {dense.numel()}")
assert torch.equal(dense, flex)
print("=> 单图开头 + 单段文本(Stage 1 形态)时,pair 隔离和 (causal&同样本)|(同图) 画出的")
print("   是同一张表。官方训练开 use_flex_attn=true 走 flex,数学不变、速度起飞")
print("   (block mask 跳过全 0 块,16384 序列上是数量级的差别)。")


# ────────────────────────────────────────────────────────────────
section("实验 4:两条路径分叉的时刻 —— 一条样本里有两张图")
# 单样本 [V1 V1 T1 T1 V2 V2 T2 T2](比如交错图文文档 / 多轮对话)
image_mask = torch.tensor([[1, 1, 0, 0, 1, 1, 0, 0]], dtype=torch.bool)
sample_ids = torch.zeros(1, 8, dtype=torch.long)               # 全是同一个样本
flex_ind = torch.tensor([[1, 1, 0, 0, 2, 2, 0, 0]])            # 模型侧会给每图独立编号!
dense = get_hybrid_attn_mask(image_mask)
flex = flex_mask_dense(sample_ids, flex_ind)
labels = ["a0", "a1", "x0", "x1", "b0", "b1", "y0", "y1"]
print("dense(pair 隔离):                     flex(样本内 causal + 图内双向):")
d_lines = render_mask(dense[0], labels).splitlines()
f_lines = render_mask(flex[0], labels).splitlines()
for dl, fl in zip(d_lines, f_lines):
    print(f"{dl}      {fl}")
diff = (dense != flex).sum()
print(f"\n不同的格子:{int(diff)} 个。关键差异:")
print("  flex 下 y(第二段文本)能看到 a、x(前一对的图文)—— 跨 pair 的因果上文;")
print("  dense 下每个 pair 是孤岛,y 只能看到 b。")
print("=> 生产训练用的是 flex 语义(常规 MLLM 语义);dense 是 sdpa 后备路径。")
print("   Stage 1 单图样本两者恰好重合;Stage 2 多轮/多图数据上,后备路径并不忠实!")


# ────────────────────────────────────────────────────────────────
section("实验 5:打包损失 ≡ 逐样本损失的加权平均(数值证明)")
torch.manual_seed(7)
model = GenLIPModel(tiny_config(drop_path_rate=0.0))
model.initialize_weights()
model.eval()

per_losses, per_counts = [], []
for smp in samples:
    inputs = {k: smp[k] for k in ["input_ids", "labels", "image_mask", "position_ids", "pixel_values", "image_grid_thw"]}
    inputs = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) and v.dim() == 1 else v) for k, v in inputs.items()}
    inputs["position_ids"] = smp["position_ids"]
    out = model(**inputs)
    n_valid = int((smp["labels"][1:] != IGNORE_INDEX).sum())
    per_losses.append(out.loss.item())
    per_counts.append(n_valid)

inputs = {k: packed[k] for k in ["input_ids", "labels", "image_mask", "position_ids", "pixel_values", "image_grid_thw"]}
packed_loss = model(**inputs, attention_mask=flex_mask_dense(packed["sample_ids"], packed["flex_indicators"])).loss.item()

weighted = sum(l * n for l, n in zip(per_losses, per_counts)) / sum(per_counts)
print(f"逐样本损失 = {[f'{v:.6f}' for v in per_losses]},有效 token 数 = {per_counts}")
print(f"加权平均   = {weighted:.6f}")
print(f"打包损失   = {packed_loss:.6f}   (差 {abs(weighted - packed_loss):.2e})")
assert abs(weighted - packed_loss) < 1e-4
print("=> 打包只是省座位,不改数学:掩码隔离 + 位置重启 + 边界灭口,三件套缺一不可。")
print("   注意是【按 token 数加权】:CE(mean) 天然把长 caption 的样本权重放大 ——")
print("   这也是 packing 训练与 per-sample 平均的细微语义差别。")


# ────────────────────────────────────────────────────────────────
section("实验 6(故障注入):不灭口边界 label 会怎样")
# 用两条纯文本'样本'看得最清楚(Stage 1 真样本图像开头,边界本来就是 -100)
t1 = torch.tensor([TOK["red"], TOK["solid"], TOK["<eos>"]])
t2 = torch.tensor([TOK["blue"], TOK["checker"], TOK["<eos>"]])
packed_ids = torch.cat([t1, t2])
labels_good = packed_ids.clone()
labels_good[len(t1)] = IGNORE_INDEX          # 灭口:样本 2 的第一个 token
labels_bad = packed_ids.clone()              # 忘了灭口

for name, lab in [("灭口后", labels_good), ("忘灭口", labels_bad)]:
    pairs = []
    for pos in range(len(packed_ids) - 1):
        target = lab[pos + 1]
        if target != IGNORE_INDEX:
            pairs.append(f"'{VOCAB[packed_ids[pos]]}'→'{VOCAB[target]}'")
    print(f"{name}的监督对: {', '.join(pairs)}")
print("=> 忘灭口多出一对 '<eos>'→'blue':样本 1 的结尾被要求预测样本 2 的开头。")
print("   模型会白白花容量去学'红色实心之后来蓝色棋盘'这种数据集排列的噪声;")
print("   打包顺序每个 epoch 都在变,这个假信号还会自相矛盾。")

print("\ns09 调试实验全部通过 ✓")
