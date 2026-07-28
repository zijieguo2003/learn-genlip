# s02 调试实验:masked_scatter 的顺序、数量与梯度,再故意弄坏两次
# 运行:python debug.py
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import torch

from genlip import (
    IMAGE_INPUT_INDEX,
    GenLIPVisionEmbeddings,
    build_text_embeddings,
    merge_multimodal_embeddings,
    tiny_config,
)


def section(title):
    print(f"\n{'═' * 62}\n  {title}\n{'═' * 62}")


torch.manual_seed(0)
cfg = tiny_config()


# ────────────────────────────────────────────────────────────────
section("实验 1(故障注入):忘记替换 -200 哨兵,embedding 直接崩")
embeddings, in_proj = build_text_embeddings(cfg)
input_ids = torch.cat([torch.full((4,), IMAGE_INPUT_INDEX), torch.tensor([11, 7, 23])]).unsqueeze(0)
print(f"input_ids = {input_ids[0].tolist()}")
try:
    embeddings(input_ids)
except IndexError as e:
    print(f"IndexError: {e}")
print("诊断:nn.Embedding 是查表,-200 不是合法行号。官方在 process_sample 里")
print("      (train_genlip_stage1.py L265-L266)先记 image_mask,再把 -200 填成 0。")

image_mask = input_ids == IMAGE_INPUT_INDEX
input_ids = input_ids.masked_fill(image_mask, 0)
print(f"修复后 input_ids = {input_ids[0].tolist()},embedding 正常:{tuple(embeddings(input_ids).shape)}")


# ────────────────────────────────────────────────────────────────
section("实验 2:masked_scatter 解剖 —— 只有 mask=True 的位置被替换")
D = cfg.hidden_size
input_embeds = torch.zeros(1, 7, D)                      # 文本嵌入统一填 0,便于观察
image_embeds = torch.arange(1, 5).float().view(1, 4, 1).expand(1, 4, D)  # 4 个视觉词:1,2,3,4
merged = merge_multimodal_embeddings(input_embeds, image_embeds, image_mask)
print(f"image_mask     = {image_mask[0].int().tolist()}")
print(f"merged 每个位置的值(取第 0 维) = {merged[0, :, 0].tolist()}")
print("=> 视觉词 1,2,3,4 依次填进 4 个 True 位置;文本位置(0)原样保留")
print("=> '依次' 就是 s01 的 patch 展平顺序:第 k 个 patch 落在第 k 个占位符上")


# ────────────────────────────────────────────────────────────────
section("实验 3(故障注入):视觉词数量与占位数量不一致")
too_few = torch.randn(1, 3, D)     # 只给 3 个视觉词,但 mask 里有 4 个 True
try:
    merge_multimodal_embeddings(input_embeds, too_few, image_mask)
except RuntimeError as e:
    print(f"少给 → RuntimeError: {str(e)[:80]}...")

too_many = torch.arange(1, 7).float().view(1, 6, 1).expand(1, 6, D)  # 多给 2 个
merged = merge_multimodal_embeddings(input_embeds, too_many, image_mask)
print(f"多给 → 不报错!merged = {merged[0, :, 0].tolist()}")
print("      多出来的视觉词 5,6 被【静默丢弃】——这是最危险的一种错。")
print("      官方因此在 process_sample 里硬校验(train_genlip_stage1.py L250):")
print("      if image_mask.sum() != image_token_num: return None  # 直接丢样本")


# ────────────────────────────────────────────────────────────────
section("实验 4:梯度的分流 —— 占位 token 的 embedding 学不到任何东西")
torch.manual_seed(1)
embeddings, in_proj = build_text_embeddings(cfg)
vision = GenLIPVisionEmbeddings(cfg)

ids = torch.cat([torch.full((16,), IMAGE_INPUT_INDEX), torch.tensor([11, 7, 23])]).unsqueeze(0)
image_mask = ids == IMAGE_INPUT_INDEX
ids = ids.masked_fill(image_mask, 0)          # 占位符查 embedding 第 0 行

input_embeds = in_proj(embeddings(ids))
image_embeds = vision(torch.randn(1, 3, 32, 32))
merged = merge_multimodal_embeddings(input_embeds, image_embeds, image_mask)
merged.sum().backward()

g = embeddings.weight.grad
conv_g = vision.patch_embedding.weight.grad
print(f"embedding 第 0 行(被占位符查过 16 次)grad 范数 = {g[0].norm():.4f}")
print(f"embedding 第 11/7/23 行(真实文本)  grad 范数 = {g[11].norm():.4f} / {g[7].norm():.4f} / {g[23].norm():.4f}")
print(f"patch 卷积核                        grad 范数 = {conv_g.norm():.4f}")
print("=> masked_scatter 把占位位置的梯度全部改道给了视觉词(卷积核),")
print("   第 0 行虽然被查了 16 次,却因为输出被覆盖而拿到 0 梯度。")
assert g[0].norm() == 0 and g[11].norm() > 0 and conv_g.norm() > 0


# ────────────────────────────────────────────────────────────────
section("实验 5:l16 的 in_proj —— text_embed_dim(1024) != hidden(1152)")
cfg_l16 = tiny_config(hidden_size=64, text_embed_dim=48)   # 按 l16 比例缩小演示
embeddings, in_proj = build_text_embeddings(cfg_l16)
ids = torch.tensor([[1, 2, 3]])
x = embeddings(ids)
y = in_proj(x)
print(f"embedding 输出: {tuple(x.shape)}  (text_embed_dim=48)")
print(f"in_proj  输出 : {tuple(y.shape)}  (hidden_size=64)  in_proj = {type(in_proj).__name__}")
cfg_so16 = tiny_config()
_, in_proj2 = build_text_embeddings(cfg_so16)
print(f"so16 两维相等 : in_proj = {type(in_proj2).__name__}(白过一趟,零开销)")

print("\ns02 调试实验全部通过 ✓")
