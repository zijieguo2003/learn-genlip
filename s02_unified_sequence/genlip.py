# learn-genlip · s02 —— 统一序列:图和文坐进同一排座位
#
# 对应官方源码:veomni/models/transformers/genlip/genlip_modeling.py
#   - 常量           (veomni/data/constants.py: IGNORE_INDEX=-100, IMAGE_INPUT_INDEX=-200)
#   - 文本嵌入与投影  (GenLIPModel.__init__ L924-L931)
#   - masked_scatter (GenLIPModel.forward  L1429-L1437)
#
# 运行:python genlip.py
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")   # Windows GBK 控制台兼容

import torch
import torch.nn as nn


# ═══════════════════════════ s01:Patch Embedding ═══════════════════════════

class GenLIPConfig:
    """GenLIP 配置(教学版,字段随章节增长,命名与官方 GenLIPConfig 一致)。"""

    def __init__(
        self,
        num_channels=3,
        patch_size=16,
        hidden_size=1152,
        vocab_size=151936,        # ── s02 新增:文本词表(官方默认 Qwen 系词表)
        text_embed_dim=None,      # ── s02 新增:文本嵌入维度,None 则与 hidden_size 相同
        **kwargs,
    ):
        self.num_channels = num_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        # 与官方 L148 一致:text_embed_dim 缺省时退化为 hidden_size
        self.text_embed_dim = text_embed_dim if text_embed_dim is not None else hidden_size
        for k, v in kwargs.items():
            setattr(self, k, v)


def tiny_config(**overrides):
    """全教程通用的 tiny 配置:32×32 图 / patch 8 → 4×4=16 个视觉 token。"""
    defaults = dict(num_channels=3, patch_size=8, hidden_size=64, vocab_size=64)
    defaults.update(overrides)
    return GenLIPConfig(**defaults)


class GenLIPVisionEmbeddings(nn.Module):
    """图像分词器:一个 Conv2d(kernel=stride=patch_size)。详见 s01。"""

    def __init__(self, config: GenLIPConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.patch_size = config.patch_size

        self.patch_embedding = nn.Conv2d(
            in_channels=config.num_channels,
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor = None) -> torch.Tensor:
        target_dtype = self.patch_embedding.weight.dtype
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))

        if patch_embeds.shape[-1] * patch_embeds.shape[-2] == 1:
            patch_embeds = patch_embeds.squeeze()                    # NaViT 路径
        else:
            patch_embeds = patch_embeds.flatten(2).transpose(1, 2)   # 固定分辨率路径
        return patch_embeds


# ═══════════════════════════ s02 新增:统一序列 ═══════════════════════════

# 数据管线里的哨兵值(veomni/data/constants.py)
IGNORE_INDEX = -100        # label 为 -100 的位置不参与 loss(PyTorch CE 的约定)
IMAGE_INPUT_INDEX = -200   # input_ids 里图像占位 token 的哨兵值


def merge_multimodal_embeddings(
    input_embeds: torch.Tensor,    # [B, L, D]  文本嵌入(图像位置目前是"假嵌入")
    image_embeds: torch.Tensor,    # [N_img_tokens, D] 或 [B, N, D]  s01 输出的视觉词
    image_mask: torch.Tensor,      # [B, L] bool  哪些位置是图像占位
) -> torch.Tensor:
    """把视觉词"填进"文本序列的图像占位符里。

    与官方 GenLIPModel.forward L1436-L1437 逐行对应:
        scatter_image_mask = image_mask.unsqueeze(-1).expand_as(input_embeds)
        input_embeds = input_embeds.masked_scatter(scatter_image_mask, image_embeds)

    masked_scatter 的语义:把 image_embeds 依次(row-major)填入 mask 为 True 的位置。
    因此:mask 中 True 的顺序 = patch 展平顺序(s01 实验 2),两边必须同序。
    """
    scatter_image_mask = image_mask.unsqueeze(-1).expand_as(input_embeds).to(input_embeds.device)
    return input_embeds.masked_scatter(scatter_image_mask, image_embeds)


def build_text_embeddings(config: GenLIPConfig):
    """文本侧的两件套(官方 GenLIPModel.__init__ L924-L931):

      embeddings : nn.Embedding(vocab_size, text_embed_dim)
      in_proj    : text_embed_dim != hidden_size 时用 Linear 抬升维度,否则 Identity

    l16 配置 text_embed_dim=1024 / hidden=1152 → in_proj 是 Linear;
    so16 配置两者都是 1152 → in_proj 是 Identity。
    """
    embeddings = nn.Embedding(config.vocab_size, config.text_embed_dim)
    if config.text_embed_dim != config.hidden_size:
        in_proj = nn.Linear(config.text_embed_dim, config.hidden_size)
    else:
        in_proj = nn.Identity()
    return embeddings, in_proj


# ═══════════════════════════════ 冒烟演示 ═══════════════════════════════

if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = tiny_config()
    vision = GenLIPVisionEmbeddings(cfg)
    embeddings, in_proj = build_text_embeddings(cfg)

    # 一条样本:16 个图像占位 + 5 个文本 token(数据管线视角,s09 会真正生成它)
    n_img = 16
    caption = torch.tensor([11, 7, 23, 5, 2])
    input_ids = torch.cat([torch.full((n_img,), IMAGE_INPUT_INDEX), caption]).unsqueeze(0)  # [1, 21]

    # 数据管线的关键两步(官方 train_genlip_stage1.py L265-L266):
    image_mask = input_ids == IMAGE_INPUT_INDEX      # 先记住图像在哪
    input_ids = input_ids.masked_fill(image_mask, 0)  # 再把 -200 替换成合法 id 0

    input_embeds = in_proj(embeddings(input_ids))                    # [1, 21, 64]
    image_embeds = vision(torch.randn(1, 3, 32, 32))                 # [1, 16, 64]
    merged = merge_multimodal_embeddings(input_embeds, image_embeds, image_mask)

    print(f"input_ids   : {tuple(input_ids.shape)}  前 4 个 = {input_ids[0, :4].tolist()} (占位已替换为 0)")
    print(f"image_mask  : {tuple(image_mask.shape)}  True 数 = {int(image_mask.sum())}")
    print(f"文本嵌入    : {tuple(input_embeds.shape)}")
    print(f"视觉词      : {tuple(image_embeds.shape)}")
    print(f"统一序列    : {tuple(merged.shape)}   ← 前 16 个位置已换成视觉词")
