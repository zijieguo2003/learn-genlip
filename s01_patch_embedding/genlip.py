# learn-genlip · s01 —— Patch Embedding:一张图,变成一串"视觉词"
#
# 对应官方源码:veomni/models/transformers/genlip/genlip_modeling.py
#   - GenLIPConfig            (L75-L174,本章只保留视觉分词所需字段)
#   - GenLIPVisionEmbeddings  (L178-L214,完整镜像)
#
# 运行:python genlip.py
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")   # Windows GBK 控制台兼容

import torch
import torch.nn as nn


# ═══════════════════════════════ s01 新增 ═══════════════════════════════

class GenLIPConfig:
    """GenLIP 配置(教学版,字段随章节增长,命名与官方 GenLIPConfig 一致)。

    官方满血配置(so16):hidden_size=1152, patch_size=16, 27 层。
    教学 tiny 配置:hidden_size=64, patch_size=8,用 32×32 小图演示。
    """

    def __init__(
        self,
        num_channels=3,
        patch_size=16,
        hidden_size=1152,
        **kwargs,
    ):
        self.num_channels = num_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        for k, v in kwargs.items():          # 向后兼容:后续章节的字段先透传
            setattr(self, k, v)


def tiny_config(**overrides):
    """全教程通用的 tiny 配置:32×32 图 / patch 8 → 4×4=16 个视觉 token。"""
    defaults = dict(num_channels=3, patch_size=8, hidden_size=64)
    defaults.update(overrides)
    return GenLIPConfig(**defaults)


class GenLIPVisionEmbeddings(nn.Module):
    """图像分词器:一个 Conv2d(kernel=stride=patch_size),没有 CLS token,没有位置编码。

    位置信息在 GenLIP 中完全由 MRoPE 提供(s05),所以这里只做"切块 + 线性投影"。

    支持两种输入(与官方 forward 的两个分支一一对应):
      Stage 1 固定分辨率:pixel_values [B, 3, H, W]      → [B, (H/p)*(W/p), D]
      Stage 2 NaViT     :pixel_values [N, 3, p, p]      → [N, D]
                          (N 个已展平的 patch,每个 patch 单独过卷积,输出 1×1)
    """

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
            # NaViT 路径:输入是 [N, 3, p, p],卷积输出 [N, D, 1, 1] → [N, D]
            # (官方用 .squeeze();当 N=1 时会把 batch 维也挤掉,s10 会回到这个坑)
            patch_embeds = patch_embeds.squeeze()
        else:
            # 固定分辨率路径:[B, D, H/p, W/p] → [B, D, N] → [B, N, D]
            patch_embeds = patch_embeds.flatten(2).transpose(1, 2)

        return patch_embeds


# ═══════════════════════════════ 冒烟演示 ═══════════════════════════════

if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = tiny_config()
    embed = GenLIPVisionEmbeddings(cfg)

    # Stage 1 路径:2 张 32×32 图 → 每张 16 个视觉 token
    images = torch.randn(2, 3, 32, 32)
    tokens = embed(images)
    print(f"[stage1] {tuple(images.shape)} -> {tuple(tokens.shape)}")

    # Stage 2 路径:16 个展平 patch → 16 个视觉 token
    flat_patches = torch.randn(16, 3, 8, 8)
    tokens_navit = embed(flat_patches)
    print(f"[navit ] {tuple(flat_patches.shape)} -> {tuple(tokens_navit.shape)}")

    # 满血 so16 的几何:224×224 / patch16 → 14×14 = 196 token
    so16 = GenLIPConfig(patch_size=16, hidden_size=1152)
    n = (224 // so16.patch_size) ** 2
    print(f"[so16  ] 224x224 / patch16 -> {n} tokens, dim {so16.hidden_size}")
