# learn-genlip · s03 —— Prefix-LM 掩码:视觉双向,文本因果
#
# 对应官方源码:veomni/models/transformers/genlip/genlip_modeling.py
#   - _create_single_modality_attn_mask (L1344-L1380)
#   - get_hybrid_attn_mask              (L1382-L1405)
#   (train_genlip_stage1.py L62-L124 有一份逐行相同的拷贝——官方在模型侧和数据侧各留了一份)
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
        vocab_size=151936,        # ── s02
        text_embed_dim=None,      # ── s02
        **kwargs,
    ):
        self.num_channels = num_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.text_embed_dim = text_embed_dim if text_embed_dim is not None else hidden_size
        for k, v in kwargs.items():
            setattr(self, k, v)


def tiny_config(**overrides):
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
            patch_embeds = patch_embeds.squeeze()
        else:
            patch_embeds = patch_embeds.flatten(2).transpose(1, 2)
        return patch_embeds


# ═══════════════════════════ s02:统一序列 ═══════════════════════════

IGNORE_INDEX = -100
IMAGE_INPUT_INDEX = -200


def merge_multimodal_embeddings(input_embeds, image_embeds, image_mask):
    """把视觉词填进文本序列的图像占位符。详见 s02。"""
    scatter_image_mask = image_mask.unsqueeze(-1).expand_as(input_embeds).to(input_embeds.device)
    return input_embeds.masked_scatter(scatter_image_mask, image_embeds)


def build_text_embeddings(config: GenLIPConfig):
    """文本嵌入 + 进入主干的投影。详见 s02。"""
    embeddings = nn.Embedding(config.vocab_size, config.text_embed_dim)
    if config.text_embed_dim != config.hidden_size:
        in_proj = nn.Linear(config.text_embed_dim, config.hidden_size)
    else:
        in_proj = nn.Identity()
    return embeddings, in_proj


# ═══════════════════════════ s03 新增:Prefix-LM 掩码 ═══════════════════════════

def _create_single_modality_attn_mask(mask: torch.Tensor) -> torch.Tensor:
    """由模态掩码生成混合注意力可见性矩阵(与官方 L1344-L1380 逐行对应)。

    输入  mask         : [B, L] bool,True = 该位置是本模态(如图像)token
    输出  hybrid_mask  : [B, L, L] bool,hybrid_mask[b, q, k] = True 表示 q 能看 k

    规则(核心中的核心):
      1. 序列被切成 [模态段][文本段][模态段][文本段]... 的交替段;
      2. 一个模态段与它后面紧跟的文本段捆成一个 pair(配对);
      3. 任何 query 只能看【自己 pair 里】的模态 token       → 视觉段内部天然双向;
      4. 文本 query 还能看【自己 pair 里、自己之前】的文本    → 文本因果;
      5. 跨 pair 一律不可见                                   → packing 时样本天然隔离。
    """
    bs, seq_len = mask.shape
    device = mask.device

    is_modality = mask.int()
    # 前面补一个 0 再做差分:值发生跳变(0→1 或 1→0)的地方就是段边界
    prepended_input = torch.cat(
        (torch.zeros(bs, 1, device=device, dtype=is_modality.dtype), is_modality), dim=-1
    )
    diffs = torch.diff(prepended_input, dim=-1)

    segment_starts = (diffs != 0).int()
    segment_ids = torch.cumsum(segment_starts, dim=-1)   # 第几段(开头若是文本则为第 0 段)
    pair_ids = (segment_ids + 1) // 2                    # 段 (1,2)→pair1, (3,4)→pair2, ...

    q_pair_ids = pair_ids.unsqueeze(2)   # (bs, L, 1)
    k_pair_ids = pair_ids.unsqueeze(1)   # (bs, 1, L)

    same_pair_mask = q_pair_ids == k_pair_ids

    k_is_modality = mask.unsqueeze(1)

    # 规则 3:同 pair 的模态 token 对所有 query 可见(模态段内部 = 双向)
    hybrid_mask = same_pair_mask & k_is_modality

    q_is_text = (~mask).unsqueeze(2)
    k_is_text = (~mask).unsqueeze(1)

    causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)).unsqueeze(0)

    # 规则 4:同 pair 的文本之间保持因果
    text_to_text_mask = same_pair_mask & q_is_text & k_is_text & causal_mask

    hybrid_mask = hybrid_mask | text_to_text_mask

    # 官方的"最后一行修补":让最后一个 query 看到整个最后一个 pair。
    # debug.py 实验 6 会用穷举证明:对任何输入它都不改变结果(防御性死代码)。
    last_token_pair_ids = pair_ids[:, -1].unsqueeze(1)
    is_in_last_pair = pair_ids == last_token_pair_ids
    hybrid_mask[:, -1, :] = hybrid_mask[:, -1, :] | is_in_last_pair

    return hybrid_mask


def get_hybrid_attn_mask(image_mask=None, video_mask=None):
    """图像/视频两种模态的可见性矩阵取并集(与官方 L1382-L1405 一致)。

    GenLIP 目前只用图像,视频分支是预留;两者都为 None(纯文本)时返回 None,
    此时注意力层退化为普通 causal LM(s04 处理这个分支)。
    """
    if image_mask is None and video_mask is None:
        return None

    if image_mask is not None:
        bs, seq_len = image_mask.shape
        device = image_mask.device
    else:
        bs, seq_len = video_mask.shape
        device = video_mask.device

    final_mask = torch.zeros(bs, seq_len, seq_len, dtype=torch.bool, device=device)

    if image_mask is not None:
        final_mask = final_mask | _create_single_modality_attn_mask(image_mask)

    if video_mask is not None:
        final_mask = final_mask | _create_single_modality_attn_mask(video_mask)

    return final_mask


def render_mask(mask_2d: torch.Tensor, labels=None) -> str:
    """把 [L, L] 的可见性矩阵画成字符网格(调试专用,■=可见 ·=不可见)。"""
    L = mask_2d.shape[0]
    if labels is None:
        labels = [f"{i:>2}" for i in range(L)]
    head = "      " + " ".join(f"{s:>2}" for s in labels)
    rows = [head]
    for q in range(L):
        cells = " ".join(" ■" if mask_2d[q, k] else " ·" for k in range(L))
        rows.append(f"{labels[q]:>4} | {cells}")
    return "\n".join(rows)


# ═══════════════════════════════ 冒烟演示 ═══════════════════════════════

if __name__ == "__main__":
    # 经典 6×6:三个视觉 token + 三个文本 token
    image_mask = torch.tensor([[1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    hybrid = get_hybrid_attn_mask(image_mask)
    labels = ["V0", "V1", "V2", "T0", "T1", "T2"]
    print("序列 [V0 V1 V2 T0 T1 T2] 的可见性(行=query,列=key):\n")
    print(render_mask(hybrid[0], labels))
    print("\n视觉块 3×3 全亮(双向);文本看全部视觉;文本之间下三角(因果)。")
