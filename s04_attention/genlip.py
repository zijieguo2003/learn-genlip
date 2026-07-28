# learn-genlip · s04 —— 最小注意力:掩码真正生效的地方
#
# 对应官方源码:veomni/models/transformers/genlip/genlip_modeling.py
#   - GenLIPAttention (eager)  L447-L551(本章先不含 MRoPE / 门控 / FlexAttention)
#   - GenLIPSdpaAttention      L553-L636(debug 里与之对拍)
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
        vocab_size=151936,          # ── s02
        text_embed_dim=None,        # ── s02
        num_attention_heads=16,     # ── s04 新增
        attention_dropout=0.0,      # ── s04 新增
        **kwargs,
    ):
        self.num_channels = num_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.text_embed_dim = text_embed_dim if text_embed_dim is not None else hidden_size
        self.num_attention_heads = num_attention_heads
        self.attention_dropout = attention_dropout
        for k, v in kwargs.items():
            setattr(self, k, v)


def tiny_config(**overrides):
    defaults = dict(
        num_channels=3, patch_size=8, hidden_size=64, vocab_size=64,
        num_attention_heads=4,
    )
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


# ═══════════════════════════ s03:Prefix-LM 掩码 ═══════════════════════════

def _create_single_modality_attn_mask(mask: torch.Tensor) -> torch.Tensor:
    """段→pair→可见性矩阵。详见 s03。"""
    bs, seq_len = mask.shape
    device = mask.device

    is_modality = mask.int()
    prepended_input = torch.cat(
        (torch.zeros(bs, 1, device=device, dtype=is_modality.dtype), is_modality), dim=-1
    )
    diffs = torch.diff(prepended_input, dim=-1)

    segment_starts = (diffs != 0).int()
    segment_ids = torch.cumsum(segment_starts, dim=-1)
    pair_ids = (segment_ids + 1) // 2

    same_pair_mask = pair_ids.unsqueeze(2) == pair_ids.unsqueeze(1)
    hybrid_mask = same_pair_mask & mask.unsqueeze(1)

    q_is_text = (~mask).unsqueeze(2)
    k_is_text = (~mask).unsqueeze(1)
    causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)).unsqueeze(0)
    hybrid_mask = hybrid_mask | (same_pair_mask & q_is_text & k_is_text & causal_mask)

    last_token_pair_ids = pair_ids[:, -1].unsqueeze(1)
    is_in_last_pair = pair_ids == last_token_pair_ids
    hybrid_mask[:, -1, :] = hybrid_mask[:, -1, :] | is_in_last_pair
    return hybrid_mask


def get_hybrid_attn_mask(image_mask=None, video_mask=None):
    """图像/视频可见性矩阵取并集,纯文本返回 None。详见 s03。"""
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
    """[L, L] 可见性矩阵 → 字符网格。详见 s03。"""
    L = mask_2d.shape[0]
    if labels is None:
        labels = [f"{i:>2}" for i in range(L)]
    head = "      " + " ".join(f"{s:>2}" for s in labels)
    rows = [head]
    for q in range(L):
        cells = " ".join(" ■" if mask_2d[q, k] else " ·" for k in range(L))
        rows.append(f"{labels[q]:>4} | {cells}")
    return "\n".join(rows)


# ═══════════════════════════ s04 新增:最小注意力 ═══════════════════════════

class GenLIPAttention(nn.Module):
    """多头注意力(eager 实现),本章先不含 MRoPE(s05)与门控(s06)。

    与官方 GenLIPAttention 的差异(除去暂缓的两个机制):
      官方 eager 分支把 bool 掩码直接 `attn_weights + attention_mask`——bool 被隐式
      转成 0/1,可见位置 +1、不可见位置 +0,掩码形同虚设(debug 实验 5 演示后果)。
      官方全部 yaml 都写 attn_implementation: sdpa,eager 分支实际只服务
      cu_seqlens 路径(自己构造加性掩码,是对的)。教学版把 bool → -inf 的转换补上,
      让 eager 在两种喂法下都正确,并在 debug 里与官方 SDPA 语义对拍。
    """

    def __init__(self, config: GenLIPConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.scale = self.head_dim ** -0.5
        self.dropout = config.attention_dropout

        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,          # [bs, L, D]
        cu_seqlens: torch.Tensor = None,      # 纯视觉打包路径:样本累积长度,如 [0, 16, 32]
        attention_mask: torch.Tensor = None,  # [bs, L, L] bool(s03 的混合掩码)或加性 float
    ):
        bs, seq_length, embed_dim = hidden_states.shape

        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # [bs, L, D] -> [bs, n_heads, L, head_dim]
        q = q.view(bs, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bs, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bs, seq_length, self.num_heads, self.head_dim).transpose(1, 2)

        # 掩码三态:None+cu_seqlens → 块对角;bool → 转加性;float → 直接用
        if attention_mask is None:
            attention_mask = torch.full(
                [1, seq_length, seq_length], torch.finfo(q.dtype).min, device=q.device, dtype=q.dtype
            )
            if cu_seqlens is not None:   # 每个样本内部全可见(纯视觉编码器路径,s10)
                for i in range(1, len(cu_seqlens)):
                    attention_mask[..., cu_seqlens[i - 1]: cu_seqlens[i], cu_seqlens[i - 1]: cu_seqlens[i]] = 0
            else:                        # 没有任何约束信息:退化为全可见
                attention_mask.zero_()
        elif attention_mask.dtype == torch.bool:
            attention_mask = torch.zeros_like(attention_mask, dtype=q.dtype).masked_fill(
                ~attention_mask, torch.finfo(q.dtype).min
            )

        # [bs, L, L] → [bs, 1, L, L],显式在 head 维广播(官方靠隐式广播,仅 bs=1 正确)
        if attention_mask.dim() == 3:
            attention_mask = attention_mask.unsqueeze(1)

        attn_weights = torch.matmul(q, k.transpose(-1, -2)) * self.scale   # [bs, n_head, L, L]
        attn_weights = attn_weights + attention_mask
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, v)                        # [bs, n_head, L, head_dim]

        attn_output = attn_output.transpose(1, 2).contiguous()             # [bs, L, n_head, head_dim]
        attn_output = attn_output.reshape(bs, seq_length, embed_dim).contiguous()
        attn_output = self.out_proj(attn_output)
        return attn_output, attn_weights


# ═══════════════════════════════ 冒烟演示 ═══════════════════════════════

if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = tiny_config()
    attn = GenLIPAttention(cfg)

    # 3 视觉 + 3 文本的统一序列,套上 s03 的混合掩码
    image_mask = torch.tensor([[1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    hybrid = get_hybrid_attn_mask(image_mask)
    x = torch.randn(1, 6, cfg.hidden_size)

    out, w = attn(x, attention_mask=hybrid)
    print(f"输入        : {tuple(x.shape)}")
    print(f"注意力输出  : {tuple(out.shape)}")
    print(f"注意力权重  : {tuple(w.shape)}  (bs, n_heads, L, L)")
    print(f"T0(第3行) 对 T2(第5列) 的注意力概率 = {w[0, :, 3, 5].max().item():.6f}  (被掩码 → 0)")
    print(f"每行概率和(应全为 1): {w[0, 0].sum(-1).tolist()}")
