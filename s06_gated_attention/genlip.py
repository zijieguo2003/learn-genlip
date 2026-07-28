# learn-genlip · s06 —— 门控注意力:给注意力装一个阀门
#
# 对应官方源码:veomni/models/transformers/genlip/genlip_modeling.py
#   - GenLIPConfig.gated_attention          (L94,官方三个尺寸的 json 全部 true)
#   - q_proj 翻倍与 chunk                    (L466-L470, L497-L500)
#   - 注意力输出乘 sigmoid 门                (L546-L547)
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
        vocab_size=151936,            # ── s02
        text_embed_dim=None,          # ── s02
        num_attention_heads=16,       # ── s04
        attention_dropout=0.0,        # ── s04
        rope_theta=10000.0,           # ── s05
        mrope_interleaved=True,       # ── s05
        rope_scaling=None,            # ── s05
        max_position_embeddings=16384,  # ── s05
        gated_attention=False,        # ── s06 新增:官方 Config 默认 False,模型 json 全部 true
        **kwargs,
    ):
        self.num_channels = num_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.text_embed_dim = text_embed_dim if text_embed_dim is not None else hidden_size
        self.num_attention_heads = num_attention_heads
        self.attention_dropout = attention_dropout
        self.rope_theta = rope_theta
        self.mrope_interleaved = mrope_interleaved
        if rope_scaling is None:
            rope_scaling = {"type": "mrope", "mrope_section": [12, 12, 12]}
        self.rope_scaling = rope_scaling
        self.max_position_embeddings = max_position_embeddings
        self.gated_attention = gated_attention
        for k, v in kwargs.items():
            setattr(self, k, v)


def tiny_config(**overrides):
    defaults = dict(
        num_channels=3, patch_size=8, hidden_size=64, vocab_size=64,
        num_attention_heads=4,
        rope_scaling={"type": "mrope", "mrope_section": [3, 3, 2]},
        gated_attention=True,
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

    segment_ids = torch.cumsum((diffs != 0).int(), dim=-1)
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


# ═══════════════════════════ s05:MRoPE ═══════════════════════════

def get_position_ids(image_mask: torch.Tensor, image_grid_thw) -> torch.Tensor:
    """[图][文] 单样本的三轴位置 id。详见 s05。"""
    grid_t, grid_h, grid_w = (
        image_grid_thw[0][0],
        image_grid_thw[0][1],
        image_grid_thw[0][2],
    )
    range_tensor = torch.arange(grid_t).view(-1, 1)
    expanded_range = range_tensor.expand(-1, grid_h * grid_w)
    t_index = expanded_range.long().flatten()
    h_index = torch.arange(grid_h).view(1, -1, 1).expand(grid_t, -1, grid_w).flatten()
    w_index = torch.arange(grid_w).view(1, 1, -1).expand(grid_t, grid_h, -1).flatten()
    vis_pos_ids = torch.stack([t_index, h_index, w_index])

    text_start_id = vis_pos_ids.max() + 1
    text_len = image_mask.shape[-1] - grid_t * grid_h * grid_w
    txt_pos_ids = torch.arange(text_len).view(1, -1).expand(3, -1) + text_start_id
    return torch.cat([vis_pos_ids, txt_pos_ids], dim=-1)


class GenLIPRotaryEmbeddings(nn.Module):
    """三维旋转位置编码的 cos/sin 生成器。详见 s05。"""

    def __init__(self, config: GenLIPConfig, device=None):
        super().__init__()
        self.config = config
        base = config.rope_theta
        dim = config.hidden_size // config.num_attention_heads
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.mrope_interleaved = config.mrope_interleaved
        self.mrope_section = config.rope_scaling.get("mrope_section", [12, 12, 12])

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        position_ids_expanded = position_ids[:, :, None, :].float()
        with torch.autocast(device_type="cpu", enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
            if self.mrope_interleaved:
                freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    def apply_interleaved_mrope(self, freqs, mrope_section):
        freqs_t = freqs[0]
        for dim, offset in enumerate((1, 2), start=1):
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_mrope_interleaved_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    mrope_section = mrope_section * 2
    cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        unsqueeze_dim
    )
    sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        unsqueeze_dim
    )
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# ═══════════════ s04(s05/s06 修改):注意力,接入门控 ═══════════════

class GenLIPAttention(nn.Module):
    """多头注意力(eager)。s06 变化:
      - gated_attention=True 时 q_proj 输出翻倍为 2D,一半做 q,一半做 gate_score;
      - 注意力输出(重排为 [bs, L, nh, hd] 后)逐元素乘 sigmoid(gate_score),再进 out_proj。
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
        self.gated_attention = config.gated_attention          # ── s06 新增

        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        if config.gated_attention:                             # ── s06 新增(官方 L466-L470)
            # 同一次矩阵乘同时产出 q 和 gate:比单独加一个 gate_proj 少一次 kernel 调用
            self.q_proj = nn.Linear(self.embed_dim, self.embed_dim * 2)
        else:
            self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

        self.rope_scaling = config.rope_scaling
        self.rotary_func = (
            apply_mrope_interleaved_rotary_pos_emb if config.mrope_interleaved
            else apply_multimodal_rotary_pos_emb
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        position_embeddings=None,
    ):
        bs, seq_length, embed_dim = hidden_states.shape

        if self.gated_attention:                               # ── s06 新增(官方 L497-L500)
            # [bs, L, 2D] --chunk--> q [bs, L, D], gate_score [bs, L, D]
            q, gate_score = self.q_proj(hidden_states).chunk(2, dim=-1)
            gate_score = gate_score.reshape(bs, seq_length, self.num_heads, self.head_dim)
        else:
            q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        q = q.view(bs, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bs, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bs, seq_length, self.num_heads, self.head_dim).transpose(1, 2)

        if position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = self.rotary_func(q, k, cos, sin, self.rope_scaling["mrope_section"])

        if attention_mask is None:
            attention_mask = torch.full(
                [1, seq_length, seq_length], torch.finfo(q.dtype).min, device=q.device, dtype=q.dtype
            )
            if cu_seqlens is not None:
                for i in range(1, len(cu_seqlens)):
                    attention_mask[..., cu_seqlens[i - 1]: cu_seqlens[i], cu_seqlens[i - 1]: cu_seqlens[i]] = 0
            else:
                attention_mask.zero_()
        elif attention_mask.dtype == torch.bool:
            attention_mask = torch.zeros_like(attention_mask, dtype=q.dtype).masked_fill(
                ~attention_mask, torch.finfo(q.dtype).min
            )
        if attention_mask.dim() == 3:
            attention_mask = attention_mask.unsqueeze(1)

        attn_weights = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn_weights = attn_weights + attention_mask
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, v)

        attn_output = attn_output.transpose(1, 2).contiguous()   # [bs, L, nh, hd]

        if self.gated_attention:                               # ── s06 新增(官方 L546-L547)
            attn_output = attn_output * torch.sigmoid(gate_score)

        attn_output = attn_output.reshape(bs, seq_length, embed_dim).contiguous()
        attn_output = self.out_proj(attn_output)
        return attn_output, attn_weights


# ═══════════════════════════════ 冒烟演示 ═══════════════════════════════

if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = tiny_config()                       # gated_attention=True
    attn = GenLIPAttention(cfg)

    image_mask = torch.tensor([[1] * 6 + [0] * 4], dtype=torch.bool)
    pos = get_position_ids(image_mask, [[1, 2, 3]])
    rotary = GenLIPRotaryEmbeddings(cfg)
    x = torch.randn(1, 10, cfg.hidden_size)
    cos, sin = rotary(x, pos.unsqueeze(1))

    out, _ = attn(x, attention_mask=get_hybrid_attn_mask(image_mask), position_embeddings=(cos, sin))
    print(f"q_proj 权重形状: {tuple(attn.q_proj.weight.shape)}  ← 2D×D,上半是 q,下半是 gate")
    print(f"门控注意力输出 : {tuple(out.shape)}")

    with torch.no_grad():
        _, gate_score = attn.q_proj(x).chunk(2, dim=-1)
        g = torch.sigmoid(gate_score)
    print(f"初始 gate 统计 : mean={g.mean():.3f}, std={g.std():.3f}  (随机初始化 → 一半开度)")
