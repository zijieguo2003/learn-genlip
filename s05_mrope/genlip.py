# learn-genlip · s05 —— MRoPE:每个 token 一个 (t, h, w) 地址
#
# 对应官方源码:veomni/models/transformers/genlip/genlip_modeling.py
#   - GenLIPRotaryEmbeddings                (L216-L330)
#   - rotate_half / apply_*_rotary_pos_emb  (L370-L434)
#   - GenLIPAttention 中的 rope 接线         (L473-L515)
#   - 位置 id 生成(简化版,Stage 1 实际使用) tasks/train_genlip_stage1.py L153-L182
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
        rope_theta=10000.0,           # ── s05 新增:MRoPE 基频(官方注释:mrope 用 1e4)
        mrope_interleaved=True,       # ── s05 新增:交错频率布局(官方配置全部开启)
        rope_scaling=None,            # ── s05 新增:{"type": "mrope", "mrope_section": [t,h,w]}
        max_position_embeddings=16384,  # ── s05 新增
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
            rope_scaling = {"type": "mrope", "mrope_section": [12, 12, 12]}   # so16 默认
        self.rope_scaling = rope_scaling
        self.max_position_embeddings = max_position_embeddings
        for k, v in kwargs.items():
            setattr(self, k, v)


def tiny_config(**overrides):
    defaults = dict(
        num_channels=3, patch_size=8, hidden_size=64, vocab_size=64,
        num_attention_heads=4,                       # head_dim = 16,half = 8
        rope_scaling={"type": "mrope", "mrope_section": [3, 3, 2]},   # 3+3+2 = 8 = half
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


# ═══════════════════════════ s05 新增:MRoPE ═══════════════════════════

def get_position_ids(image_mask: torch.Tensor, image_grid_thw) -> torch.Tensor:
    """为 [图][文] 结构的单样本生成三轴位置 id(官方 Stage 1 简化版,逐行对应
    train_genlip_stage1.py L153-L182;完整版 get_rope_index 见 L1018-L1176)。

    输入  image_mask     : [1, L] bool
          image_grid_thw : [[t, h, w]]  该图的网格(Stage 1 为 [[1, H/p, W/p]])
    输出  position_ids   : [3, L]  三行分别是 t / h / w 轴

    视觉部分:t 全 0(单帧),h 按行展开,w 按列展开 —— 与 s01 的 patch 展平同序;
    文本部分:三轴同步递增,起点 = 视觉最大位置 + 1。
    """
    grid_t, grid_h, grid_w = (
        image_grid_thw[0][0],
        image_grid_thw[0][1],
        image_grid_thw[0][2],
    )
    range_tensor = torch.arange(grid_t).view(-1, 1)
    expanded_range = range_tensor.expand(-1, grid_h * grid_w)
    time_tensor_long = expanded_range.long()

    t_index = time_tensor_long.flatten()
    h_index = torch.arange(grid_h).view(1, -1, 1).expand(grid_t, -1, grid_w).flatten()
    w_index = torch.arange(grid_w).view(1, 1, -1).expand(grid_t, grid_h, -1).flatten()

    vis_pos_ids = torch.stack([t_index, h_index, w_index])

    text_start_id = vis_pos_ids.max() + 1
    text_len = image_mask.shape[-1] - grid_t * grid_h * grid_w
    txt_pos_ids = torch.arange(text_len).view(1, -1).expand(3, -1) + text_start_id

    return torch.cat([vis_pos_ids, txt_pos_ids], dim=-1)


class GenLIPRotaryEmbeddings(nn.Module):
    """三维旋转位置编码的 cos/sin 生成器(与官方 L216-L330 对应)。

    每个头维通道 i 有一个频率 inv_freq[i] = theta^(-2i/d);
    位置 p 在该通道的角度 = p * inv_freq[i]。
    MRoPE 的不同之处:位置 p 不是一个数,而是 (t, h, w) 三个数 ——
    先分别算三份角度表 [3, bs, L, d/2],再按通道"分赃"给三个轴。
    """

    def __init__(self, config: GenLIPConfig, device=None):
        super().__init__()
        self.config = config
        base = config.rope_theta
        dim = config.hidden_size // config.num_attention_heads   # head_dim
        # inv_freq[i] = 1 / base^(2i/d),i = 0, 1, ..., d/2-1(官方 L257-L267)
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.mrope_interleaved = config.mrope_interleaved
        self.mrope_section = config.rope_scaling.get("mrope_section", [12, 12, 12])

    @torch.no_grad()
    def forward(self, x, position_ids):   # position_ids: [3, bs, L]
        # [d/2] -> [3, bs, d/2, 1];[3, bs, L] -> [3, bs, 1, L]
        inv_freq_expanded = self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        position_ids_expanded = position_ids[:, :, None, :].float()
        with torch.autocast(device_type="cpu", enabled=False):    # 官方强制 fp32(L299)
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
            # freqs: [3, bs, L, d/2] —— 三轴各自的完整角度表
            if self.mrope_interleaved:
                freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)   # [bs, L, d/2]
            emb = torch.cat((freqs, freqs), dim=-1)               # [.., L, d](前后两半同角度)
            cos = emb.cos()
            sin = emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    def apply_interleaved_mrope(self, freqs, mrope_section):
        """把三份角度表交错进一份:通道布局 [T H W T H W ... ](官方 L315-L330)。

        以 T 表为底,H 表覆写通道 1,4,7,...(共 section[1] 个),
        W 表覆写通道 2,5,8,...(共 section[2] 个)。
        注意:section[0](T 的名额)在这里根本没被读过 —— 它就是"剩下的通道"。
        """
        freqs_t = freqs[0]
        for dim, offset in enumerate((1, 2), start=1):    # dim=1: H, dim=2: W
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t


def rotate_half(x):
    """把向量后一半取负移到前面:(x1, x2) -> (-x2, x1)。旋转公式的搭档(官方 L370-L374)。"""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_mrope_interleaved_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    """交错版:cos/sin 已是 [bs, L, d],直接旋转(官方 L420-L434)。
    q_rot = q * cos + rotate_half(q) * sin —— 每对通道 (i, i+d/2) 做一次二维旋转。"""
    cos = cos.unsqueeze(unsqueeze_dim)     # [bs, 1, L, d] 广播到所有头
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    """分块版(Qwen2-VL 原版):cos/sin 是 [3, bs, L, d],按 section 切段拼接,
    通道布局 [T...T H...H W...W](官方 L376-L418)。要求 sum(section)*2 == head_dim,
    否则 split 直接报错 —— l16 配置 [8,12,12](和为 32≠36)就过不了这关,
    只能靠 mrope_interleaved=True 活着。debug 实验 6 演示这一幕。"""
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


# ═══════════════════ s04(s05 修改):注意力,接入 MRoPE ═══════════════════

class GenLIPAttention(nn.Module):
    """多头注意力(eager)。s05 变化:__init__ 记录 rope 配置并选择旋转函数,
    forward 新增 position_embeddings=(cos, sin),在 QK 上先旋转再点积。"""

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

        # ── s05 新增:rope 接线(官方 L473-L475)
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
        position_embeddings=None,             # ── s05 新增:(cos, sin)
    ):
        bs, seq_length, embed_dim = hidden_states.shape

        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        q = q.view(bs, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bs, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bs, seq_length, self.num_heads, self.head_dim).transpose(1, 2)

        # ── s05 新增:点积之前,把位置"旋"进 q 和 k(v 不动!)(官方 L511-L515)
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

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bs, seq_length, embed_dim).contiguous()
        attn_output = self.out_proj(attn_output)
        return attn_output, attn_weights


# ═══════════════════════════════ 冒烟演示 ═══════════════════════════════

if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = tiny_config()

    # 一张 2×3 网格的图 + 4 个文本 token
    image_mask = torch.tensor([[1] * 6 + [0] * 4], dtype=torch.bool)
    pos = get_position_ids(image_mask, [[1, 2, 3]])
    print("序列 = [6 个视觉 token(2×3 网格)] + [4 个文本 token]")
    print(f"t 轴: {pos[0].tolist()}")
    print(f"h 轴: {pos[1].tolist()}")
    print(f"w 轴: {pos[2].tolist()}")

    rotary = GenLIPRotaryEmbeddings(cfg)
    x = torch.randn(1, 10, cfg.hidden_size)
    cos, sin = rotary(x, pos.unsqueeze(1))          # [3, 1, 10] -> cos/sin [1, 10, 16]
    print(f"\ncos/sin 形状: {tuple(cos.shape)}  (bs, L, head_dim)")

    attn = GenLIPAttention(cfg)
    out, w = attn(x, attention_mask=get_hybrid_attn_mask(image_mask), position_embeddings=(cos, sin))
    print(f"带 MRoPE 的注意力输出: {tuple(out.shape)}")
