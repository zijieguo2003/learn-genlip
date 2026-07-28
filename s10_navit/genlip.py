# learn-genlip · s10 —— NaViT 与视觉塔:原生宽高比进场
#
# 本章对应的官方源码(在 s09 全量代码之上新增):
#   - smart_resize                 veomni/models/transformers/genlip/image_processor.py L83-L109
#   - patch 展平(九维 reshape)     image_processor.py L294-L321
#   - GenLIPVisionTransformer      genlip_modeling.py L795-L850(纯视觉前向,注意:没接 MRoPE!)
#   - Stage 2 配置                 configs/pretrain/genlip/stage2/*.yaml(min 16 / max 1024 token,lr 1e-4)
#   - 视觉塔用法                    repro/(冻结 GenLIP-So/16 last-LN + LLaVA-NeXT)
#
# 运行:python genlip.py
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")   # Windows GBK 控制台兼容

from dataclasses import dataclass
from typing import Optional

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
        vocab_size=151936,             # ── s02
        text_embed_dim=None,           # ── s02
        num_attention_heads=16,        # ── s04
        attention_dropout=0.0,         # ── s04
        rope_theta=10000.0,            # ── s05
        mrope_interleaved=True,        # ── s05
        rope_scaling=None,             # ── s05
        max_position_embeddings=16384,  # ── s05
        gated_attention=False,         # ── s06
        intermediate_size=3072,        # ── s07
        hidden_act="silu",             # ── s07
        use_swiglu_ffn=False,          # ── s07
        ls_init_value=0.0,             # ── s07
        drop_path_rate=0.0,            # ── s07
        layer_norm_eps=1e-6,           # ── s07
        num_hidden_layers=27,          # ── s07
        initializer_range=0.02,        # ── s08 新增:官方 _init_weights 的 std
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
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.use_swiglu_ffn = use_swiglu_ffn
        self.ls_init_value = ls_init_value
        self.drop_path_rate = drop_path_rate
        self.layer_norm_eps = layer_norm_eps
        self.num_hidden_layers = num_hidden_layers
        self.initializer_range = initializer_range
        for k, v in kwargs.items():
            setattr(self, k, v)


def tiny_config(**overrides):
    defaults = dict(
        num_channels=3, patch_size=8, hidden_size=64, vocab_size=16,
        num_attention_heads=4,
        rope_scaling={"type": "mrope", "mrope_section": [3, 3, 2]},
        gated_attention=True,
        intermediate_size=128, use_swiglu_ffn=True, hidden_act="silu",
        ls_init_value=0.1, drop_path_rate=0.1, num_hidden_layers=2,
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


# ═══════════════════════ s04/s05/s06:注意力 ═══════════════════════

class GenLIPAttention(nn.Module):
    """多头注意力(eager,含 MRoPE 与门控)。详见 s04-s06。"""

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
        self.gated_attention = config.gated_attention

        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        if config.gated_attention:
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

        if self.gated_attention:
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

        attn_output = attn_output.transpose(1, 2).contiguous()
        if self.gated_attention:
            attn_output = attn_output * torch.sigmoid(gate_score)
        attn_output = attn_output.reshape(bs, seq_length, embed_dim).contiguous()
        attn_output = self.out_proj(attn_output)
        return attn_output, attn_weights


# ═══════════════════════ s07:Block 与 Encoder ═══════════════════════

ACT2FN = {
    "silu": nn.functional.silu,
    "gelu_pytorch_tanh": lambda x: nn.functional.gelu(x, approximate="tanh"),
}


class GenLIPMLP(nn.Module):
    """普通两层 FFN。详见 s07。"""

    def __init__(self, config):
        super().__init__()
        self.activation_fn = ACT2FN[config.hidden_act]
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states):
        return self.fc2(self.activation_fn(self.fc1(hidden_states)))


class GenLIPSwiGLUFFN(nn.Module):
    """SwiGLU FFN:fc2( silu(gate_fc(x)) * fc1(x) )。详见 s07。"""

    def __init__(self, config):
        super().__init__()
        self.activation_fn = ACT2FN[config.hidden_act]
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.gate_fc = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states):
        gated_hs = self.activation_fn(self.gate_fc(hidden_states))
        return self.fc2(gated_hs * self.fc1(hidden_states))


class GenLIPLayerScale(nn.Module):
    """残差分支逐通道缩放。详见 s07。"""

    def __init__(self, config, inplace=False):
        super().__init__()
        self.lambda1 = nn.Parameter(config.ls_init_value * torch.ones(config.hidden_size))
        self.inplace = inplace

    def forward(self, hidden_states):
        return hidden_states.mul_(self.lambda1) if self.inplace else hidden_states * self.lambda1


class DropPath(nn.Module):
    """随机深度。详见 s07。"""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x * random_tensor / keep_prob


class GenLIPEncoderLayer(nn.Module):
    """Pre-LN 双残差 Block。详见 s07。"""

    def __init__(self, config):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.layer_norm1 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        self.self_attn = GenLIPAttention(config)
        self.layer_norm2 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        self.mlp = GenLIPMLP(config) if not config.use_swiglu_ffn else GenLIPSwiGLUFFN(config)

        self.layer_scale1 = GenLIPLayerScale(config, inplace=True) if config.ls_init_value > 1e-6 else nn.Identity()
        self.layer_scale2 = GenLIPLayerScale(config, inplace=True) if config.ls_init_value > 1e-6 else nn.Identity()
        self.drop_path = DropPath(config.drop_path_rate) if config.drop_path_rate > 1e-6 else nn.Identity()

    def forward(self, hidden_states, cu_seqlens=None, attention_mask=None, position_embeddings=None):
        residual = hidden_states
        hidden_states = self.layer_norm1(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            cu_seqlens=cu_seqlens,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
        )
        hidden_states = self.drop_path(self.layer_scale1(hidden_states))
        hidden_states = hidden_states + residual

        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.drop_path(self.layer_scale2(hidden_states))
        hidden_states = hidden_states + residual
        return hidden_states


class GenLIPEncoder(nn.Module):
    """Block 堆叠。详见 s07。"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([GenLIPEncoderLayer(config) for _ in range(config.num_hidden_layers)])

    def forward(self, inputs_embeds, cu_seqlens=None, attention_mask=None, position_embeddings=None):
        hidden_states = inputs_embeds
        for encoder_layer in self.layers:
            hidden_states = encoder_layer(
                hidden_states,
                cu_seqlens=cu_seqlens,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
            )
        return hidden_states


# ═══════════════════════ s08 新增:完整 GenLIPModel ═══════════════════════

@dataclass
class GenLIPModelOutput:
    """与官方 GenLIPModelOutput(L898-L904)对应的轻量输出容器。"""
    loss: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None
    hidden_states: Optional[torch.Tensor] = None


class GenLIPModel(nn.Module):
    """完整的 GenLIP(官方 L907-L1523 的教学等价体)。

    组件与官方同名:
      vision_embeddings  s01 的图像分词器
      embeddings/in_proj s02 的文本嵌入(+升维)
      visual             s07 的 Encoder(官方把主干命名为 visual,冻结/分组按这个名字匹配)
      rotary_emb         s05 的 MRoPE
      ln_post            主干出口的 LayerNorm
      proj               降回 text_embed_dim(与 in_proj 成对;同维时为 Identity)
      lm_head            词表投影(官方支持从 llm_decoder 借,教学版恒为随机初始化)
    """

    def __init__(self, config: GenLIPConfig):
        super().__init__()
        self.config = config
        self.vision_embeddings = GenLIPVisionEmbeddings(config)
        self.visual = GenLIPEncoder(config)
        self.rotary_emb = GenLIPRotaryEmbeddings(config)

        self.ln_post = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

        self.embeddings = nn.Embedding(config.vocab_size, config.text_embed_dim)
        if config.text_embed_dim != config.hidden_size:
            self.in_proj = nn.Linear(config.text_embed_dim, config.hidden_size)
            self.proj = nn.Linear(config.hidden_size, config.text_embed_dim)
        else:
            self.in_proj = nn.Identity()
            self.proj = nn.Identity()

        self.lm_head_dim = config.text_embed_dim
        self.lm_head = nn.Linear(config.text_embed_dim, config.vocab_size, bias=False)

        self.loss_fct = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    @torch.no_grad()
    def initialize_weights(self):
        """复刻官方 _init_weights 的最终效果(nn.Module.apply 是后序遍历,
        父模块的分支覆盖子模块的通用分支):
          - 注意力 q/k/v/out:xavier_uniform,bias 置零
          - GenLIPMLP 的 fc1/fc2:xavier_uniform,bias ~ N(0, 1e-6)
          - 其余 Linear / Conv2d / Embedding:N(0, initializer_range=0.02)
          - LayerNorm:weight=1, bias=0;LayerScale 的 λ 保持 ls_init_value
          - SwiGLUFFN 没有专属分支 → 三个矩阵走通用 N(0, 0.02)(官方行为如此)
        """
        std = self.config.initializer_range

        def _init(module):
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                module.weight.data.normal_(mean=0.0, std=std)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.Embedding):
                module.weight.data.normal_(mean=0.0, std=std)
            elif isinstance(module, GenLIPAttention):
                nn.init.xavier_uniform_(module.q_proj.weight)
                nn.init.xavier_uniform_(module.k_proj.weight)
                nn.init.xavier_uniform_(module.v_proj.weight)
                nn.init.xavier_uniform_(module.out_proj.weight)
                nn.init.zeros_(module.q_proj.bias)
                nn.init.zeros_(module.k_proj.bias)
                nn.init.zeros_(module.v_proj.bias)
                nn.init.zeros_(module.out_proj.bias)
            elif isinstance(module, GenLIPMLP):
                nn.init.xavier_uniform_(module.fc1.weight)
                nn.init.xavier_uniform_(module.fc2.weight)
                nn.init.normal_(module.fc1.bias, std=1e-6)
                nn.init.normal_(module.fc2.bias, std=1e-6)
            elif isinstance(module, nn.LayerNorm):
                module.bias.data.zero_()
                module.weight.data.fill_(1.0)

        self.apply(_init)

    def forward(
        self,
        input_ids: torch.Tensor = None,           # [bs, L],图像位已替换为 0
        attention_mask: torch.Tensor = None,      # 不传则由 image_mask 现算
        position_ids: torch.Tensor = None,        # [3, L] / [3, bs, L],不传则退化 1D
        labels: torch.Tensor = None,              # [bs, L],非目标位为 -100
        pixel_values: torch.Tensor = None,
        image_mask: torch.Tensor = None,          # [bs, L] bool
        image_grid_thw=None,
    ) -> GenLIPModelOutput:
        # 1) 文本嵌入 + 视觉词填空(s01/s02)
        input_embeds = self.embeddings(input_ids)
        input_embeds = self.in_proj(input_embeds)

        if pixel_values is not None:
            pixel_values = pixel_values.to(dtype=self.lm_head.weight.dtype)
            image_embeds = self.vision_embeddings(pixel_values, image_grid_thw)
            input_embeds = merge_multimodal_embeddings(input_embeds, image_embeds, image_mask)

        # 2) 混合掩码(s03)
        if attention_mask is None:
            attention_mask = get_hybrid_attn_mask(image_mask)

        # 3) 位置 id 规整到 [3, bs, L](官方 L1452-L1466)
        if position_ids is None:
            seq_len = input_embeds.shape[1]
            position_ids = (
                torch.arange(seq_len, device=input_embeds.device)
                .view(1, 1, -1)
                .expand(3, input_embeds.shape[0], -1)
            )
        if position_ids.dim() == 2:
            position_ids = position_ids.unsqueeze(1)           # [3, L] -> [3, 1, L]

        position_embeddings = self.rotary_emb(input_embeds, position_ids)

        # 4) 主干(s07)
        hidden_states = self.visual(
            input_embeds,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
        )

        # 5) 出口:LN → 降维投影(官方 L1481)
        hidden_states = self.proj(self.ln_post(hidden_states))

        # 6) shifted 交叉熵(官方 L1484-L1507;教学版修复 reshape 隐患:
        #    官方非 Liger 分支写的是 view(-1, self.lm_head_dim),类别维错用了隐藏维,
        #    只因所有 yaml 都开 use_liger_kernel 而未曾引爆 —— debug 实验 4 复现它)
        if labels is not None:
            logits = self.lm_head(hidden_states)               # [bs, L, vocab]
            logits = logits[..., :-1, :].contiguous()          # 位置 i 预测 i+1 → 最后一位没有目标
            shift_labels = labels[..., 1:].contiguous()        # 第 0 位没人预测它
            loss = self.loss_fct(
                logits.float().view(-1, self.config.vocab_size),
                shift_labels.view(-1),
            )
        else:
            logits = self.lm_head(hidden_states)
            loss = None

        return GenLIPModelOutput(loss=loss, logits=logits, hidden_states=hidden_states)


@torch.no_grad()
def greedy_decode(model, pixel_values, grid_thw, max_new_tokens=4, eos_id=1):
    """让 ViT 说话:从 [图] 开始,每步全量前向,取 argmax 续写(tiny 规模不需要 KV cache)。"""
    model.eval()
    n_img = int(grid_thw[0][0] * grid_thw[0][1] * grid_thw[0][2])
    generated = []
    for _ in range(max_new_tokens):
        text = torch.tensor(generated, dtype=torch.long)
        input_ids = torch.cat([torch.zeros(n_img, dtype=torch.long), text]).unsqueeze(0)
        image_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        image_mask[0, :n_img] = True
        position_ids = get_position_ids(image_mask, grid_thw)
        out = model(
            input_ids=input_ids,
            position_ids=position_ids,
            pixel_values=pixel_values,
            image_mask=image_mask,
            image_grid_thw=grid_thw,
        )
        next_id = int(out.logits[0, -1].argmax())
        if next_id == eos_id:
            break
        generated.append(next_id)
    return generated


# ═══════════════════ s08:玩具词表与合成图 ═══════════════════

# 玩具词表(word-level):id 0 是 <pad>(也是图像占位替换值,s02 证明过它学不到东西)
VOCAB = ["<pad>", "<eos>", "red", "green", "blue", "yellow", "solid", "checker", "stripes"]
TOK = {w: i for i, w in enumerate(VOCAB)}

COLORS = {"red": (0.9, 0.1, 0.1), "green": (0.1, 0.8, 0.2), "blue": (0.15, 0.2, 0.9), "yellow": (0.9, 0.85, 0.1)}


def make_image(color: str, pattern: str) -> torch.Tensor:
    """合成 32×32 图:纯色 / 棋盘 / 竖条纹。"""
    c = torch.tensor(COLORS[color]).view(3, 1, 1)
    img = c.expand(3, 32, 32).clone()
    if pattern == "checker":
        yy, xx = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
        blocks = ((yy // 8 + xx // 8) % 2 == 1)
        img[:, blocks] *= 0.25
    elif pattern == "stripes":
        xx = torch.arange(32)
        img[:, :, (xx // 4) % 2 == 1] *= 0.25
    return img


def make_sample(color: str, pattern: str):
    """一条训练样本:input_ids / labels / image_mask / position_ids / pixel_values。"""
    caption = [TOK[color], TOK[pattern], TOK["<eos>"]]
    n_img = 16                                                  # 32/8 × 32/8
    input_ids = torch.tensor([0] * n_img + caption)             # 图像占位已替换为 0
    labels = torch.tensor([IGNORE_INDEX] * n_img + caption)     # 只监督文字
    image_mask = torch.zeros(n_img + len(caption), dtype=torch.bool)
    image_mask[:n_img] = True
    grid_thw = [[1, 4, 4]]
    position_ids = get_position_ids(image_mask.unsqueeze(0), grid_thw)
    return dict(
        input_ids=input_ids.unsqueeze(0), labels=labels.unsqueeze(0),
        image_mask=image_mask.unsqueeze(0), position_ids=position_ids,
        pixel_values=make_image(color, pattern).unsqueeze(0), image_grid_thw=grid_thw,
    )


# ═══════════════════ s09 新增:数据契约与 Packing ═══════════════════

IMAGE_PAD_ID = 15   # 玩具版 <|image_pad|>(真实管线里是 Qwen tokenizer 的 151655)


def encode_stage1_sample(caption_ids, image_token_num):
    """Stage 1 单样本编码,镜像 Qwen2VLPretrainTemplate.encode_messages
    (multimodal_chat_template.py L264-L317,no_special_tokens=True):

      序列 = [<|image_pad|> × N] + caption + <eos>   ← 没有 vision_start/end(防 sink)
      labels:user 侧(图像)-100,assistant 侧(caption+eos)= 原 id
      然后:图像占位 → 哨兵 IMAGE_INPUT_INDEX(-200)
    """
    input_ids = [IMAGE_PAD_ID] * image_token_num + list(caption_ids) + [TOK["<eos>"]]
    labels = [IGNORE_INDEX] * image_token_num + list(caption_ids) + [TOK["<eos>"]]
    input_ids = torch.tensor(input_ids)
    labels = torch.tensor(labels)

    image_mask = input_ids == IMAGE_PAD_ID
    input_ids[image_mask] = IMAGE_INPUT_INDEX          # tokenizer 私有 id → 框架统一哨兵
    return {"input_ids": input_ids, "labels": labels, "image_mask": image_mask,
            "attention_mask": torch.ones_like(input_ids)}


def process_sample_toy(color, pattern):
    """镜像 tasks/train_genlip_stage1.py 的 process_sample(L186-L269):
    图像预处理 → 数 token → 模板编码 → 校验 → 位置 id → flex_indicators → 洗掉哨兵。"""
    pixel_values = make_image(color, pattern).unsqueeze(0)          # ≈ SigLIP2 processor 的产出
    token_h, token_w = pixel_values.shape[-2] // 8, pixel_values.shape[-1] // 8
    image_token_num = token_h * token_w
    image_grid_thw = [(1, token_h, token_w)]

    tokenized = encode_stage1_sample([TOK[color], TOK[pattern]], image_token_num)

    if tokenized["image_mask"].sum() != image_token_num:            # 官方 L250 的硬校验
        return None

    tokenized["position_ids"] = get_position_ids(
        tokenized["image_mask"].unsqueeze(0), image_grid_thw
    )                                                               # [3, L]

    # flex_indicators:文本 0,图像 1(官方 L262-L263 的 Stage 1 简化版;
    # 模型侧 get_flex_indicators 会给每张图独立编号,见 debug 实验 5)
    tokenized["flex_indicators"] = torch.zeros_like(tokenized["input_ids"])
    tokenized["flex_indicators"][tokenized["image_mask"]] = 1

    # 洗哨兵:-200 → 记 mask → 填 0(官方 L265-L266;s02 实验 1 的老朋友)
    tokenized["image_mask"] = tokenized["input_ids"] == IMAGE_INPUT_INDEX
    tokenized["input_ids"][tokenized["image_mask"]] = 0

    tokenized["pixel_values"] = pixel_values
    tokenized["image_grid_thw"] = image_grid_thw
    return tokenized


def pos2culen(position_ids):
    """从打包后的位置 id 恢复样本边界(官方 data_collator.py 的 pos2culen 思路):
    每个样本的位置从 0 重新起步 → t 轴数值回落处就是新样本的开头。"""
    t = position_ids[0]
    starts = [0] + [i for i in range(1, len(t)) if t[i] < t[i - 1]] + [len(t)]
    return torch.tensor(starts)


def pack_samples(samples):
    """镜像 OmniDataCollatorWithPacking(rmpad_with_pos_ids,data_collator.py L118-L141):
    input_ids/labels/position_ids/image_mask/flex_indicators 沿序列维拼接 → [1, ΣL];
    pixel_values 沿 batch 维拼接;样本边界处的 label 置 -100(防 shift 跨样本泄漏)。"""
    packed = {
        "input_ids": torch.cat([s["input_ids"] for s in samples]).unsqueeze(0),
        "labels": torch.cat([s["labels"] for s in samples]).unsqueeze(0),
        "image_mask": torch.cat([s["image_mask"] for s in samples]).unsqueeze(0),
        "flex_indicators": torch.cat([s["flex_indicators"] for s in samples]).unsqueeze(0),
        "position_ids": torch.cat([s["position_ids"] for s in samples], dim=-1),
        "pixel_values": torch.cat([s["pixel_values"] for s in samples], dim=0),
        "image_grid_thw": [g for s in samples for g in s["image_grid_thw"]],
    }
    cu_seqlens = pos2culen(packed["position_ids"])
    packed["labels"][:, cu_seqlens[1:-1]] = IGNORE_INDEX      # 官方 L139:边界 label 灭口
    packed["sample_ids"] = torch.repeat_interleave(
        torch.arange(len(samples)), cu_seqlens.diff()
    ).unsqueeze(0)
    packed["cu_seqlens"] = cu_seqlens
    return packed


def flex_mask_dense(sample_ids, flex_indicators):
    """把官方 FlexAttention 谓词(flex_attn_utils.py L163-L185)物化成稠密布尔矩阵:

        (causal AND 同样本) OR (q是视觉 AND 同图 AND 同样本)

    生产训练(use_flex_attn: true)的真实注意力语义就是它;CPU 上直接当 dense 掩码用。
    """
    valid = sample_ids.unsqueeze(2) >= 0
    same_sample = (sample_ids.unsqueeze(2) == sample_ids.unsqueeze(1)) & valid
    L = sample_ids.shape[1]
    causal = torch.tril(torch.ones(L, L, dtype=torch.bool)).unsqueeze(0)
    is_vision_q = (flex_indicators.unsqueeze(2) > 0)
    same_image = flex_indicators.unsqueeze(2) == flex_indicators.unsqueeze(1)
    return (causal & same_sample) | (is_vision_q & same_image & same_sample)


# ═══════════════════ s10 新增:NaViT 与视觉塔 ═══════════════════

import math


def smart_resize(height, width, factor=16, min_pixels=56 * 56, max_pixels=16 * 16 * 4 * 1280):
    """NaViT 的第一步(官方 image_processor.py L83-L109,逐行一致):
    把任意 (H, W) 缩放到 ① 两边都是 factor 的倍数 ② 总像素落在 [min, max]
    ③ 尽量保持宽高比。Stage 2 配置:min=4096(16 token)、max=262144(1024 token)。"""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def patchify_navit(image: torch.Tensor, patch_size: int):
    """NaViT 的第二步:把 [C, H, W] 切成展平 patch [N, C, p, p] + grid_thw。

    官方(image_processor.py L294-L321)用一个九维 reshape 同时处理
    temporal_patch_size 和 merge_size;GenLIP 两者都是 1,教学版取其核心六维:
    (gh, p, gw, p) 先分块、再把 (gh, gw) 提到最前 —— 顺序与 s01 的 row-major 一致。
    """
    C, H, W = image.shape
    gh, gw = H // patch_size, W // patch_size
    patches = (
        image.reshape(C, gh, patch_size, gw, patch_size)
        .permute(1, 3, 0, 2, 4)                       # [gh, gw, C, p, p]
        .reshape(gh * gw, C, patch_size, patch_size)  # [N, C, p, p]
    )
    return patches, (1, gh, gw)


class GenLIPVisionTransformer(nn.Module):
    """官方的纯视觉前向(genlip_modeling.py L795-L850)。

    embeddings → encoder,cu_seqlens 由 grid_thw 算出(每张图内部全可见)。
    ⚠ 注意它没有 rotary_emb:encoder 收到 position_embeddings=None,
    整个前向【没有任何位置信息】—— debug 实验 5 会证明它对 patch 排列是瞎的。
    实际当视觉塔用的是 GenLIPModel(带 MRoPE),这个类更像遗留脚手架。
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embeddings = GenLIPVisionEmbeddings(config)
        self.encoder = GenLIPEncoder(config)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embeddings(pixel_values, grid_thw)

        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
            dim=0, dtype=torch.int32
        )
        hidden_states = self.encoder(
            inputs_embeds=hidden_states.unsqueeze(0),
            cu_seqlens=nn.functional.pad(cu_seqlens, (1, 0), value=0),
        )
        return hidden_states


def encode_image(model: GenLIPModel, pixel_values, image_grid_thw):
    """把训练好的 GenLIP 当 MLLM 视觉塔用(对应 repro/ 的 'GenLIP-So/16 last-LN' 适配器):

    纯图像序列 → 混合掩码退化为全双向 → 主干 → ln_post 输出即视觉特征。
    丢弃:embeddings / lm_head / proj —— 文本器官退役,只留会看图的主干。
    """
    t, gh, gw = image_grid_thw[0]
    n_img = int(t * gh * gw)
    image_mask = torch.ones(1, n_img, dtype=torch.bool)

    image_embeds = model.vision_embeddings(pixel_values, image_grid_thw)
    if image_embeds.dim() == 2:                       # NaViT 路径 [N, D] → [1, N, D]
        image_embeds = image_embeds.unsqueeze(0)

    attention_mask = get_hybrid_attn_mask(image_mask)          # 全 True:纯图像退化为 ViT
    position_ids = get_position_ids(image_mask, image_grid_thw).unsqueeze(1)
    position_embeddings = model.rotary_emb(image_embeds, position_ids)

    hidden = model.visual(image_embeds, attention_mask=attention_mask,
                          position_embeddings=position_embeddings)
    return model.ln_post(hidden)                      # [1, N, D] —— 交给 MLLM projector


# ═══════════ 冒烟演示:smart_resize 一览 + 两种喂法全模型等价 ═══════════

if __name__ == "__main__":
    torch.manual_seed(0)

    print("=== smart_resize(Stage 2 配置:factor=16, min=4096, max=262144)===")
    print(f"{'原始 (H, W)':>16} {'缩放后':>12} {'网格':>9} {'token 数':>8} {'宽高比变化':>10}")
    for h, w in [(224, 224), (480, 640), (1080, 1920), (28, 2000), (50, 50)]:
        nh, nw = smart_resize(h, w, factor=16, min_pixels=4096, max_pixels=262144)
        ratio_drift = abs((nh / nw) / (h / w) - 1)
        print(f"{f'({h}, {w})':>16} {f'({nh}, {nw})':>12} {f'{nh // 16}×{nw // 16}':>9} "
              f"{nh // 16 * (nw // 16):>8} {ratio_drift:>9.1%}")
    print("=> token 数被压进 [16, 1024];宽高比基本原样保留 —— 文档、长图不再被拉成方块。\n")

    print("=== 同一张图,固定分辨率喂法 vs NaViT 喂法,全模型输出对拍 ===")
    cfg = tiny_config(drop_path_rate=0.0)
    model = GenLIPModel(cfg)
    model.initialize_weights()
    model.eval()

    img = make_image("red", "checker")                         # [3, 32, 32]
    feats_fixed = encode_image(model, img.unsqueeze(0), [[1, 4, 4]])
    patches, grid = patchify_navit(img, patch_size=8)          # [16, 3, 8, 8]
    feats_navit = encode_image(model, patches, [list(grid)])
    diff = (feats_fixed - feats_navit).abs().max().item()
    print(f"固定分辨率路径特征: {tuple(feats_fixed.shape)}")
    print(f"NaViT 展平路径特征: {tuple(feats_navit.shape)}")
    print(f"逐元素最大差      : {diff:.2e}")
    print("=> Stage 1 训出的权重可以原封不动进入 Stage 2:两阶段只是数据喂法不同,")
    print("   参数表完全相同(官方 stage2 yaml 直接 model_path 指向 stage1 checkpoint)。")
