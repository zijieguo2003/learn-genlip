# learn-genlip · s08 —— 端到端 GenLIPModel:让 ViT 开口说话
#
# 对应官方源码:veomni/models/transformers/genlip/genlip_modeling.py
#   - GenLIPModel.__init__      (L907-L967,教学版不含 llm_decoder / Liger 分支)
#   - initialize_weights        (L864-L896 _init_weights + L969-L1004 smart_apply)
#   - GenLIPModel.forward       (L1408-L1523)
#   - 损失计算与 shift           (L1484-L1507,教学版修复非 Liger 分支的 reshape 隐患)
#
# 运行:python genlip.py   (CPU ~1 分钟:过拟合 8 个合成样本,然后让模型看图说话)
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


# ═══════════════════ 冒烟演示:过拟合 8 张合成图,然后看图说话 ═══════════════════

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


if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = tiny_config(drop_path_rate=0.0)       # 8 样本的过拟合不需要正则
    model = GenLIPModel(cfg)
    model.initialize_weights()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"tiny GenLIP 参数量: {n_params / 1e3:.0f}K "
          f"(hidden 64 / 2 层 / 4 头 / patch 8 / vocab {cfg.vocab_size})\n")

    train_set = [make_sample(c, p) for c in COLORS for p in ["solid", "checker", "stripes"]][:8]

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    model.train()
    steps = 300
    for step in range(1, steps + 1):
        total = 0.0
        optimizer.zero_grad()
        for sample in train_set:
            loss = model(**sample).loss / len(train_set)
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 官方 max_grad_norm: 1.0
        optimizer.step()
        if step == 1 or step % 50 == 0:
            print(f"step {step:>3}  loss = {total:.4f}")

    print("\n=== 让 ViT 说话(greedy 解码,前 16 个 token 是图,后面全是它自己写的)===")
    for c in COLORS:
        for p in ["solid", "checker", "stripes"]:
            img = make_image(c, p).unsqueeze(0)
            words = [VOCAB[i] for i in greedy_decode(model, img, [[1, 4, 4]])]
            seen = "训练见过" if any(s for s in train_set if torch.equal(s["pixel_values"][0], img[0])) else "没见过 "
            print(f"  [{seen}] {c:>6}-{p:<8} 的图 → ViT 说:「{' '.join(words)}」")
