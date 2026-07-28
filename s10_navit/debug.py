# s10 调试实验:smart_resize 的边界、squeeze 陷阱、全注意力退化、视觉塔冒烟、位置盲测试
# 运行:python debug.py
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import torch.nn as nn

from genlip import (
    GenLIPModel,
    GenLIPVisionTransformer,
    _create_single_modality_attn_mask,
    encode_image,
    make_image,
    patchify_navit,
    render_mask,
    smart_resize,
    tiny_config,
)


def section(title):
    print(f"\n{'═' * 62}\n  {title}\n{'═' * 62}")


torch.manual_seed(0)
cfg = tiny_config(drop_path_rate=0.0)
model = GenLIPModel(cfg)
model.initialize_weights()
model.eval()


# ────────────────────────────────────────────────────────────────
section("实验 1:smart_resize 的三条边界")
# 边界 1:超出 max_pixels → beta 缩小
h, w = 1080, 1920
nh, nw = smart_resize(h, w, 16, 4096, 262144)
print(f"1080p 超预算:beta = sqrt({h * w}/262144) = {(h * w / 262144) ** 0.5:.3f} → ({nh}, {nw}),{nh // 16 * nw // 16} token ≤ 1024 ✓")
# 边界 2:低于 min_pixels → 放大
nh, nw = smart_resize(50, 50, 16, 4096, 262144)
print(f"50×50 太小  :放大到 ({nh}, {nw}) = 恰好 {nh // 16 * nw // 16} token(下限)")
# 边界 3:极端宽高比 → 拒收
try:
    smart_resize(10, 3000, 16, 4096, 262144)
except ValueError as e:
    print(f"10×3000     :ValueError: {str(e)[:60]}...")
print("=> 上限防爆算力(1024 token),下限保底信息量(16 token),比例 >200 直接拒收;")
print("   注意 28×2000 这类合法长图:短边被顶到 factor 下限,宽高比漂移可达 ~14%。")


# ────────────────────────────────────────────────────────────────
section("实验 2(故障注入):单 patch 图与 squeeze() 陷阱")
one_patch = torch.randn(1, 3, 8, 8)          # N=1:一张只有一个 patch 的'图'
emb = model.vision_embeddings(one_patch)
print(f"输入 [1, 3, 8, 8](NaViT 路径)→ vision_embeddings 输出 shape = {tuple(emb.shape)}")
print("=> 期望 [1, 64],实际 [64]!官方 L208 的 .squeeze() 不带 dim 参数,")
print("   把 N=1 的 batch 维也挤掉了。后续 masked_scatter 仍能靠元素数对上而不报错,")
print("   属于'幸存型 bug';但任何按 [N, D] 索引的下游代码都会当场翻车。")
print("   生产配置 min_pixels=4096(≥16 patch)恰好让 N=1 永不出现 —— 配置当了挡箭牌。")
print("   稳妥写法:squeeze(-1).squeeze(-2) 只挤空间维。")


# ────────────────────────────────────────────────────────────────
section("实验 3:纯图像输入,Prefix-LM 退化为全双向 ViT")
image_only = torch.ones(1, 6, dtype=torch.bool)
hybrid = _create_single_modality_attn_mask(image_only)
print(render_mask(hybrid[0], [f"V{i}" for i in range(6)]))
assert bool(hybrid.all())
print("\n=> 整张表全亮:没有文本段时,pair 只剩一个视觉段,双向规则覆盖一切。")
print("   所以'当编码器用'不需要改任何模型代码 —— 掩码自己退化成了标准 ViT。")


# ────────────────────────────────────────────────────────────────
section("实验 4:视觉塔冒烟 —— 冻结主干 + 可训练 projector(repro 的做法)")
img = make_image("blue", "stripes")
feats = encode_image(model, img.unsqueeze(0), [[1, 4, 4]])
print(f"视觉特征: {tuple(feats.shape)}   (satisfies MLLM projector 契约 [1, N, D])")

model.requires_grad_(False)                   # 官方 repro:Frozen vision tower
projector = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 32))   # 2 层 MLP
fake_llm_loss = projector(encode_image(model, img.unsqueeze(0), [[1, 4, 4]])).square().mean()
fake_llm_loss.backward()
tower_grads = [p.grad for p in model.parameters() if p.grad is not None]
proj_grad = projector[0].weight.grad.norm().item()
print(f"冻结塔的带梯度参数数 = {len(tower_grads)};projector 第一层 grad 范数 = {proj_grad:.4f}")
assert len(tower_grads) == 0 and proj_grad > 0
print("=> 塔纹丝不动、projector 在学 —— repro/ 受控实验的最小复刻:")
print("   GenLIP-So/16 (last-LN, 384px, 576 token) vs SigLIP2-So/16,同 projector 同 LLM 对比。")
model.requires_grad_(True)


# ────────────────────────────────────────────────────────────────
section("实验 5(考古实锤):GenLIPVisionTransformer 是位置盲")
torch.manual_seed(1)
vt = GenLIPVisionTransformer(cfg)
vt.eval()
img = make_image("green", "checker")
patches, _ = patchify_navit(img, 8)           # 16 个 patch

with torch.no_grad():
    out_a = vt(patches, torch.tensor([[1, 4, 4]]))    # 声称是 4×4 网格
    out_b = vt(patches, torch.tensor([[1, 2, 8]]))    # 声称是 2×8 网格
print(f"同一批 patch,声称 4×4 vs 2×8:GenLIPVisionTransformer 输出最大差 = {(out_a - out_b).abs().max():.2e}")

with torch.no_grad():
    f_a = encode_image(model, patches, [[1, 4, 4]])
    f_b = encode_image(model, patches, [[1, 2, 8]])
print(f"同样两种声称        :encode_image(带 MRoPE) 输出最大差 = {(f_a - f_b).abs().max():.2e}")
print("=> GenLIPVisionTransformer 没接 rotary_emb(L830 只传了 cu_seqlens),")
print("   网格怎么摆它都看不见 —— 遗留脚手架,别拿它当真正的视觉塔;")
print("   encode_image 走 GenLIPModel 的 MRoPE,网格一变特征立刻不同。")

print("\ns10 调试实验全部通过 ✓")
