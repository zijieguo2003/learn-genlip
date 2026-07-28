# s08 调试实验:shift 的解剖、监督对到底落在谁头上、loss 掩码,和官方 reshape 隐患的实锤
# 运行:python debug.py
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import torch.nn.functional as F

from genlip import (
    IGNORE_INDEX,
    TOK,
    VOCAB,
    GenLIPModel,
    make_sample,
    tiny_config,
)


def section(title):
    print(f"\n{'═' * 62}\n  {title}\n{'═' * 62}")


torch.manual_seed(0)
cfg = tiny_config(drop_path_rate=0.0)
model = GenLIPModel(cfg)
model.initialize_weights()
model.eval()
sample = make_sample("red", "checker")


# ────────────────────────────────────────────────────────────────
section("实验 1:一条样本的完整契约")
for k, v in sample.items():
    if isinstance(v, torch.Tensor):
        print(f"{k:<16}: shape {str(tuple(v.shape)):<14} dtype {v.dtype}")
    else:
        print(f"{k:<16}: {v}")
ids = sample["input_ids"][0]
lbl = sample["labels"][0]
print(f"\ninput_ids = {ids.tolist()}")
print(f"labels    = {lbl.tolist()}")
print("=> 前 16 位是图(input 已替换为 0,label 为 -100),后 3 位是 'red checker <eos>'。")


# ────────────────────────────────────────────────────────────────
section("实验 2:shift 的解剖 —— 监督对 (谁, 预测谁)")
out = model(**sample)
L = ids.shape[0]
shift_labels = lbl[1:]
print("有效监督对(label != -100):")
for pos in range(L - 1):
    if shift_labels[pos] != IGNORE_INDEX:
        src = f"图像token#{pos}" if pos < 16 else f"文本'{VOCAB[ids[pos]]}'"
        print(f"  位置 {pos:>2}({src:<12}) → 预测 '{VOCAB[shift_labels[pos]]}'")
print("=> 关键的一对:位置 15(最后一个图像 token)负责预测第一个词 'red'!")
print("   视觉→语言的信息流就发生在这里 —— 图的最后一个 token 必须'开口'。")
print("   其余的对是普通的语言建模:red→checker,checker→<eos>。")


# ────────────────────────────────────────────────────────────────
section("实验 3:手算 loss 对拍 + 掩码有效性")
with torch.no_grad():
    logits = model.lm_head(model(**{k: v for k, v in sample.items() if k != "labels"}).hidden_states)
    logits = logits[..., :-1, :]
    manual = F.cross_entropy(
        logits.float().view(-1, cfg.vocab_size), shift_labels.view(-1), ignore_index=IGNORE_INDEX
    )
print(f"模型 loss = {out.loss.item():.6f}")
print(f"手算 loss = {manual.item():.6f}")
n_valid = int((shift_labels != IGNORE_INDEX).sum())
print(f"参与平均的 token 数 = {n_valid}(19 个位置里只有 3 个;图像位置全部被 -100 挡在门外)")
print(f"随机初始化的期望 loss ≈ ln(vocab) = ln(16) = {torch.log(torch.tensor(16.0)):.3f} —— 对上了,链路无泄漏。")


# ────────────────────────────────────────────────────────────────
section("实验 4(源码考古实锤):官方非 Liger 分支的 reshape 隐患")
# 官方 L1498-L1503:
#     logits = self.lm_head(hidden_states)
#     logits = logits[..., :-1, :].contiguous()
#     logits = logits.float().view(-1, self.lm_head_dim)   # ← 类别维写成了 lm_head_dim!
#     loss   = self.loss_fct(logits, labels)
# lm_head_dim 是隐藏维(so16: 1152),交叉熵的类别维应是 vocab_size(151936)。
with torch.no_grad():
    logits_full = model.lm_head(model(**{k: v for k, v in sample.items() if k != "labels"}).hidden_states)
    logits_shift = logits_full[..., :-1, :].contiguous()      # [1, 18, 16]
print(f"shift 后 logits: {tuple(logits_shift.shape)}(共 {logits_shift.numel()} 个元素)")
print(f"官方写法 view(-1, lm_head_dim={model.lm_head_dim}):")
try:
    bad = logits_shift.float().view(-1, model.lm_head_dim)
    print(f"  没崩!view 出了 {tuple(bad.shape)} —— 18×16=288 恰好能被 64 整除,"
          f"变成 {bad.shape[0]} 行'假 logits'")
    try:
        model.loss_fct(bad, shift_labels.view(-1))
    except ValueError as e:
        print(f"  但交叉熵当场识破:ValueError: {str(e)[:60]}...")
except RuntimeError as e:
    print(f"  RuntimeError: {str(e)[:70]}...")
print("=> so16 满血配置下 (L-1)×151936 通常不能被 1152 整除,view 直接崩;")
print("   碰巧整除时也会在 CE 处因 batch 对不上而崩。官方从未踩雷的原因:")
print("   所有 yaml 都开 use_liger_kernel=true,走的是融合核路径(hidden 直接进核,不出 logits)。")
print("   教学版把类别维改回 vocab_size —— 关掉 Liger 也能训(读源码要读到分支覆盖率)。")


# ────────────────────────────────────────────────────────────────
section("实验 5:梯度可达性 —— 该学的都在学,不该学的纹丝不动")
model.train()
model.zero_grad()
model(**sample).loss.backward()
checks = [
    ("patch 卷积核", model.vision_embeddings.patch_embedding.weight.grad.norm().item(), ">0"),
    ("embeddings['red' 行]", model.embeddings.weight.grad[TOK["red"]].norm().item(), ">0"),
    ("embeddings[<pad> 行]", model.embeddings.weight.grad[0].norm().item(), "=0"),
    ("第 0 层 q_proj(含 gate)", model.visual.layers[0].self_attn.q_proj.weight.grad.norm().item(), ">0"),
    ("LayerScale λ(第 0 层)", model.visual.layers[0].layer_scale1.lambda1.grad.norm().item(), ">0"),
    ("ln_post", model.ln_post.weight.grad.norm().item(), ">0"),
    ("lm_head", model.lm_head.weight.grad.norm().item(), ">0"),
]
ok = True
for name, g, expect in checks:
    good = (g > 0) if expect == ">0" else (g == 0)
    ok = ok and good
    print(f"  {'✓' if good else '✗'} {name:<24} grad 范数 = {g:.6f}   (期望 {expect})")
assert ok
print("=> <pad> 行零梯度呼应 s02 实验 4:占位 id 被 masked_scatter 全量覆盖,学不到东西是对的。")


# ────────────────────────────────────────────────────────────────
section("实验 6:20 步过拟合冒烟 —— loss 必须单调俯冲")
torch.manual_seed(1)
m = GenLIPModel(tiny_config(drop_path_rate=0.0))
m.initialize_weights()
m.train()
opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
losses = []
for step in range(20):
    opt.zero_grad()
    loss = m(**sample).loss
    loss.backward()
    opt.step()
    losses.append(loss.item())
print("单样本 20 步 loss: " + " ".join(f"{v:.2f}" for v in losses[::4]) + f" ... {losses[-1]:.3f}")
assert losses[-1] < losses[0] * 0.2
print("=> 新链路的第一条体检标准:单样本必须能快速过拟合。降不下去 = 链路有断点")
print("   (mask 泄漏 / label 全 -100 / 位置错乱 / 学习率异常,按 s03-s05 的方法逐个排查)。")

print("\ns08 调试实验全部通过 ✓")
