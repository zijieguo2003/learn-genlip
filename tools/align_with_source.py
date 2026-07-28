# learn-genlip · 与官方源码数值对拍
#
# 用 AST 从官方 genlip_modeling.py 中抽取纯净的类/函数定义并隔离执行
# (绕开 veomni/timm/liger/flash_attn 等重依赖),与教学实现逐元素对比。
#
# 用法:
#   python tools/align_with_source.py --src /path/to/GenLIP/veomni/models/transformers/genlip/genlip_modeling.py
#   (默认尝试 ../GenLIP/... 的相对路径)
import argparse
import ast
import sys
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "s11_aimv2_transplant"))   # 最完整的教学实现

import genlip as teach  # noqa: E402

# 需要抽取的官方符号(全部只依赖 torch / nn / 标准库)
WANTED = [
    "GenLIPVisionEmbeddings",
    "GenLIPRotaryEmbeddings",
    "rotate_half",
    "apply_multimodal_rotary_pos_emb",
    "apply_mrope_interleaved_rotary_pos_emb",
    "GenLIPMLP",
    "GenLIPSwiGLUFFN",
    "GenLIPLayerScale",
]
# _create_single_modality_attn_mask / get_hybrid_attn_mask 是 GenLIPModel 的方法,单独抽取
WANTED_METHODS = ["_create_single_modality_attn_mask", "get_hybrid_attn_mask"]


def extract_official(src_path: Path):
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    ns = {
        "torch": torch, "nn": nn, "F": nn.functional, "math": __import__("math"),
        "Optional": __import__("typing").Optional, "Tuple": __import__("typing").Tuple,
        "Callable": __import__("typing").Callable, "Union": __import__("typing").Union,
        "List": __import__("typing").List, "Dict": __import__("typing").Dict,
        "ACT2FN": teach.ACT2FN,                       # 官方来自 transformers,行为一致
        "GenLIPConfig": teach.GenLIPConfig,           # 官方 Config 依赖 transformers,用教学版代
    }
    picked = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in WANTED:
            code = ast.get_source_segment(src_path.read_text(encoding="utf-8"), node)
            exec(compile(code, f"<official:{node.name}>", "exec"), ns)
            picked.append(node.name)
        if isinstance(node, ast.ClassDef) and node.name == "GenLIPModel":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in WANTED_METHODS:
                    code = ast.get_source_segment(src_path.read_text(encoding="utf-8"), item)
                    exec(compile(code, f"<official:{item.name}>", "exec"), ns)
                    picked.append(item.name)
    missing = (set(WANTED) | set(WANTED_METHODS)) - set(picked)
    if missing:
        raise RuntimeError(f"官方源码中未找到:{missing}")
    return ns


def check(name, a, b, tol=0.0):
    diff = (a - b).abs().max().item() if a.dtype.is_floating_point else int((a != b).sum())
    ok = diff <= tol
    print(f"  {'✓' if ok else '✗'} {name:<44} max diff = {diff:.3g}")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default=str(HERE.parent.parent / "GenLIP" / "veomni" / "models"
                                             / "transformers" / "genlip" / "genlip_modeling.py"))
    args = parser.parse_args()
    src = Path(args.src)
    if not src.exists():
        print(f"找不到官方源码:{src}\n请用 --src 指定 genlip_modeling.py 的路径。")
        sys.exit(1)

    print(f"官方源码:{src}")
    official = extract_official(src)
    torch.manual_seed(0)
    ok = True

    print("\n[1] Prefix-LM 掩码(s03)——随机模态排布 × 64")
    fn_off = official["_create_single_modality_attn_mask"]
    for _ in range(64):
        m = torch.rand(2, 17) < 0.5
        ok &= torch.equal(fn_off(None, m), teach._create_single_modality_attn_mask(m))
    print(f"  {'✓' if ok else '✗'} _create_single_modality_attn_mask            64/64 逐元素一致")

    print("\n[2] Patch Embedding(s01)")
    # 官方类还会读这几个视觉字段(教学 tiny 配置经 kwargs 透传补齐)
    cfg = teach.tiny_config(spatial_merge_size=1, temporal_patch_size=1, tokens_per_second=2)
    t_emb = teach.GenLIPVisionEmbeddings(cfg)
    o_emb = official["GenLIPVisionEmbeddings"](cfg)
    o_emb.load_state_dict(t_emb.state_dict())
    x = torch.randn(2, 3, 32, 32)
    ok &= check("GenLIPVisionEmbeddings(固定分辨率)", t_emb(x), o_emb(x))
    flat = torch.randn(16, 3, 8, 8)
    ok &= check("GenLIPVisionEmbeddings(NaViT)", t_emb(flat), o_emb(flat))

    print("\n[3] MRoPE(s05)")
    t_rot = teach.GenLIPRotaryEmbeddings(cfg)
    o_rot = official["GenLIPRotaryEmbeddings"](cfg)
    pos = teach.get_position_ids(torch.tensor([[1] * 6 + [0] * 4], dtype=torch.bool), [[1, 2, 3]])
    xf = torch.randn(1, 10, cfg.hidden_size)
    tc, ts = t_rot(xf, pos.unsqueeze(1))
    oc, os_ = o_rot(xf, pos.unsqueeze(1))
    ok &= check("GenLIPRotaryEmbeddings.cos", tc, oc)
    ok &= check("GenLIPRotaryEmbeddings.sin", ts, os_)
    q = torch.randn(1, 4, 10, 16)
    k = torch.randn(1, 4, 10, 16)
    tq, tk = teach.apply_mrope_interleaved_rotary_pos_emb(q, k, tc, ts, [3, 3, 2])
    oq, ok_ = official["apply_mrope_interleaved_rotary_pos_emb"](q, k, oc, os_, [3, 3, 2])
    ok &= check("apply_mrope_interleaved_rotary_pos_emb(q)", tq, oq)
    ok &= check("apply_mrope_interleaved_rotary_pos_emb(k)", tk, ok_)

    print("\n[4] FFN 与 LayerScale(s07)")
    for cls_name in ["GenLIPMLP", "GenLIPSwiGLUFFN"]:
        t_mod = getattr(teach, cls_name)(cfg)
        o_mod = official[cls_name](cfg)
        o_mod.load_state_dict(t_mod.state_dict())
        xin = torch.randn(2, 5, cfg.hidden_size)
        ok &= check(cls_name, t_mod(xin), o_mod(xin))
    t_ls = teach.GenLIPLayerScale(cfg)
    o_ls = official["GenLIPLayerScale"](cfg)
    o_ls.load_state_dict(t_ls.state_dict())
    xin = torch.randn(2, 5, cfg.hidden_size)
    ok &= check("GenLIPLayerScale", t_ls(xin.clone()), o_ls(xin.clone()))

    print("\n" + ("全部对拍通过 ✓ —— 教学实现与官方源码数值一致" if ok else "存在不一致 ✗,请检查上面的 ✗ 项"))
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
