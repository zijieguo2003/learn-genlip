# learn-genlip:从零拆解 GenLIP

[English](README.md)

> **一个 Transformer + 一个自回归目标,预训练出一个强视觉编码器。**
> 本教程以阶梯式增量的方式,带你亲手实现 GenLIP([Let ViT Speak: Generative Language-Image Pre-training](https://arxiv.org/abs/2605.00809))的完整架构 —— 每一章只引入一个机制,每一章的代码都能独立运行、独立调试。

风格致敬 [shareAI-lab/learn-claude-code](https://github.com/shareAI-lab/learn-claude-code):**读源码不如重写源码,重写源码不如把它弄坏再修好。**

---

## GenLIP 是什么

CLIP 家族(CLIP / SigLIP / SigLIP2)用**双塔 + 对比损失**训练视觉编码器:图像塔和文本塔各自编码,拉近配对样本。GenLIP 反其道而行:

- **没有双塔** —— 图像 patch 和文本 token 排进**同一个** Transformer;
- **没有对比损失** —— 只有一个自回归语言建模目标:**看图,逐词写出描述**;
- **没有额外文本解码器** —— 说话的就是 ViT 本身("Let ViT Speak")。

```
        CLIP / SigLIP                          GenLIP
  ┌─────────┐   ┌─────────┐          ┌──────────────────────────┐
  │ 图像塔  │   │ 文本塔  │          │      一个 Transformer      │
  │  (ViT)  │   │ (Text)  │          │ [V V V ... V][T T T ... T]│
  └────┬────┘   └────┬────┘          │  视觉双向   ← 文本因果    │
       └── 对比损失 ──┘               └───────────┬──────────────┘
        (拉近配对图文)                     next-token 交叉熵
                                          (只监督文本部分)
```

训练完成后,把文本相关参数丢掉,剩下的主干就是一个可以接入 MLLM 的视觉编码器,在 Doc/OCR 类任务上尤其强。

**本教程的中心是源码**:所有章节围绕官方实现 `veomni/models/transformers/genlip/genlip_modeling.py`(约 1500 行)展开,类名、张量布局、初始化方式与源码一一对应,每章标注源码行号锚点。

## 阶梯地图

每章一个机制,每章的 `genlip.py` 都是在上一章文件上的**增量生长**(新增代码以 `═══ s0X 新增 ═══` 分隔标注),每章的 `debug.py` 是可以直接运行的调试实验(含至少一个"故意弄坏"环节)。

| 章节 | 主题 | 新增机制 | 一句话 |
|---|---|---|---|
| [s01](s01_patch_embedding/) | Patch Embedding | `Conv2d` 图像分词器 | 一张图,变成一串"视觉词" |
| [s02](s02_unified_sequence/) | 统一序列 | 文本嵌入 + `masked_scatter` | 图和文坐进同一排座位 |
| [s03](s03_prefix_lm_mask/) | Prefix-LM 掩码 | 混合注意力掩码 | 视觉双向,文本因果 |
| [s04](s04_attention/) | 注意力 | eager attention + 掩码接线 | 掩码真正生效的地方 |
| [s05](s05_mrope/) | MRoPE | 三维旋转位置编码 | 每个 token 一个 (t,h,w) 地址 |
| [s06](s06_gated_attention/) | 门控注意力 | 输入相关的 sigmoid 门 | 给注意力装一个阀门 |
| [s07](s07_encoder_layer/) | 完整 Block | SwiGLU / LayerScale / DropPath | 稳定地叠 27 层 |
| [s08](s08_genlip_model/) | 端到端模型 | LM head + shifted 交叉熵 | 让 ViT 开口说话 |
| [s09](s09_data_and_packing/) | 数据与 Packing | 样本契约 + 16384 打包 | 16384 个座位的座位表 |
| [s10](s10_navit/) | NaViT 与视觉塔 | 动态分辨率 + 编码器用法 | 原生宽高比进场 |
| [s11](s11_aimv2_transplant/) | **拓展延伸** | AIMv2 权重移植 + 微调分析 | 器官移植与排异反应 |

里程碑:
- **s01–s03**:数据表示层 —— 图文如何变成一个序列,谁能看见谁;
- **s04–s07**:计算层 —— 注意力、位置编码与稳定性组件,逐个装进 Block;
- **s08**:闭环 —— tiny 模型在合成数据上过拟合,greedy 解码真的"说出"描述;
- **s09–s10**:工程层 —— 真实训练的数据契约、打包与两阶段(224 固定分辨率 → NaViT);
- **s11**:研究层 —— 把 AIMv2 等自回归预训练 ViT 的权重移植进 GenLIP,分析缺失件与微调策略。

## 环境

只需要 Python ≥ 3.10、PyTorch ≥ 2.4(CPU 即可)、NumPy。**不需要 GPU,不需要下载任何权重或数据集**——所有实验用合成数据,在笔记本 CPU 上秒级~分钟级完成。

```bash
pip install torch numpy          # CPU 版即可
cd s01_patch_embedding
python genlip.py                 # 本章模型冒烟
python debug.py                  # 本章调试实验(README 中的输出都由它产生)
```

## 与官方源码的关系

- 教程实现是官方实现的**教学等价体**:同名类(`GenLIPVisionEmbeddings` / `GenLIPAttention` / `GenLIPEncoderLayer` / `GenLIPModel`)、同张量布局、同初始化,但剥离了 FSDP / FlexAttention 编译 / Liger kernel / 序列并行等工程依赖,CPU 可跑。
- 每章 README 的「源码锚点」小节给出对应的 `genlip_modeling.py` 行号区间;差异之处(如源码中非 Liger 分支的 reshape 隐患,s08 实验 4)会在正文明确指出。
- 各章 README 中的所有实验输出均为 `debug.py` 的**真实运行结果**,不是手写的示意。
- `tools/align_with_source.py` 可将教学实现与官方源码逐元素对拍(通过 AST 抽取官方类,不需要安装 veomni 的重依赖)。当前结论:掩码、Patch Embedding、MRoPE、FFN、LayerScale 全部 **max diff = 0**:

```bash
python tools/align_with_source.py --src /path/to/GenLIP/veomni/models/transformers/genlip/genlip_modeling.py
```

## 参考配置速查(官方 `configs/model_configs/genlip/`)

| 配置 | 层数 | hidden | FFN | heads | patch | text_embed | mrope_section | 特性开关 |
|---|---|---|---|---|---|---|---|---|
| `genlip_l16_224` | 24 | 1152 | 2752 | 16 | 16 | 1024 | [8,12,12] | swiglu + gated_attn + ls 0.1 + dp 0.1 |
| `genlip_so16_224` | 27 | 1152 | 3072 | 16 | 16 | 1152 | [12,12,12] | 同上 |
| `genlip_g16_224` | 40 | 1536 | 4096 | 16 | 16 | 1024 | [16,16,16] | 同上,dp 0.2 |

两阶段训练:Stage 1 固定 224×224(SigLIP2 image processor + Qwen3 tokenizer,lr 1e-3);Stage 2 NaViT 原生宽高比(每图 16~1024 个视觉 token,lr 1e-4,继承 Stage 1 权重)。教程 demo 统一使用 tiny 配置(hidden 64 / 2 层 / 4 头 / patch 8 / 32×32 图),机制与满血配置完全一致。

## 目录结构

```
learn-genlip/
├── README.md                     ← 你在这里
├── s01_patch_embedding/          每章三件套:
│   ├── README.md                 ← 叙事 + 增量代码讲解 + 真实调试输出
│   ├── genlip.py                 ← 累积实现(可独立运行)
│   └── debug.py                  ← 调试实验(可独立运行)
├── s02_unified_sequence/
├── ...
├── s11_aimv2_transplant/
└── tools/
    └── align_with_source.py      ← 与官方源码数值对拍
```

## 参考

- 论文:[Let ViT Speak: Generative Language-Image Pre-training](https://arxiv.org/abs/2605.00809)(Fang et al., 2026)
- 官方代码:[YanFangCS/GenLIP](https://github.com/YanFangCS/GenLIP)(基于 ByteDance [VeOmni](https://github.com/ByteDance-Seed/VeOmni))
- 前置阅读(不强制):ViT、RoPE、Qwen2-VL 的 MRoPE、AIM / AIMv2
