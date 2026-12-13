# Learn GenLIP from Scratch

[Chinese version](README.zh-CN.md) · [Paper](https://arxiv.org/abs/2605.00809) · [Official implementation](https://github.com/YanFangCS/GenLIP)

Build a vision transformer that learns to describe an image one token at a time. This tutorial reconstructs GenLIP in eleven runnable chapters. Each chapter adds one mechanism and includes a debugging exercise that lets you see what breaks when you change it.

## Run the first chapter

Use Python 3.10 or newer, PyTorch 2.4 or newer, and NumPy. The examples run on a CPU with synthetic inputs. You can start without downloading a dataset or pretrained checkpoint.

```sh
git clone https://github.com/zijieguo2003/learn-genlip.git
cd learn-genlip
python -m pip install "torch>=2.4" numpy
cd s01_patch_embedding
python genlip.py
python debug.py
```

Start with [the patch embedding implementation](s01_patch_embedding/genlip.py). Follow a single image through the convolution, then use [the debugging script](s01_patch_embedding/debug.py) to inspect the resulting sequence. Chapter notes and code comments are in Chinese.

## What the model learns

CLIP and SigLIP train separate image and text encoders to align paired examples. GenLIP places image patches and text tokens in a single transformer. The attention mask lets each image patch attend to every other patch. Text positions can see the image and the caption prefix. The training loss scores the next text token.

```text
Image patches   [v1 v2 v3 v4]   bidirectional attention
Caption tokens  [t1 t2 t3 … ]   image context + causal text attention
                       |
               next-token prediction
```

After pretraining, the visual backbone can serve as the image encoder in a multimodal model. Chapter 10 shows how to use it with images of different aspect ratios.

## Chapter guide

| Chapter | Mechanism | What to inspect |
| --- | --- | --- |
| [01 · Patch embedding](s01_patch_embedding/) | Conv2d patch projection | How an image becomes a sequence |
| [02 · Unified sequence](s02_unified_sequence/) | Text embeddings and masked scatter | Where the visual tokens go |
| [03 · Prefix LM](s03_prefix_lm_mask/) | Hybrid attention mask | Which tokens can see one another |
| [04 · Attention](s04_attention/) | Eager attention | How masking changes attention weights |
| [05 · MRoPE](s05_mrope/) | Rotary embeddings across three axes | The time, row, and column of each token |
| [06 · Gated attention](s06_gated_attention/) | Input-dependent sigmoid gates | How gates modulate the output |
| [07 · Encoder layer](s07_encoder_layer/) | SwiGLU, LayerScale, and DropPath | How a complete block fits together |
| [08 · End-to-end model](s08_genlip_model/) | Language modeling head and shifted loss | Overfitting synthetic samples and decoding a caption |
| [09 · Data and packing](s09_data_and_packing/) | Sample format and packing | Fitting examples into 16,384 positions |
| [10 · NaViT](s10_navit/) | Dynamic resolution | Preserving aspect ratios and using the vision tower |
| [11 · AIMv2 transfer](s11_aimv2_transplant/) | Weight transfer and fine-tuning | Which parameters transfer and which need initialization |

Each directory has a chapter README, a self-contained `genlip.py`, and a `debug.py` experiment. Compare adjacent implementations to isolate the new mechanism. The teaching format was inspired by [learn-claude-code](https://github.com/shareAI-lab/learn-claude-code).

## Compare with the reference implementation

The tutorial follows the class names, tensor layouts, and initialization in the official VeOmni implementation. The small examples omit distributed training and specialized kernels so that you can inspect intermediate values locally. The chapter notes point to the corresponding source lines.

The [alignment script](tools/align_with_source.py) extracts reference classes from a local copy of the official source and compares their outputs with the teaching implementation. Run it from the tutorial root.

```sh
python tools/align_with_source.py --src /path/to/GenLIP/veomni/models/transformers/genlip/genlip_modeling.py
```

The original tutorial reports zero maximum absolute difference for the mask, patch embeddings, MRoPE, feed-forward network, and LayerScale in its alignment checks.

## Reference configurations

The official configurations live under `configs/model_configs/genlip/`. All three use 16-pixel patches, SwiGLU, gated attention, and LayerScale initialized to 0.1.

| Configuration | Layers | Hidden | FFN | Heads | Text embedding | MRoPE sections | DropPath |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `genlip_l16_224` | 24 | 1152 | 2752 | 16 | 1024 | 8, 12, 12 | 0.1 |
| `genlip_so16_224` | 27 | 1152 | 3072 | 16 | 1152 | 12, 12, 12 | 0.1 |
| `genlip_g16_224` | 40 | 1536 | 4096 | 16 | 1024 | 16, 16, 16 | 0.2 |

The reference training recipe starts at 224 × 224 with a SigLIP2 image processor, a Qwen3 tokenizer, and a learning rate of 0.001. The second stage starts from those weights and uses NaViT with 16–1,024 visual tokens per image and a learning rate of 0.0001. For small debugging runs, the tutorial uses a 64-dimensional model with two layers, four heads, and 8-pixel patches on 32 × 32 images.

## Further reading

- Fang et al., [Let ViT Speak: Generative Language-Image Pre-training](https://arxiv.org/abs/2605.00809), 2026.
- [GenLIP source](https://github.com/YanFangCS/GenLIP) and the [VeOmni training framework](https://github.com/ByteDance-Seed/VeOmni).
