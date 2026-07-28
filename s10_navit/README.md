# s10 · NaViT 与视觉塔 —— 原生宽高比进场

> **本章增量**:`smart_resize`(动态分辨率数学)、`patchify_navit`(patch 展平)、`GenLIPVisionTransformer`(官方纯视觉前向的镜像)、`encode_image`(把 GenLIP 当 MLLM 视觉塔用)。
> **源码锚点**:`image_processor.py` L83–L109(smart_resize)、L294–L321(九维 reshape 展平);`genlip_modeling.py` L795–L850(`GenLIPVisionTransformer`);`configs/pretrain/genlip/stage2/*.yaml`(NaViT 配置);`repro/`(视觉塔受控实验)。

Stage 1 把所有图拉成 224×224——文档、海报、长截图都被压成方块。Stage 2 换 **NaViT** 打法:图按原始宽高比缩放到 16 的倍数,切成 16~1024 个 patch **展平**送入模型(lr 降到 1e-4,权重直接继承 Stage 1)。训练完之后,GenLIP 的最终归宿是"退役"成 MLLM 的视觉塔。本章把这两件事都跑通。

## 机制一:smart_resize 的三条军规

```text
       原始 (H, W)          缩放后        网格  token 数      宽高比变化
      (224, 224)   (224, 224)     14×14      196      0.0%
      (480, 640)   (432, 576)     27×36      972      0.0%
    (1080, 1920)   (384, 672)     24×42     1008      1.6%
      (28, 2000)   (32, 2000)     2×125      250     14.3%
        (50, 50)     (64, 64)       4×4       16      0.0%
```

① 两边取整到 factor(=patch_size×merge_size=16)的倍数;② 总像素超 `max_pixels`(262144 → 1024 token)按 `beta=√(HW/max)` 等比缩,低于 `min_pixels`(4096 → 16 token)等比放大;③ 宽高比尽量保持(比例 >200 直接拒收)。上限防爆算力、下限保底信息量——`[16, 1024]` 就是论文里每图视觉 token 的预算区间。

## 机制二:展平进模型的两步

```python
patches, grid = patchify_navit(img, 16)     # [C,H,W] → [N,3,16,16] + (1,gh,gw)
# s01 的 NaViT 分支接手:Conv2d 输出 [N,D,1,1] → squeeze → [N,D]
```

官方在 image processor 里用一个**九维 reshape**(L305–L316)同时处理 `temporal_patch_size` 和 `merge_size`(GenLIP 两者皆 1);教学版取其六维核心,(gh, gw) 在前、(p, p) 在后——与 s01 的 row-major 秩序一脉相承,s05 的 MRoPE 坐标才对得上号。

**权重零迁移**:Stage 1 → Stage 2 参数表完全相同(官方 stage2 yaml 的 `model_path` 直接指向 stage1 checkpoint),变的只是数据喂法。冒烟演示用同一个模型对拍两种喂法:

```text
固定分辨率路径特征: (1, 16, 64)
NaViT 展平路径特征: (1, 16, 64)
逐元素最大差      : 0.00e+00
```

## 机制三:退役成视觉塔

```python
def encode_image(model, pixel_values, image_grid_thw):
    image_mask = 全 True                       # 纯图像
    attention_mask = get_hybrid_attn_mask(...)  # → 全双向(实验 3)
    ...
    return model.ln_post(hidden)               # 'last-LN' 特征,交给 MLLM projector
```

丢掉 `embeddings` / `lm_head` / `proj`,留下 patch 卷积 + 主干 + `ln_post`。官方 `repro/` 的受控实验正是这么用的:**冻结 GenLIP-So/16(last-LN,384px → 576 token)+ 2 层 MLP projector + Qwen2.5-1.5B**,与同几何的 SigLIP2-So/16 公平对打。

## 调试实验室

**实验 1:smart_resize 三条边界**(超预算缩、不足放大、比例拒收)。注意 28×2000 这类合法长图:短边被顶到 factor 下限,宽高比漂移可达 ~14%——OCR 数据里真实存在的形状。

**实验 3:纯图像输入,Prefix-LM 退化为全双向 ViT。**

```text
      V0 V1 V2 V3 V4 V5
  V0 |  ■  ■  ■  ■  ■  ■   (整张表全亮)
```

没有文本段时 pair 只剩一个视觉段,双向规则覆盖一切——**当编码器用不需要改任何模型代码,掩码自己退化成了标准 ViT**。这是 s03 那套 pair 机制送的礼物。

**实验 4:视觉塔冒烟。**

```text
冻结塔的带梯度参数数 = 0;projector 第一层 grad 范数 = 0.2675
```

冻结主干 + 可训练 projector 的最小复刻,梯度边界清晰。

## 常见故障与诊断

**实验 2:单 patch 图与 squeeze() 陷阱**(s01 思考题回收)。

```text
输入 [1, 3, 8, 8](NaViT 路径)→ vision_embeddings 输出 shape = (64,)
```

官方 L208 的 `.squeeze()` 不带 dim 参数,N=1 时把 batch 维也挤掉。`masked_scatter` 靠元素数仍能对上、不报错——"幸存型 bug";任何按 `[N, D]` 索引的下游当场翻车。生产配置 `min_pixels=4096`(≥16 patch)恰好让 N=1 永不出现——**配置当了挡箭牌**。稳妥写法:`squeeze(-1).squeeze(-2)`。

**实验 5(考古实锤):`GenLIPVisionTransformer` 是位置盲。**

```text
同一批 patch,声称 4×4 vs 2×8:GenLIPVisionTransformer 输出最大差 = 0.00e+00
同样两种声称        :encode_image(带 MRoPE) 输出最大差 = 3.29e-02
```

官方这个类的 forward 只传了 `cu_seqlens`、没接 `rotary_emb`(L830)——网格怎么摆它都看不见。它是遗留脚手架,**真正的视觉塔要走 GenLIPModel 的 MRoPE 路径**(教学版 `encode_image` 即是)。判别一个"视觉前向"是否可用的一秒测试:换个网格声称,输出会不会变。

<details>
<summary>思考题</summary>

1. Stage 2 数据里一条 16384 序列要装若干张 16~1024 token 的图。`constraint_max_len`(train_genlip_stage1.py L126–L149)规定"截断若砍到图像 token 就丢样本"——为什么图像不能像文本那样截一半?
2. `smart_resize` 的 28×2000 案例宽高比漂移 14%。如果任务是表格 OCR,你会调 `min_pixels`/`max_pixels` 还是 factor?各有什么代价?
3. repro 用 **384px** 跑 So/16(576 token),而预训练 Stage 1 是 224px(196 token)。MRoPE 的相对性(s05 实验 5)如何支撑这种"训练小图、推理大图"的外推?哪个轴上仍可能有外推误差?

</details>

## 下一章(拓展延伸)

十章下来,GenLIP 的每个器官你都亲手造过一遍。最后一章做一场真正的研究实验:**器官移植**——把 AIMv2(Apple 的自回归预训练 ViT,与 GenLIP 目标同源)训练好的权重直接装进 GenLIP 的身体,数一数缺了哪些零件、每个缺件怎么"保功能初始化",再回答一个开放问题:少量微调,能不能追平甚至超过从零训练?
