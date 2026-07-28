# s01 · Patch Embedding —— 一张图,变成一串"视觉词"

> **本章增量**:`GenLIPConfig`(最小字段)+ `GenLIPVisionEmbeddings`,即 GenLIP 的"图像分词器"。
> **源码锚点**:`genlip_modeling.py` L178–L214(`GenLIPVisionEmbeddings`)、L75–L174(`GenLIPConfig`)、L864–L896(`_init_weights`)。

GenLIP 的口号是"让 ViT 说话"。要让模型把图像和文字放进**同一个** Transformer,第一步是把两者变成同一种东西:**token 序列**。文字有 tokenizer,图像的"tokenizer"就是本章的 `GenLIPVisionEmbeddings`——整个类只有一个 `Conv2d`。

## 机制:为什么一个卷积就够了

把 224×224 的图切成 16×16 的小块(patch),每块拉平后线性投影到 `hidden_size` 维——这个"切块+投影"恰好等价于一次 `Conv2d(kernel=16, stride=16)`:

```
224×224×3 ──Conv2d(k=16,s=16)──> 14×14×1152 ──flatten──> 196 个 1152 维向量
   (一张图)                        (特征图)                (196 个"视觉词")
```

和标准 ViT 相比,GenLIP 在这里**少了两样东西**:

1. **没有 CLS token** —— GenLIP 不需要一个聚合向量去做对比学习,它的输出是给后面的文本 token"看"的;
2. **没有位置编码** —— 位置信息完全由 s05 的 MRoPE 在注意力内部提供。所以这一层是纯粹的"内容编码"。

## 增量代码

本章的 `genlip.py` 从零开始,两个类都是新增:

```python
class GenLIPVisionEmbeddings(nn.Module):
    def __init__(self, config: GenLIPConfig):
        super().__init__()
        self.patch_embedding = nn.Conv2d(
            in_channels=config.num_channels,
            out_channels=config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,        # kernel=stride → 不重叠切块
        )

    def forward(self, pixel_values, grid_thw=None):
        target_dtype = self.patch_embedding.weight.dtype
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))

        if patch_embeds.shape[-1] * patch_embeds.shape[-2] == 1:
            patch_embeds = patch_embeds.squeeze()            # NaViT 路径(Stage 2)
        else:
            patch_embeds = patch_embeds.flatten(2).transpose(1, 2)  # 固定分辨率路径(Stage 1)
        return patch_embeds
```

注意 forward 里的 **if 分支**,它对应 GenLIP 的两阶段训练:

| | 输入形状 | 卷积输出 | 返回 |
|---|---|---|---|
| Stage 1 固定 224 | `[B, 3, 224, 224]` | `[B, D, 14, 14]` | `[B, 196, D]` |
| Stage 2 NaViT | `[N, 3, 16, 16]`(N 个已展平 patch) | `[N, D, 1, 1]` | `[N, D]` |

Stage 2 的数据管线(s10)会**预先**把任意宽高比的图切成 N 个 16×16 的小块,每个小块单独过卷积,输出空间尺寸是 1×1——`shape[-1] * shape[-2] == 1` 这个判断就是靠它区分两条路径的。同一个卷积核,两种喂法,数学上完全等价(实验 3 会验证到逐元素误差为 0)。

`grid_thw` 参数本章还用不上(它记录每张图的 时间×高×宽 网格,s05/s10 的主角),先按官方签名留位。

## 跑起来

```bash
python genlip.py
```

```text
[stage1] (2, 3, 32, 32) -> (2, 16, 64)
[navit ] (16, 3, 8, 8) -> (16, 64)
[so16  ] 224x224 / patch16 -> 196 tokens, dim 1152
```

教程全程用 tiny 配置(32×32 图 / patch 8 / hidden 64 → 每图 16 个 token)演示,机制与满血 so16(224 / patch 16 / hidden 1152 → 196 token)完全一致。

## 调试实验室

以下输出全部来自 `python debug.py`,建议逐个实验读。

**实验 1:形状追踪。** 看清 `[B,C,H,W] → [B,D,gh,gw] → [B,N,D]` 的每一步:

```text
输入图像        : (2, 3, 32, 32)          (B, C, H, W)
Conv2d 输出     : (2, 64, 4, 4)   (B, D, H/p, W/p)
flatten+transpose: (2, 16, 64)      (B, N=H/p*W/p, D)
```

**实验 2:展平顺序。** 把第 k 个 patch 的像素全部写成 k,再把卷积核手动改成"求平均",输出 token 的取值就直接暴露了展平顺序:

```text
每个 token 的取值(取第 0 维): [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
=> patch 按 从左到右、从上到下(row-major)展平
```

这个顺序是 s05 中 MRoPE 计算 `(h, w)` 坐标的前提——`flatten(2)` 先走宽再走高,坐标生成必须同序,否则位置编码会"贴错地址"。

**实验 3:两条路径等价。** 手动把图 reshape 成 `[16, 3, 8, 8]` 的展平 patch 走 NaViT 分支,与整图走 Stage 1 分支对比:

```text
逐元素最大差      : 0.00e+00   (两条路径只是喂法不同,数学上同一个卷积)
```

注意手动切 patch 用的 `reshape(1,3,4,8,4,8).permute(0,2,4,1,3,5)` ——维度顺序必须让 (gh, gw) 在前、(p, p) 在后,这正是 s10 官方 image processor 里那串 9 维 reshape+transpose 的迷你版。

**实验 4:梯度检查。** 像素与卷积核都拿到有限非零梯度,这一层是可训练的起点:

```text
输入梯度  : shape=(1, 3, 32, 32), |grad|均值=0.2924, 全有限=True
卷积核梯度: shape=(64, 3, 8, 8), |grad|均值=3.2535, 全有限=True
```

## 常见故障与诊断

**把 channels-last 的图直接喂进来**(实验 5)。numpy/PIL 世界默认 `[H, W, C]`,忘了转置就会得到:

```text
RuntimeError: Given groups=1, weight of size [64, 3, 8, 8],
expected input[1, 32, 32, 3] to have 3 channels, but got 32 channels instead
```

看到 "expected ... 3 channels" 时先怀疑布局而不是数据本身——s09 接入真实图像数据时还会遇到它。

**读源码抠细节**(实验 6):官方 `_init_weights` 先写了 `isinstance(module, (nn.Linear, nn.Conv2d))`(N(0, 0.02) 初始化),后面又给 `nn.Conv2d` 单独写了 fan-in 截断正态分支——但 Conv2d 永远先命中第一个分支,后者是 **dead code**:

```text
实际生效: N(0, 0.02)            -> 实测 std = 0.0200
够不着的: trunc_normal(std=sqrt(1/fan_in)) 本想给 std = 0.0722
```

所以 GenLIP 的 patch 卷积实际上用 N(0, 0.02) 初始化。这不是本教程唯一一处"源码考古",s08 还有一个更隐蔽的(非 Liger 分支的 reshape)。

<details>
<summary>思考题</summary>

1. 如果把 `stride` 改成 `patch_size // 2`(重叠切块),token 数会变成多少?为什么 GenLIP 不这么做?(提示:16384 长度的 packing 预算,s09)
2. NaViT 分支的 `patch_embeds.squeeze()` 在 N=1(整图只有一个 patch)时会把输出挤成 `[D]` 而不是 `[1, D]`。什么样的输入会触发?(s10 会回到这个坑)
3. 卷积核 `[D, 3, p, p]` 与"先拉平 patch 再乘 `[3*p*p, D]` 矩阵"严格等价吗?写三行代码验证。(s11 的 patch 尺寸重采样依赖这个视角)

</details>

## 下一章

图像已经变成了 16 个"视觉词",但它们现在和文字毫无关系。s02 我们引入文本嵌入,并用一个不起眼却极其关键的算子——`masked_scatter`——把视觉词**填进**文本序列的占位符里,组成 GenLIP 的统一序列。
