# s02 · 统一序列 —— 图和文坐进同一排座位

> **本章增量**:哨兵常量(`IGNORE_INDEX`/`IMAGE_INPUT_INDEX`)、文本嵌入两件套(`embeddings` + `in_proj`)、`merge_multimodal_embeddings`(即 `masked_scatter` 拼接)。
> **源码锚点**:`genlip_modeling.py` L924–L931(文本嵌入与投影)、L1429–L1437(forward 开头的 masked_scatter);`veomni/data/constants.py`(哨兵值);`tasks/train_genlip_stage1.py` L250、L265–L266(数据侧校验)。

s01 把图变成了 16 个视觉词,但 GenLIP 是**单塔**模型:视觉词必须和文本 token 排进同一个序列,才能被同一个 Transformer 处理。本章解决"怎么排"的问题。

## 机制:占位符 + 填空

GenLIP 采用 Qwen2-VL 系的经典做法,分两步走:

```
数据管线(s09 详解):
  caption = "red square"
  input_ids = [-200]×196 ++ tokenize("red square")     ← 图像先用哨兵 -200 占座
              └─ image_mask = (input_ids == -200)       ← 记住座位在哪
              └─ input_ids[image_mask] = 0              ← 换成合法 id,才能查 embedding 表

模型 forward(本章):
  input_embeds = in_proj(embeddings(input_ids))         ← 全序列先按纯文本查表
  image_embeds = vision_embeddings(pixel_values)        ← s01 的视觉词
  input_embeds = input_embeds.masked_scatter(           ← 视觉词按顺序"填空"
                     image_mask.unsqueeze(-1).expand_as(input_embeds),
                     image_embeds)
```

为什么不直接 `torch.cat([image_embeds, text_embeds])`?因为真实序列里图像的位置**不固定**:Stage 2 的对话数据里图像可能出现在句子中间、一条样本可能有多张图、打包(s09)后一条 16384 长序列里有几十张图。"占位符 + masked_scatter" 让**数据管线**全权决定布局,模型侧只做一次无条件的填空——这是整个多模态数据流最重要的解耦设计。

另一个值得注意的点:Stage 1 的序列是 `[图][文]` 而**没有** `<|vision_start|>`/`<|vision_end|>` 包裹(chat template 传了 `no_special_tokens=True`,官方注释说这是"缓解 attention sink 的简化版")。s06 讲门控注意力时会回到 attention sink 这个话题。

## 增量代码

在 s01 的文件末尾生长出三样东西(`═══ s02 新增 ═══` 分隔线之后):

**哨兵常量** ——两个负数,负得各有讲究:

```python
IGNORE_INDEX = -100        # label 用:PyTorch CrossEntropyLoss(ignore_index=-100) 的约定
IMAGE_INPUT_INDEX = -200   # input_ids 用:图像占位 token,进 embedding 前必须被替换掉
```

**文本嵌入两件套** ——对应官方 `GenLIPModel.__init__` L924–L931:

```python
embeddings = nn.Embedding(config.vocab_size, config.text_embed_dim)
if config.text_embed_dim != config.hidden_size:
    in_proj = nn.Linear(config.text_embed_dim, config.hidden_size)   # l16: 1024→1152
else:
    in_proj = nn.Identity()                                          # so16: 1152=1152
```

`text_embed_dim` 允许文本嵌入维度与主干不同(l16 用 1024,配 `in_proj`/`proj` 两个 Linear 进出主干;s08 会见到出口那个 `proj`)。

**填空函数** ——官方 forward L1436–L1437 的逐行镜像:

```python
def merge_multimodal_embeddings(input_embeds, image_embeds, image_mask):
    scatter_image_mask = image_mask.unsqueeze(-1).expand_as(input_embeds)
    return input_embeds.masked_scatter(scatter_image_mask, image_embeds)
```

`masked_scatter` 的语义:把 `image_embeds` 的元素**按 row-major 顺序**依次填进 mask 为 True 的位置。它不关心 `image_embeds` 是 `[B,N,D]` 还是 `[N,D]`——只按元素顺序填。于是 s01 的 patch 展平顺序(左→右、上→下)必须与占位符顺序一致,第 k 个 patch 才会落在第 k 个座位上。

## 跑起来

```bash
python genlip.py
```

```text
input_ids   : (1, 21)  前 4 个 = [0, 0, 0, 0] (占位已替换为 0)
image_mask  : (1, 21)  True 数 = 16
文本嵌入    : (1, 21, 64)
视觉词      : (1, 16, 64)
统一序列    : (1, 21, 64)   ← 前 16 个位置已换成视觉词
```

## 调试实验室

**实验 1(故障注入):忘记替换 -200。** 最经典的一步错:

```text
input_ids = [-200, -200, -200, -200, 11, 7, 23]
IndexError: index out of range in self
修复后 input_ids = [0, 0, 0, 0, 11, 7, 23],embedding 正常:(1, 7, 64)
```

`nn.Embedding` 是查表,-200 不是合法行号。看到多模态训练里的 `index out of range in self`,第一反应应该是"哨兵没洗干净"。

**实验 2:masked_scatter 解剖。** 文本嵌入全填 0,视觉词取值 1..4,替换痕迹一目了然:

```text
image_mask     = [1, 1, 1, 1, 0, 0, 0]
merged 每个位置的值(取第 0 维) = [1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0]
```

**实验 3(故障注入):数量不一致的两副面孔。**

```text
少给 → RuntimeError: Number of elements of source < number of ones in mask...
多给 → 不报错!merged = [1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0]
```

视觉词比占位少,PyTorch 会报错;**比占位多却静默丢弃**——多余的 patch 无声消失,模型照常训练,指标默默变差。这就是官方在数据侧硬校验的原因(`train_genlip_stage1.py` L250:`image_mask.sum() != image_token_num` 直接丢样本)。防这类错要靠数据契约,不能指望框架报错。

**实验 4:梯度的分流。** 占位符查的是 embedding 第 0 行,但:

```text
embedding 第 0 行(被占位符查过 16 次)grad 范数 = 0.0000
embedding 第 11/7/23 行(真实文本)  grad 范数 = 8.0000 / 8.0000 / 8.0000
patch 卷积核                        grad 范数 = 420.3700
```

`masked_scatter` 在反向时把被覆盖位置的梯度**改道**给了 `image_embeds`(进而给 s01 的卷积核),第 0 行一分梯度也拿不到。所以"占位符用哪个 id"根本不重要——它只是个不参与前向的占座道具。

**实验 5:l16 的 in_proj。** `text_embed_dim != hidden_size` 时 in_proj 才是真 Linear:

```text
embedding 输出: (1, 3, 48)  (text_embed_dim=48)
in_proj  输出 : (1, 3, 64)  (hidden_size=64)  in_proj = Linear
so16 两维相等 : in_proj = Identity(白过一趟,零开销)
```

<details>
<summary>思考题</summary>

1. 如果两张图的 patch 数分别是 4 和 9,`image_mask` 里有两段 True(4 个 + 9 个),`image_embeds` 是 13 行——masked_scatter 会把它们填对吗?顺序由谁保证?
2. 实验 4 中 embedding 第 11 行的 grad 范数恰好是 8.0000,这个数是怎么来的?(提示:loss 是 `sum()`,in_proj 是 Identity,D=64)
3. 官方 forward 里 `pixel_values.to(dtype=self.lm_head.weight.dtype)`(L1434)——为什么要以 **lm_head** 的 dtype 为准而不是卷积自己的?(bf16 混合精度训练下想一想)

</details>

## 下一章

图文已经同席,但现在它们**互相全可见**——文本能"偷看"还没写出来的下一个词,自回归训练就成了作弊。s03 我们手写 GenLIP 最核心的一张表:混合注意力掩码——视觉之间双向、文本看视觉、文本之间因果。
