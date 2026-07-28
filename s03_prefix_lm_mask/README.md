# s03 · Prefix-LM 掩码 —— 视觉双向,文本因果

> **本章增量**:`_create_single_modality_attn_mask` + `get_hybrid_attn_mask`(GenLIP 的心脏)、`render_mask` 可视化小工具。
> **源码锚点**:`genlip_modeling.py` L1344–L1380、L1382–L1405;`tasks/train_genlip_stage1.py` L62–L124 有一份逐行相同的拷贝(官方在模型侧与数据侧各留一份,读源码时别以为是两个不同实现)。

s02 把图文拼进了一个序列,但注意力还没有规矩:文本能看到"未来"的词,自回归训练就是抄答案。GenLIP 用**一张可见性表**同时解决三件事——本章就手写它。

## 机制:一张表,三条规矩

对序列 `[V0 V1 V2 T0 T1 T2]`,GenLIP 想要的可见性是:

```
      V0 V1 V2 T0 T1 T2
  V0 |  ■  ■  ■  ·  ·  ·     ← 视觉之间:双向(它是编码器)
  V1 |  ■  ■  ■  ·  ·  ·
  V2 |  ■  ■  ■  ·  ·  ·
  T0 |  ■  ■  ■  ■  ·  ·     ← 文本看视觉:全部(图是"前缀")
  T1 |  ■  ■  ■  ■  ■  ·     ← 文本之间:因果(不许抄未来)
  T2 |  ■  ■  ■  ■  ■  ■
```

这就是 **Prefix-LM**:前缀(图)内部双向、后缀(文)因果、后缀可看前缀。妙处在于:**视觉部分照常做双向编码(和 ViT 一样),文本部分照常做自回归(和 GPT 一样),一个 Transformer 同时是编码器和解码器**——这正是"Let ViT Speak"的机械原理。

官方实现比 6×6 例子更普适:它不假设"先图后文",而是把任意 `[B, L]` 的模态掩码切成交替段再**配对**:

```
模态掩码  : 0 0 1 1 1 0 0 1 1 0        (1=图, 0=文)
            └s0┘ └s1─┘ └s2┘ └s3┘└s4┘   差分找段边界
segment_ids: 0 0 1 1 1 2 2 3 3 4
pair_ids   : 0 0 1 1 1 1 1 2 2 2       ← (段1,段2)捆成 pair1,(段3,段4)捆成 pair2
```

**每张图和它后面紧跟的文字捆成一个 pair**,然后只需三行逻辑:

- 任何 query 可见**同 pair 的模态 token**(→ 视觉段内部双向,文本看自己的图);
- 文本 query 额外可见**同 pair、位置在前的文本**(→ 因果);
- 跨 pair 一律不可见(→ 打包多样本时天然隔离,s09 的地基)。

## 增量代码

核心函数完整如下(逐行对应官方 L1344–L1380,注释是本教程加的):

```python
def _create_single_modality_attn_mask(mask):          # mask: [B, L] bool
    is_modality = mask.int()
    # 前面补 0 再差分:0→1 / 1→0 跳变处 = 段边界
    prepended_input = torch.cat((torch.zeros(bs, 1, ...), is_modality), dim=-1)
    diffs = torch.diff(prepended_input, dim=-1)
    segment_ids = torch.cumsum((diffs != 0).int(), dim=-1)
    pair_ids = (segment_ids + 1) // 2                 # (1,2)→1, (3,4)→2 ...

    same_pair_mask = pair_ids.unsqueeze(2) == pair_ids.unsqueeze(1)

    hybrid_mask = same_pair_mask & mask.unsqueeze(1)             # 规则1:看同 pair 的模态
    text_to_text = (same_pair_mask                               # 规则2:同 pair 文本因果
                    & (~mask).unsqueeze(2) & (~mask).unsqueeze(1)
                    & torch.tril(torch.ones(L, L, dtype=bool)))
    hybrid_mask = hybrid_mask | text_to_text

    # 规则3(官方防御行):最后一个 query 补看整个最后 pair —— 见实验 6
    is_in_last_pair = pair_ids == pair_ids[:, -1].unsqueeze(1)
    hybrid_mask[:, -1, :] |= is_in_last_pair
    return hybrid_mask                                # [B, L, L] bool
```

`get_hybrid_attn_mask(image_mask, video_mask)` 把图像/视频两种模态各算一张表再取并集;都为 None(纯文本)时返回 None,s04 的注意力层会把 None 当普通 causal 处理。

## 跑起来

```bash
python genlip.py     # 打印上面那张 6×6 表
python debug.py
```

## 调试实验室

**实验 1:段与 pair 的解剖。** 把中间量全部摊开(输出见上文"机制"小节的真实数值)。差分找边界、cumsum 编段号、`(id+1)//2` 配对——三步都是纯张量操作,没有循环,`[B, L]` 批量成立。

**实验 2:packing 隔离。** 两个样本 `[a a x x x][b b b y y]` 背靠背拼成一条序列,可见性表自动呈块对角:

```text
跨样本可见格子数 = 0
```

不需要显式传样本边界——**pair 结构就是隔离墙**。s09 的 16384 长打包训练靠的正是它(以及 FlexAttention 里等价的谓词)。

**实验 3:泄漏检测器。** 八行代码扫描所有"文本 query 看到未来文本 key"的亮格:

```text
正常 mask 的文本未来泄漏: []
手动打穿 (q=3,k=5) 后    : [(3, 5)]
```

自己改 mask 之前先跑它。泄漏的典型症状:训练 loss 低得离谱(模型在抄未来答案),下游一塌糊涂。

**实验 4(隐蔽行为一):相邻的两张图会被焊成一张。** 两张图背靠背时,模态掩码只是一串连续的 1,段检测分不开它们,4×4 区域全亮。dense 掩码只认"连续段";官方 FlexAttention 路径(s09)给每张图独立的 `frame_indicator`,能把它们隔开——**dense 路径与 flex 路径存在真实的语义差异**。Stage 1 每样本一张图,两条路径等价;Stage 2 的多图对话就有区别了。

**实验 5(隐蔽行为二):开头的纯文本是"孤岛"。** 序列以文本开头时,这段文本独占 pair 0,对后面所有 token 不可见、也看不到后面:

```text
      s0 s1 V0 V1 t0 t1
  s0 |  ■  ·  ·  ·  ·  ·
  s1 |  ■  ■  ·  ·  ·  ·
  V0 |  ·  ·  ■  ■  ·  ·
  ...
```

把 system prompt 或指令放在图**前面**,它会被隔离在孤岛上,模型根本"听不见"。官方模板把指令放在图后面(`<image>Describe this image...`),恰好避开;自定义数据时这是最容易踩中的暗礁。

**实验 6(穷举考古):那行"最后一行修补"。** 官方在函数结尾让最后一个 query 补看整个最后 pair。删掉这行,穷举全部 2¹² = 4096 种长度 12 的模态排布:

```text
穷举 2^12 = 4096 种模态排布,修补前后结果不同的:0 种
```

证明它是**防御性死代码**:最后一个 query 已是序列末尾,同 pair 的模态 key 本就可见、同 pair 的文本 key 全在"过去"因果已放行。对 mask 这种正确性攸关的代码,官方宁可多一行保险——读源码时能区分"必要逻辑"和"保险丝",才算真读懂。

<details>
<summary>思考题</summary>

1. `pair_ids = (segment_ids + 1) // 2` 换成 `segment_ids // 2` 会怎样?哪些段会被错误地捆在一起?(动手改 debug.py 实验 1 验证)
2. 实验 5 的"孤岛"行为,如果想让开头文本能被后面看到(比如支持 system prompt),最少改哪一行?改完后实验 2 的 packing 隔离还成立吗?
3. `get_hybrid_attn_mask` 对 image 和 video 两张表取**并集**。如果一条序列同时有图和视频,并集会不会打穿隔离?构造一个反例或论证不会。

</details>

## 下一章

表已经画好,但它还只是一堆布尔值。s04 把它接进真正的注意力计算——Q/K/V 投影、缩放点积、softmax——并验证:mask 为 False 的位置,注意力概率精确为 0。
