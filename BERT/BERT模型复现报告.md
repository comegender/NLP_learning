# BERT 情感分析模型报告

## 1. 模型整体架构

本模型从零实现了 BERT（Bidirectional Encoder Representations from Transformers）架构，用于 IMDB 电影评论二分类情感分析任务。整个 pipeline 包含以下模块：

```
原始文本 → BertTokenizer(WordPiece) → input_ids + segment_ids
    → Embedding → 4×EncoderLayer → Pooler → Classifier → 情感标签 (0/1)
```

**模型整体参数配置：**

| 参数 | 值 | 说明 |
|------|:--:|------|
| d_model | 256 | 隐藏层维度 |
| n_layers | 4 | Transformer 编码层数 |
| n_heads | 8 | 多头注意力头数 |
| d_k / d_v | 32 | 每个头的 K/V 维度 |
| d_ff | 1024 | 前馈网络中间层维度 |
| maxlen | 256 | 最大序列长度 |
| vocab_size | 30000 | 词表大小 |
| 总参数量 | 10.97M | BERT-mini 规格 |

模型按数据流顺序由以下五大组件串联而成：

```
BERT
├── Embedding        # 词嵌入 + 位置嵌入 + 段落嵌入 → LayerNorm
├── EncoderLayer ×4  # 每层 = MultiHeadAttention + FeedForwardNet
├── Pooler (fc)      # LayerNorm → Linear → Dropout → Tanh
└── Classifier       # Dropout → Linear(256, 2)
```

---

## 2. 模型各层详细设计

### 2.1 嵌入层 (Embedding)

嵌入层将离散的 token ID 序列映射为连续的稠密向量表示，由三个可学习的嵌入矩阵叠加而成：

$$\text{Embedding}(x, seg) = \text{LayerNorm}\big(TokenEmbed(x) + PosEmbed(pos) + SegEmbed(seg)\big)$$

- **Token Embedding**：`nn.Embedding(vocab_size=30000, d_model=256)`，将每个 WordPiece token 映射为 256 维向量
- **Position Embedding**：`nn.Embedding(maxlen=256, d_model=256)`，学习每个绝对位置的编码，使模型感知序列顺序。位置 ID 由 `torch.arange(seq_len)` 在线生成并自动跟随输入设备（CPU/CUDA）
- **Segment Embedding**：`nn.Embedding(n_segments=2, d_model=256)`，区分句子 A 和句子 B。本任务为单句分类，segment_id 全为 0

三个嵌入相加后经 LayerNorm 归一化输出，确保不同来源的嵌入在同一数值尺度上。

#### nn.Embedding 原理剖析

三个嵌入层（Token / Position / Segment Embedding）的核心都是 PyTorch 的 `nn.Embedding` 模块，它是 NLP 模型将离散符号转化为连续向量的基础组件。

**本质：可学习的查找表**

`nn.Embedding(vocab_size, d_model)` 本质上是一个形状为 `[vocab_size, d_model]` 的可学习参数矩阵，按行索引取值：

```
输入: token ID 序列  [B, L]      整数，取值范围 0 ~ vocab_size-1
参数: 嵌入矩阵        [V, D]      可学习浮点数矩阵
输出: 嵌入向量序列    [B, L, D]   查表结果
```

**前向传播过程：**

$$Output[i][j] = Weight[input\_ids[i][j]]$$

对于输入序列中的每个整数 ID，以其值作为行号，从参数矩阵 $W \in \mathbb{R}^{V \times D}$ 中取出对应行。例如 token ID=2（`[CLS]`），就从矩阵的第 2 行取出一个 256 维向量。查表操作对不同位置的相同 ID 复用同一行向量，因此 `nn.Embedding` 的参数量仅取决于词表大小 $V$ 和嵌入维度 $D$，与输入序列长度无关。

**反向传播（梯度更新）：**

由于查表操作不可微（整数索引无法求导），`nn.Embedding` 的反向传播采用**稀疏更新策略**：

1. 收集输入序列中出现的所有 token ID
2. 在前向传播时记录每个 token ID 所对应的输出位置
3. 反向传播时，将输出 `[B, L, D]` 位置上的梯度按 token ID 分组累加，得到参数矩阵 `[V, D]` 上的梯度
4. 对于输入序列中**未出现**的 token ID，该行参数在本轮不更新

**实际计算示例：**

假设序列 `[CLS] i love this movie [SEP]` 的 token ID 为 `[2, 102, 993, 202, 811, 3]`（B=1, L=6），嵌入维度 D=256。`nn.Embedding(30000, 256)` 的参数矩阵形状为 `[30000, 256]`：

```
step 1: 以序列中的 6 个整数 [2, 102, 993, 202, 811, 3] 作为行索引
step 2: 提取矩阵中第 2, 102, 993, 202, 811, 3 行的 256 维向量
step 3: 输出形状 [1, 6, 256]
```

参数矩阵中未被索引到的 29994 行（如 token "zebra" 对应的行号），本轮既不参与前向计算，也不更新梯度——只有真正出现在 batch 中的 token 才会被更新。

**三个嵌入矩阵的参数规模：**

| 嵌入层 | 参数形状 | 参数量 |
|--------|---------|:------:|
| Token Embedding | `[30000, 256]` | 7,680,000 |
| Position Embedding | `[256, 256]` | 65,536 |
| Segment Embedding | `[2, 256]` | 512 |
| **合计** | — | **7,746,048** |

其中 Token Embedding 占了嵌入层约 99% 的参数，也是整个模型 10.97M 参数中最大的单一部分（~70%）。这是因为词表大小（30000）远大于最大序列长度（256）和段落数（2），覆盖三万种不同的子词单元需要大量的嵌入向量。

**为什么用嵌入层而非 one-hot？**

如果采用 one-hot 编码 `[V]` 再接线性层 `[V, D]`，矩阵乘法为 $[B, L, V] \times [V, D]$。对于 V=30000、D=256 的情况，每个 token 都会产生 30000 维的中间张量，内存消耗巨大且 99.9% 的计算是在与零相乘。`nn.Embedding` 的查表实现正是针对这一稀疏计算的优化——只提取需要的行，跳过所有零元素运算。

### 2.2 缩放点积注意力 (Scaled Dot-Product Attention)

这是 Transformer 的核心计算单元。给定 Query、Key、Value 三个矩阵，注意力机制计算每个位置对序列中所有位置的加权聚合：

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) \cdot V$$

**计算流程：**
1. $Q$ 与 $K^T$ 做矩阵乘法得到原始注意力分数矩阵 `scores`
2. 除以 $\sqrt{d_k}$ 进行缩放，防止点积值过大导致 softmax 梯度消失
3. 若有 `attn_mask`（值为 0/1 布尔张量），将对应位置置为 $-\infty$（代码中 `-1e9`），softmax 后该位置权重趋近于 0
4. softmax 得到注意力权重分布
5. 权重矩阵乘以 $V$ 得到上下文表示

**Pad Mask 机制：** `get_attn_pad_mask` 函数在输入序列中标记 `[PAD]`（id=0）位置为 True，形状从 `[B, L]` 广播为 `[B, 1, L]` 再 expand 到 `[B, L, L]`。这使得每个位置的注意力计算时会忽略所有填充位置。

### 2.3 多头注意力 (Multi-Head Attention)

单头注意力只学习一种"关注模式"，多头注意力并行学习多个不同的注意力投影，使模型能同时关注不同子空间的信息：

$$\text{MultiHead}(Q, K, V) = \text{LayerNorm}\big(X + \text{Dropout}(\text{Concat}(head_1, ..., head_h) \cdot W^O)\big)$$

$$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

**具体实现：**

1. 输入 $X$（残差保存）：通过三个线性层 `W_Q`, `W_K`, `W_V` 投影到 `n_heads × d_k` 维空间
2. `view + transpose` 将张量从 `[B, L, n_heads×d_k]` 重整为 `[B, n_heads, L, d_k]`，实现"多头"并行
3. attn_mask 广播到所有头：`[B, 1, L, L] → [B, n_heads, L, L]`
4. 调用 ScaledDotProductAttention 计算每个头的上下文
5. 拼接所有头并投影回 `d_model` 维，经 Dropout(0.1) 后与残差相加，LayerNorm 归一化

### 2.4 前馈网络 (Feed-Forward Network)

每个 Encoder 层在注意力之后接一个位置独立的两层全连接网络，为模型引入非线性变换能力：

$$\text{FFN}(x) = \text{LayerNorm}\big(x + \text{Dropout}(W_2 \cdot \text{GELU}(W_1 \cdot x))\big)$$

- `fc1`：`d_model(256) → d_ff(1024)`，4 倍扩张
- 激活函数：**GELU**（Gaussian Error Linear Unit），$\text{GELU}(x) = x \cdot 0.5 \cdot (1 + \text{erf}(x/\sqrt{2}))$。相比 ReLU 更平滑，是 BERT 原论文的选择
- `fc2`：`d_ff(1024) → d_model(256)`，压缩回原维度
- Dropout(0.1) + 残差连接 + LayerNorm

### 2.5 编码器层 (Encoder Layer) 与 Transformer 原理

每个 EncoderLayer 由两个子层组成，这是 Transformer 编码器的标准结构：

```
EncoderLayer
├── Multi-Head Self-Attention  (带残差 + LayerNorm)
└── Feed-Forward Network       (带残差 + LayerNorm)
```

**Transformer 核心原理：**

传统的 RNN/LSTM 按时间步串行处理序列，无法并行且长距离依赖衰减严重。Transformer 用**自注意力机制**替代循环结构：

- **并行计算**：所有位置同时计算注意力，训练效率大幅提升
- **全局依赖**：每个位置直接与序列中所有位置交互，信息传递路径长度为 O(1)，而非 RNN 的 O(n)
- **位置编码**：由于没有循环结构，需要显式注入位置信息（Position Embedding）

**自注意力 (Self-Attention) 的含义**：Q、K、V 三者来自同一输入（`enc_self_attn(enc_inputs, enc_inputs, enc_inputs)`），即序列中的每个词同时作为查询、键和值，让序列"自己看自己"来理解词与词之间的关系。例如在 "The movie was not good" 中，"not" 会对 "good" 产生高注意力权重，帮助模型理解否定语义。

### 2.6 池化层与分类器 (Pooler & Classifier)

BERT 使用 `[CLS]` 位置（序列第一个 token）的输出作为整个序列的聚合表示：

- **Pooler**：`LayerNorm → Linear(256,256) → Dropout(0.5) → Tanh`。取 `output[:, 0]`（即 [CLS] 位置的最终隐状态），经 LayerNorm 归一化后做一次线性变换和 Tanh 激活
- **Classifier**：`Dropout(0.1) → Linear(256, 2)`。输出两类 logits，经 CrossEntropyLoss 训练

---

## 3. 采用的优化策略

### 3.1 数据预处理

**数据集**：IMDB 50K 电影评论（训练 25000 条 / 测试 25000 条），标签为 0（负面）和 1（正面）。

**分词器——从零训练 WordPiece**：

整个 WordPiece 词表在 IMDB 训练集上**从零训练**，不使用任何预训练权重或外部分词库。算法流程：

1. 文本预处理：统一转为小写，正则表达式清除 `<br>` 标签并分隔标点符号
2. 统计词频，过滤出现次数 < 2 的低频词
3. 将每个词拆分为字符级子词（首字符不加前缀，后续字符加 `##` 前缀）
4. 迭代合并：每轮计算所有相邻子词对的 WordPiece 得分 `score(a,b) = count(a,b) / (count(a) × count(b))`，选择得分最高的对合并
5. 重复直到词表达 `vocab_size=30000`

得分公式的设计思想：$count(a,b)$ 高说明这对子词经常一起出现（应合并），除以 $count(a) \times count(b)$ 是为了**抑制高频字符**之间的合并偏好，让稀有字符的组合也能被合理合并。

**特殊 token 的 ID 分配**（与模型的 pad mask 检测 `eq(0)` 兼容）：

| Token | ID | 用途 |
|-------|:--:|------|
| `[PAD]` | 0 | 填充符，补齐序列长度 |
| `[UNK]` | 1 | 未知词 |
| `[CLS]` | 2 | 序列起始标记，用于分类 |
| `[SEP]` | 3 | 序列结束标记 |
| `[MASK]` | 4 | 掩码标记，用于数据增强 |

每个样本编码为 `[CLS] + token_ids + [SEP]`，pad/truncate 到 256 长度。

**数据增强**：

训练集每条样本在编码为 token ID 后，对 `[CLS]...[SEP]` 中间的非特殊 token 进行三项随机扰动：

| 增强方法 | 概率 | 说明 |
|---------|:----:|------|
| Token Mask | 15% | 随机替换为 `[MASK]` token |
| Token Delete | 10% | 随机删除 token |
| Token Swap | 5% | 随机交换相邻 token |

三项增强相互独立叠加，总计约 27% 的 token 被扰动。增强仅在训练时生效，测试时不增强。

### 3.2 归一化层 (Layer Normalization)

模型中每个子层（嵌入、多头注意力、前馈网络、池化器）的输出均经 LayerNorm 归一化。LayerNorm 对每个样本的特征维度独立归一化：

$$\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sigma} + \beta$$

其中 $\mu$ 和 $\sigma$ 是在 `d_model` 维度上计算的均值和标准差，$\gamma$ 和 $\beta$ 为可学习参数。相比 BatchNorm，LayerNorm 不依赖 batch 统计量，更适合 NLP 的变长序列场景，训练和推理行为一致。

归一化位置采用 **Post-LN**（先做子层计算再归一化）结构：`LayerNorm(x + Sublayer(x))`。

### 3.3 正则化策略

| 策略 | 位置 | 参数 | 原理 |
|------|------|:----:|------|
| **Dropout** | 注意力输出 | p=0.1 | 随机置零 10% 神经元，迫使网络学习冗余表示，防止共适应 |
| **Dropout** | FFN 输出 | p=0.1 | 同上 |
| **Dropout** | 池化层 | p=0.5 | 更高置零率，在分类瓶颈处强力正则 |
| **Dropout** | 分类器前 | p=0.1 | 最后一道随机扰动 |
| **Weight Decay** | AdamW | λ=0.01 | L2 正则，每次更新参数衰减 0.01%，压制过大权重 |
| **数据增强** | 训练集 | ~27% | Token mask/delete/swap，迫使模型学习鲁棒特征 |
| **梯度裁剪** | 所有参数 | max_norm=1.0 | 限制梯度 L2 范数不超过 1.0，防止梯度爆炸 |

### 3.4 训练配置与学习率策略

| 配置项 | 值 |
|--------|:--:|
| 优化器 | AdamW (β₁=0.9, β₂=0.999) |
| 初始学习率 | 5×10⁻⁵ |
| Weight Decay | 0.01 |
| Batch Size | 32 |
| 最大 Epoch | 20 |
| 损失函数 | CrossEntropyLoss |
| 梯度裁剪 | max_norm=1.0 |

**学习率退火 (ReduceLROnPlateau)**：

采用基于验证损失的 plateau 检测策略：
- 监控指标：测试集 loss
- 模式：`min`（loss 不下降视为 plateau）
- 衰减因子：0.5（达到 plateau 时 LR 减半）
- 忍耐轮数：2（连续 2 个 epoch 测试 loss 不降才触发衰减）

**Early Stopping**：

每 epoch 记录最佳测试准确率，连续 5 轮无提升自动终止训练，并保存最佳模型权重。

---

## 4. 实验结果分析

### 4.1 训练过程数据

| Epoch | Train Loss | Train Acc | Test Loss | Test Acc | 备注 |
|:-----:|:----------:|:---------:|:---------:|:--------:|:----:|
| 1 | 0.7092 | 50.22% | 0.6920 | 50.02% | ★ 随机初始化，接近随机猜测 |
| 2 | 0.6996 | 52.18% | 0.7023 | 56.32% | ★ |
| 3 | 0.6592 | 61.25% | 0.6114 | 67.04% | ★ |
| 4 | 0.5878 | 68.56% | 0.5676 | 71.63% | ★ |
| 5 | 0.5631 | 70.81% | 0.5425 | 71.74% | ★ |
| 6 | 0.5442 | 72.13% | 0.5385 | **73.97%** | ★ 最佳测试准确率 |
| 7 | 0.5327 | 73.11% | 0.5577 | 73.84% | 过拟合开始 |
| 8 | 0.5169 | 74.76% | 0.5963 | 70.16% | 过拟合加剧 |

### 4.2 结果分析

**训练趋势**：Epoch 1–6 阶段，训练损失从 0.709 持续下降至 0.544，训练准确率从 50% 升至 72%，测试准确率同步从 50% 升至 74%，模型处于正常的特征学习和泛化阶段。

**最佳表现**：Epoch 6 达到测试准确率 **73.97%**，此时训练准确率 72.13%，训练-测试差距仅 1.84 个百分点，泛化较好。

**过拟合阶段**：从 Epoch 7 开始出现明显分化——训练准确率继续爬升至 74.76%，但测试准确率从 73.97% 骤降至 70.16%，训练-测试差距扩大到 4.60 个百分点。测试损失从 0.539 升至 0.596，而训练损失仍在下降，这是典型的过拟合信号。

### 4.3 过拟合原因分析

**(1) 缺乏大规模预训练（根本原因）**

BERT 原论文在 Wikipedia（25 亿词）+ BookCorpus（8 亿词）上进行 MLM+NSP 预训练后才微调到下游任务。本模型使用 10.97M 参数的 BERT-mini 架构，直接在这 25000 条 IMDB 数据（约 700 万词）上从零开始学习，数据量差距约 **400 倍**。模型学不到通用的语言知识（语法、语义、常识），只能死记训练样本的表面模式。对比参考：

| 方案 | 数据量 | 模型规模 | IMDB 准确率 |
|------|--------|---------|:----------:|
| BERT-base 预训练 + 微调 | 33亿词 | 110M | 91–94% |
| BERT-mini 从零训练（本项目） | 700万词 | 11M | **73.97%** |

相差近 20 个百分点的主要来源是预训练知识的缺失。

**(2) 数据量不足**

25K 训练样本对 11M 参数的 Transformer 模型来说偏少。每个样本约 200–300 个 token，总 token 数约 600 万个，而模型需要从中学习 11M 个参数的取值，过参数化导致容易记忆训练数据。

**(3) 模型容量与数据规模不匹配**

11M 参数的 BERT-mini 在 IMDB 规模下仍然过大。数据增强（~27% token 扰动）和 Dropout 只能部分缓解，无法根治参数量远超有效样本数的问题。

---

## 5. 不足之处及优化方向

### 5.1 当前不足

| 问题 | 影响 |
|------|------|
| 无预训练（MLM/NSP） | 模型缺乏基础语言理解能力，是过拟合的根本原因 |
| 仅用 IMDB 数据 | 训练数据领域单一，特征学习不充分 |
| 词表仅含 30000 token | 部分低频词 OOV，分词粒度可能不够细 |
| 单一的分类任务 | 没有辅助任务（如 MLM）提供额外监督信号 |

### 5.2 优化方向

1. **扩大 Dropout 比例**：将 FFN 和 Attention 的 dropout 从 0.1 提高到 0.3
2. **增大 Weight Decay**：从 0.01 提高到 0.1

3. **在 IMDB 上做 MLM 预训练**：利用全部 50K 条（不含标签）做 Masked Language Model 预训练，让模型先学会理解电影评论的语言特点，再用训练集微调情感分类。这是最关键的提升路径
4. **使用更大的无标签文本语料**：收集更多英文电影评论数据用于 MLM 预训练

### 5.3 总结

成功从零实现了 BERT 模型的完整训练流程——包括 WordPiece 分词器训练、Transformer 编码器、自注意力机制、以及配套的归一化、正则化、学习率调度和数据增强策略。在无任何预训练权重的情况下，BERT-mini 在 IMDB 数据集上达到了 **73.97%** 的测试准确率。实验验证了 BERT 架构的可行性，同时清晰地暴露了"缺乏预训练"对模型性能的决定性影响——与微调预训练 BERT（91%+）相比有近 20 个百分点的差距，这一差距并非模型代码实现问题，而是"从零训练"这一设定本身的天然限制。
