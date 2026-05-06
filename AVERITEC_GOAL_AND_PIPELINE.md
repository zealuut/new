# AVeriTeC 目标与全流程

日期：`2026-04-28`

## 使用规则

这个文件只回答两件事：

- 我们当前到底想做成什么
- 整条方法链从输入到结果是怎么走的

维护规则：

- 这里不记具体实验结果，不和实验日志重复。
- 这里不记待做小实验，不和下一步文档重复。
- 如果主线目标或主流程发生变化，只改这个文件。

相关文档：

- 实验日志：[AVERITEC_EXPERIMENT_SUMMARY_20260422.md](/home/xyz/New%20project/AVERITEC_EXPERIMENT_SUMMARY_20260422.md)
- 下一步方向：[AVERITEC_NEXT_EXPERIMENTS.md](/home/xyz/New%20project/AVERITEC_NEXT_EXPERIMENTS.md)

## 1. 当前总目标

当前目标不是单独把一个 verifier 指标做高，也不是单独把理由生成做漂亮。

当前总目标是：

1. 用证据生成 `verdict + rationale`
2. 训练一个能判断“这个理由是否真的好”的 scorer/verifier
3. 用这个 scorer 去改进 generator 的训练或推理期选择
4. 最终让整条链路的判别结果变好，而不是只让中间模块分数变好

更具体地说，当前要验证的是下面这个命题：

`高质量理由监督 -> 更可靠的 scorer -> 更好的生成器训练或候选选择 -> 更好的最终事实核查结果`

## 2. 当前任务边界

官方 AVeriTeC 是四分类：

- `Supported`
- `Refuted`
- `Not Enough Evidence`
- `Conflicting Evidence/Cherrypicking`

但当前仓库里真正跑通并系统分析的是二分类子任务：

- `SUPPORTS`
- `REFUTES`

所以当前主线边界是：

- 先把二分类整条链路做清楚
- 再决定是否回到官方四分类

## 3. 当前默认主线

当前默认主线可以概括为：

1. 预处理数据
2. 生成结构化正负理由
3. 构建 verifier/scorer 训练集
4. 训练 verifier/scorer
5. 用 generator 生成多个候选 `verdict + rationale`
6. 用 scorer 进行训练数据筛选或测试时重排
7. 比较最终 accuracy / macro-F1 / rerank 效果

当前默认假设是：

- 简单、稳定的结构化理由生成，比复杂多阶段协议更适合作为 `7B` 主线
- scorer 的价值既可能体现在训练期过滤，也可能体现在推理期重排
- 如果某一步只提升中间分数、不能提升最终结果，就不能算主线成功

## 4. 全流程

### 4.1 数据预处理

输入：

- 原始 claim
- 原始 evidence
- gold label

输出：

- 标准化后的 `train/dev/test` JSONL
- 每条样本至少包含：
  - `id`
  - `claim`
  - `evidence_text`
  - `label`

作用：

- 把不同数据集都变成统一接口
- 让后续理由生成、verifier、generator 都能复用同一套脚本

### 4.2 理由生成

输入：

- `claim`
- `evidence_text`
- 数据集特定 prompt

输出：

- `positive_rationale`
- `negative_contradiction`
- `negative_unsupported`
  或其他等价的正负理由结构

作用：

- 为 verifier 提供“什么是好理由 / 坏理由”的监督样本
- 为后续 generator 提供可学习的目标文本

当前经验：

- 对 `7B` 来说，简单 decoupled 家族最稳
- 复杂多阶段或强结构协议容易暴露模型能力上限

### 4.3 构建 verifier/scorer 数据

输入：

- 理由生成结果

输出：

- classification 数据
- pairwise 数据

核心定义：

- 正例：`verdict 对` 且 `理由被证据支撑`
- 负例至少包括：
  - `verdict 错`
  - `verdict 对，但理由不 grounded`

作用：

- 把“理由质量”变成可训练的 scorer 目标

### 4.4 训练 verifier/scorer

输入：

- verifier classification / pair 数据

输出：

- 一个给 `(claim, evidence, verdict, rationale)` 打分的模型

作用：

- 判断某条候选理由是否值得信任
- 为 generator 训练期过滤和测试期 rerank 提供分数

### 4.5 训练 baseline generator

输入：

- 标准 generator SFT 数据，通常来自 `positive_rationale`

输出：

- baseline generator

作用：

- 提供一个稳定可复现的生成器起点
- 作为后续 filtered SFT / preference 优化的对照

### 4.6 生成候选

输入：

- baseline generator 或 filtered generator
- 测试样本

输出：

- 每条样本多个候选：
  - `predicted_verdict`
  - `rationale`

作用：

- 给 scorer 提供选择空间
- 验证“generator 本身”和“scorer 选择”谁更有贡献

### 4.7 用 scorer 介入 generator

当前有两种主要方式。

方式 A：训练期过滤

- 从多个候选里选更高质量的样本
- 用这些样本重新训练 generator

方式 B：测试期重排

- generator 先出多个候选
- scorer 在这些候选里选最终输出

当前经验：

- 训练期过滤不应该盲选 `top1`
- 至少要限制 `predicted_verdict == gold_label`
- 否则会把“写得像样但判错”的候选反灌回 generator

### 4.8 最终评估

至少看三层：

1. verifier/scorer 自身指标
   - `accuracy`
   - `AUROC`
   - `pairwise_accuracy`

2. generator 自身指标
   - 单次生成 `accuracy`
   - `macro_f1`

3. 最终链路指标
   - rerank 后的 `accuracy`
   - rerank 后的 `macro_f1`

判断标准：

- 不是某个中间模块单独变好
- 而是整条链路最终结果是否真的提升

## 5. 当前阶段要达成的最小成功标准

当前主线最小成功标准是：

1. 有一条稳定的理由生成线
2. 有一个 scorer 能稳定区分好坏理由
3. scorer 介入后，最终结果要稳定优于 baseline generator
4. 这种提升不能只出现在单一随机种子或单一小样本切分上

如果只能做到：

- verifier 很强
- 但 generator 不提升

那说明：

- scorer 学到了局部判别信号
- 但这套监督还没有真正转化成 generator 端收益

## 6. 当前阶段最关键的判断点

现在最关键不是“还能不能再改一句 prompt”，而是下面这几个判断：

1. 当前瓶颈是在理由生成，还是在 scorer 到 generator 的接口
2. 当前 `7B` 是否已经达到复杂理由协议的能力上限
3. 当前 scorer 的分数是否真的适合做 generator 训练信号
4. 当前最优使用方式到底是：
   - 训练期 filtered SFT
   - preference 优化
   - 还是测试期直接选择

## 7. 当前默认解释顺序

后面讨论项目时，默认按这个顺序解释：

1. 任务定义是什么
2. 我们现在跑的是二分类还是四分类
3. 理由是怎么生成的
4. scorer 是怎么训练的
5. scorer 是怎么介入 generator 的
6. 最终看的是 generator 本身，还是 rerank 后结果
7. 当前主瓶颈在哪一段

这样能避免把“verifier 好不好”“理由好不好”“generator 最终有没有提升”混成一件事。
