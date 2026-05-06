# AVeriTeC 实验结果总结

日期：`2026-04-22`

更新：`2026-04-27`

- 补充了 `decoupled / multi_v3` 在旧版与 grounded 监督下的 verifier ablation
- 补充了 `claim-aware evidence selection / RAG-lite`、`two-stage`、`verdict_wrong focus` 三条新理由生成线的 verifier 结果
- 补充了 `multi_v3 grounded + verdict_wrong weighted` 的 verifier 结果
- 补充了 `hybrid decoupled + verdictwrong` 完整链路结果
- 补充了 `双头 verifier`、`minimal DPO`、`N=8 inference rerank` 三条 follow-up 方向实验
- 当前最新结论是：`multi_v3 + grounded verifier` 虽然显著提升了 `multi_v3` 自身的 pairwise 排序能力，但整体仍不如之前老架构的 `decoupled` verifier；而老 `decoupled` 自身的数据质量也不足以稳定支撑后续 generator 优化

本文总结当前仓库内已经完成或正在进行的 AVeriTeC 实验结果，重点覆盖两部分：

- 理由生成阶段的多轮实验与演化
- 完整任务链路：`理由生成 -> verifier/scorer -> generator/SFT -> verifier rerank`

说明：

- 官方 AVeriTeC 是 `4` 分类任务：
  - `Supported`
  - `Refuted`
  - `Not Enough Evidence`
  - `Conflicting Evidence/Cherrypicking`
- 当前仓库里已经系统跑通的主线，仍然是 `Supported / Refuted` 二分类子任务，用于先验证“理由生成 + 打分器 + 生成器优化”这条方法链。
- FEVER 的早期结果总结见 [PROJECT_SUMMARY_20260413.md](/home/xyz/New%20project/PROJECT_SUMMARY_20260413.md)。本文聚焦 AVeriTeC。

## 1. 数据范围与当前任务定义

官方原始数据规模：

- 原始训练集：`3068`
- 原始验证集：`500`
- 总计：`3568`
- 标签分布：
  - train：`Refuted 1742 / Supported 849 / Not Enough Evidence 282 / Conflicting Evidence 195`
  - dev：`Refuted 305 / Supported 122 / Conflicting Evidence 38 / Not Enough Evidence 35`

对应文件：

- [train.json](/home/xyz/New%20project/data/averitec_raw/train.json)
- [dev.json](/home/xyz/New%20project/data/averitec_raw/dev.json)

当前二分类主实验范围：

- 小规模平衡子集：`train 500 / dev 100 / test 100`
  - [summary.json](/home/xyz/New%20project/data/processed_base_averitec_server/summary.json)
- 全量官方二分类子集：`train 2591 / dev 213 / test 214`
  - 总二分类样本数：`3018`
  - [summary.json](/home/xyz/New%20project/data/processed_base_averitec_full_binary_official/summary.json)

当前完整链路定义：

1. 预处理 AVeriTeC 到标准 JSONL
2. 生成正负理由
3. 构建 verifier 数据集
4. 训练 verifier/scorer
5. 用 scorer 过滤或重排 generator 训练数据
6. 训练 generator
7. 生成候选并用 verifier rerank

## 2. 理由生成阶段：多轮实验结果

### 2.1 早期 prompt 可运行性实验

这组实验主要验证：在 `7B API` 条件下，不同 prompt 风格能否稳定生成 AVeriTeC 理由数据。它们大多只验证“生成是否成功”和“文本是否基本可用”，没有全部进入后续 scorer/generator 链路。

| 实验 | 生成策略 | 处理结果 |
| --- | --- | --- |
| `averitec_quality_v1_api7b` | 早期质量导向 prompt | `700/700` 成功 |
| `averitec_rules_only_v2_api7b` | 规则约束 prompt | `698/700` 成功 |
| `averitec_lightfewshot_v2_api7b` | 轻 few-shot | `700/700` 成功 |
| `averitec_rules_only_v3_api7b` | 更强规则版 | `690/700` 成功 |
| `averitec_microfewshot_v3_api7b` | 微 few-shot | `700/700` 成功 |

对应文件：

- [generation_summary.json](/home/xyz/New%20project/data/processed_rationales_averitec_quality_v1_api7b/generation_summary.json)
- [generation_summary.json](/home/xyz/New%20project/data/processed_rationales_averitec_rules_only_v2_api7b/generation_summary.json)
- [generation_summary.json](/home/xyz/New%20project/data/processed_rationales_averitec_lightfewshot_v2_api7b/generation_summary.json)
- [generation_summary.json](/home/xyz/New%20project/data/processed_rationales_averitec_rules_only_v3_api7b/generation_summary.json)
- [generation_summary.json](/home/xyz/New%20project/data/processed_rationales_averitec_microfewshot_v3_api7b/generation_summary.json)

阶段结论：

- “能生成出来”不是主要问题。
- 真正的问题是生成的负理由是否足够 hard、是否 grounded、是否能稳定拉开正负对。
- 因此后续主线转向了结构化理由生成，而不是继续在单次 prompt 上微调措辞。

### 2.2 `decoupled_v1`：第一条成体系可用主线

`7B` 的 `decoupled_v1` 是第一条真正可用于后续 verifier 训练的主线。

生成结果：

- train：`491/500`
- dev：`97/100`
- test：`98/100`

对应文件：

- [generation_summary.json](/home/xyz/New%20project/data/processed_rationales_averitec_decoupled_v1_api7b/generation_summary.json)

对应 verifier 结果：

- test `accuracy = 0.8605`
- test `AUROC = 0.9233`
- test `pairwise_accuracy = 0.6480`

对应文件：

- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260418_085913_distilroberta_averitec_decoupled_v1_api7b/run_summary.json)

阶段结论：

- 这是当前 `7B` 条件下最稳定、最干净的结构化生成 baseline。
- 后续很多实验都以它为 seed 或对照。

### 2.3 `binary_generic_v1`：失败对照

这个实验尝试把任务简化为更通用的正负理由二分类构造。

生成结果：

- train：`380/500`
- dev：`75/100`
- test：`81/100`
- 负例模式几乎全部塌到 `contradiction`
  - train：`377 contradiction / 3 unsupported`

verifier 结果：

- test `accuracy = 0.5000`
- test `AUROC = 0.5884`
- test `pairwise_accuracy = 0.4321`

对应文件：

- [generation_summary.json](/home/xyz/New%20project/data/processed_rationales_averitec_binary_generic_v1_api7b/generation_summary.json)
- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260419_164549_distilroberta_averitec_binary_generic_v1_api7b/run_summary.json)

阶段结论：

- 这条线基本失败。
- 原因不是“单纯处理率低”，而是负例类型塌缩，导致 scorer 训练信号失真。

### 2.4 `contradiction_retrieval_v1`：只检索矛盾错法，效果一般

这条线在 `decoupled_v1` 基础上，引入 first-pass 检索，用相似错误去辅助构造 `negative_contradiction`。

关键生成统计：

- retrieval pool：
  - `correct = 369`
  - `wrong = 94`
- train：
  - `processed = 454`
  - `seed_fallback = 37`
- dev：
  - `processed = 94`
  - `seed_fallback = 3`
- test：
  - `processed = 95`
  - `seed_fallback = 3`

verifier 结果：

- test `accuracy = 0.7687`
- test `AUROC = 0.9202`
- test `pairwise_accuracy = 0.6429`

对应文件：

- [generation_summary.json](/home/xyz/New%20project/data/processed_rationales_averitec_contradiction_retrieval_v1_api7b/generation_summary.json)
- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260419_021822_distilroberta_averitec_contradiction_retrieval_v1_api7b/run_summary.json)

阶段结论：

- 检索并没有自动带来更强负例。
- 主要问题是：检索到的是“相似样本”，不一定是“相似错法”。

### 2.5 `decoupled_v1_v32pro`：强模型上界

这是将生成模型切到 `Pro/deepseek-ai/DeepSeek-V3.2` 的上界实验。

生成结果：

- train/dev/test 全部 `100%` 成功

verifier 结果：

- test `accuracy = 0.8900`
- test `AUROC = 0.9441`
- test `pairwise_accuracy = 0.6750`

对应文件：

- [generation_summary.json](/home/xyz/New%20project/data/processed_rationales_averitec_decoupled_v1_v32pro/generation_summary.json)
- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260419_164615_distilroberta_averitec_decoupled_v1_v32pro/run_summary.json)

阶段结论：

- 更强模型能明显改善理由质量和 verifier 指标。
- 但它不是当前论文主线，只作为“如果 7B 调到极限仍不足”的上界参考。

### 2.6 `self_error_retrieval_binary_v1`：模型自错法检索

这条线的核心思想是：

- 先做 first-pass，观察模型自然判断和自然理由
- 用模型自己在相似样本上的真实错法，去构造当前样本的负例或正例

#### 小规模平衡子集结果

first-pass：

- train：`463/500`
- dev：`97/100`
- test：`97/100`

retrieval quality：

- `total_records = 463`
- `quality_records = 226`
- `quality_correct = 180`
- `quality_wrong = 46`

self-error 真正生效的样本量：

- train：`processed = 225`, `seed_fallback = 268`
- dev：`processed = 45`, `seed_fallback = 53`
- test：`processed = 51`, `seed_fallback = 47`

verifier 结果：

- test `accuracy = 0.8112`
- test `AUROC = 0.9185`
- test `pairwise_accuracy = 0.6837`

对应文件：

- [generation_summary.json](/home/xyz/New%20project/data/averitec_firstpass_v1_api7b/generation_summary.json)
- [generation_summary.json](/home/xyz/New%20project/data/processed_rationales_averitec_self_error_retrieval_binary_v1_api7b/generation_summary.json)
- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260420_145042_distilroberta_averitec_self_error_retrieval_binary_v1_api7b/run_summary.json)

结论：

- 小规模上它的 `pairwise_accuracy` 是不错的。
- 但最大问题是高质量 wrong exemplar 太少，导致 fallback 比例太高。

#### 全量官方二分类结果

first-pass：

- train：`2352/2591`
- dev：`209/213`
- test：`201/214`

decoupled seed：

- train：`2556/2591`
- dev：`211/213`
- test：`212/214`

self-error retrieval quality：

- `total_records = 2352`
- `quality_records = 1019`
- `quality_correct = 876`
- `quality_wrong = 143`

self-error 真正生效的样本量：

- train：`processed = 1017`, `seed_fallback = 1553`
- dev：`processed = 96`, `seed_fallback = 116`
- test：`processed = 86`, `seed_fallback = 126`

verifier 结果：

- test `accuracy = 0.8184`
- test `AUROC = 0.9263`
- test `pairwise_accuracy = 0.6745`

对应文件：

- [generation_summary.json](/home/xyz/New%20project/data/averitec_firstpass_v1_api7b_full_binary_official/generation_summary.json)
- [generation_summary.json](/home/xyz/New%20project/data/processed_rationales_averitec_decoupled_v1_api7b_full_binary_official/generation_summary.json)
- [generation_summary.json](/home/xyz/New%20project/data/processed_rationales_averitec_self_error_retrieval_binary_v1_api7b_full_binary_official/generation_summary.json)
- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260421_175812_distilroberta_averitec_self_error_retrieval_binary_v1_api7b_full_binary_official/run_summary.json)

结论：

- 扩数据以后，wrong exemplar 的绝对数量确实提升了：
  - `46 -> 143`
- 但 fallback 仍然很高：
  - train 仍有 `1553/2570` 对没有真正进入 self-error retrieval 主体
- 所以这条线在 scorer 上有价值，但还没有把“理由质量问题”根本解决掉。

### 2.7 `firstpass_multi_v3`：多次自然生成扩增，已完成

这是当前最新一轮实验，核心目标是：

- 对同一条样本进行多次独立 first-pass 生成
- 只把“有效且互异”的输出计入 `K`
- 优先利用天然出现的不同判断构造正负对

最终统计：

- 总样本：`3018`
- 总保留候选：`7559`
- 至少有 `1` 条有效输出的样本：`2553`
- 拿满 `K=4` 的样本：`1273`
- `0` 条有效输出的样本：`465`
- 平均每条有效输出数：`2.5043`
- 平均每条尝试次数：`10.2445`
- 自然分歧样本：`302`
- 强天然分歧样本：`287`

按 split 拆分：

- train：
  - `2591` 条样本
  - `6497` 条候选
  - `1103` 条样本拿满 `K=4`
  - `405` 条样本 `0` 有效输出
  - `264` 条自然分歧
  - `251` 条强天然分歧
- dev：
  - `213` 条样本
  - `524` 条候选
  - `86` 条样本拿满 `K=4`
  - `28` 条样本 `0` 有效输出
  - `19` 条自然分歧
  - `18` 条强天然分歧
- test：
  - `214` 条样本
  - `538` 条候选
  - `84` 条样本拿满 `K=4`
  - `32` 条样本 `0` 有效输出
  - `19` 条自然分歧
  - `18` 条强天然分歧

候选正确性统计：

- correct candidates：`5612`
- wrong candidates：`1947`

当前主要失败原因：

- train：
  - `evidence_meta_language = 7206`
  - `verdict_sentence_too_long = 6395`
  - `sentence2_copies_fact = 2014`
  - `fact_sentence_not_single = 972`
  - `fact_sentence_too_long = 950`
- dev：
  - `evidence_meta_language = 595`
  - `verdict_sentence_too_long = 504`
  - `sentence2_copies_fact = 184`
  - `fact_sentence_not_single = 99`
  - `fact_sentence_too_long = 78`
- test：
  - `evidence_meta_language = 643`
  - `verdict_sentence_too_long = 504`
  - `sentence2_copies_fact = 186`
  - `fact_sentence_too_long = 68`
  - `fact_anchor_too_long = 66`

对应文件：

- [generation.log](/home/xyz/New%20project/data/averitec_firstpass_multi_v3_api7b_full_binary_official/generation.log)
- [train.jsonl](/home/xyz/New%20project/data/averitec_firstpass_multi_v3_api7b_full_binary_official/train.jsonl)
- [start_averitec_firstpass_multi_v3_full.sh](/home/xyz/New%20project/scripts/start_averitec_firstpass_multi_v3_full.sh)

当前判断：

- 这条线已经证明：多轮自然生成确实能产出天然分歧。
- 但从最终结果看，强天然分歧样本只占 `287 / 3018 = 9.5%`，并不高。
- 同时有 `465 / 3018 = 15.4%` 的样本在 `12` 次尝试内仍然拿不到任何有效输出。
- 所以目前主问题仍然是 `7B` 在强约束下的稳定性和解释质量，而不是单纯“多样性不够”。
- 换句话说，当前更像是“模型能力瓶颈优先于同质化问题”。

### 2.8 `multi_v3` verifier 监督 ablation：旧监督 vs grounded 监督

这一组实验只比较 verifier，不进入 generator 后续链路，目的是回答两个问题：

- `multi_v3` 旧版 accepted-only 监督到底有多强
- 把 `verdict 错` 和 `verdict 对但不 grounded` 显式拆开后，是否能把 `multi_v3` 变成比 `decoupled` 更好的 verifier 数据源

#### `decoupled` grounded ablation

先对 `decoupled_v1` 做 grounded 监督重写：

- 旧版：`positive_rationale -> 1`, `negative_contradiction -> 0`, `negative_unsupported -> 0`
- 新版：显式标记
  - `verdict_wrong`
  - `ungrounded`

结果：

- 新版 grounded verifier：
  - test `accuracy = 0.8605`
  - test `AUROC = 0.9233`
  - test `pairwise_accuracy = 0.6480`
- 与旧版 `decoupled_v1` verifier 几乎逐位相同

对应文件：

- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260426_161747_distilroberta_averitec_decoupled_v1_api7b_grounded/run_summary.json)
- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260418_085913_distilroberta_averitec_decoupled_v1_api7b/run_summary.json)
- [summary.json](/home/xyz/New%20project/data/verifier_dataset_averitec_decoupled_v1_grounded_candidate/summary.json)
- [test_pair_slices.json](/home/xyz/New%20project/outputs/verifier_runs/20260426_161747_distilroberta_averitec_decoupled_v1_api7b_grounded/test_pair_slices.json)

结论：

- 在当前单头 BCE verifier 架构下，`decoupled` 旧版其实已经等价地把这两类负例学进去了。
- 因此仅仅把监督元数据显式化，不会自动带来更强 verifier。

#### `multi_v3` 旧监督

旧版 `multi_v3` verifier 只使用 accepted candidates：

- accepted correct -> positive
- accepted wrong -> negative
- 不使用 rejected but parseable 的 ungrounded 候选

结果：

- test `accuracy = 0.7807`
- test `AUROC = 0.8878`
- test `pairwise_accuracy = 0.4792`

数据规模：

- train `6497` classification
- train `711` pairs
- test `538` classification
- test `48` pairs

对应文件：

- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260426_161846_distilroberta_averitec_firstpass_multi_v3_old_api7b_full_binary_official/run_summary.json)
- [summary.json](/home/xyz/New%20project/data/verifier_dataset_averitec_firstpass_multi_v3_old_candidate/summary.json)

结论：

- 这版 `multi_v3` 分类指标不算差，但 pairwise 很弱。
- 根因不是“accepted 候选总数不够”，而是同一样本内能形成稳定正负对的样本太少。
- 它主要学到的是“哪些文本整体像正确理由”，而不是“同一样本里正负理由如何拉开”。

#### `multi_v3` grounded 监督

新版 `multi_v3` grounded verifier 使用三类样本：

- accepted correct -> positive
- accepted wrong -> `verdict_wrong`
- rejected but parseable, 且 `predicted_label = gold`，同时 reject reason 属于可见的 ungrounded 错误：
  - `evidence_meta_language`
  - `sentence2_copies_fact`
  - `sentence2_repeats_sentence1`
  - `uncertainty_language`

结果：

- test `accuracy = 0.7114`
- test `AUROC = 0.8248`
- test `pairwise_accuracy = 0.5930`

数据规模：

- train `9638` classification
- train `7137` pairs
- test `790` classification
- test `511` pairs

负例构成：

- test `verdict_wrong = 175`
- test `ungrounded = 252`

负例切片 pairwise：

- `ungrounded` pairwise `0.6134`
- `verdict_wrong` pairwise `0.3958`

对应文件：

- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260426_203631_distilroberta_averitec_firstpass_multi_v3_grounded_api7b_full_binary_official/run_summary.json)
- [summary.json](/home/xyz/New%20project/data/verifier_dataset_averitec_firstpass_multi_v3_grounded_candidate/summary.json)

结论：

- 这版明显提升了 `multi_v3` 自身的 pairwise：
  - `0.4792 -> 0.5930`
- 说明 grounded 监督对于 `multi_v3` 是有效的。
- 但它仍然明显低于旧 `decoupled_v1` verifier 的 `0.6480`。
- 更关键的是，旧 `decoupled_v1` 虽然 verifier 更强，但完整链路里并没有稳定支撑后续 generator 优化。
- 因此当前最重要的负面结论是：
  - `multi_v3 + grounded` 还没有强到足以取代 `decoupled`
  - 老 `decoupled` 虽然当前更强，但它本身的数据质量也不足以支撑后续方法链
  - 所以这两条线目前都还不能作为“可直接推进 generator 优化”的充分理由数据方案

#### `multi_v3` grounded + `verdict_wrong` 加权

这条实验只改 verifier 训练采样，不改理由数据本身：

- 对 `verdict_wrong` 负例做更高采样权重
- 保持 `multi_v3 grounded` 数据集和单头 BCE verifier 不变

结果：

- test `accuracy = 0.7228`
- test `AUROC = 0.8369`
- test `pairwise_accuracy = 0.5812`

负例切片 pairwise：

- `ungrounded` pairwise `0.5940`
- `verdict_wrong` pairwise `0.4583`

对应文件：

- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260426_230706_distilroberta_averitec_firstpass_multi_v3_grounded_verdict_wrong_weighted_api7b_full_binary_official/run_summary.json)
- [test_pair_slices.json](/home/xyz/New%20project/outputs/verifier_runs/20260426_230706_distilroberta_averitec_firstpass_multi_v3_grounded_verdict_wrong_weighted_api7b_full_binary_official/test_pair_slices.json)

结论：

- 这条加权确实改善了 `verdict_wrong`：
  - `0.3958 -> 0.4583`
- 但总体 `pairwise` 反而下降了：
  - `0.5930 -> 0.5812`
- 所以它只证明“局部加权有用”，没有把 `multi_v3 grounded` 变成更强的整体 verifier 方案。

### 2.9 新一轮结构改法：`RAG-lite / two-stage / verdictwrong-focus`

这组实验的目标不是再微调 prompt，而是直接改理由生成机制：

- `decoupled_raglite`：先做 claim-aware evidence selection，再走 decoupled
- `two_stage_raglite`：先抽 `fact_anchor`，再分阶段写正负理由
- `decoupled_verdictwrong_focus`：专门强化 `negative_contradiction` 的 `verdict_wrong` 质量

#### 生成完成率

`decoupled_raglite`：

- train `2574/2591`
- dev `213/213`
- test `212/214`

`two_stage_raglite`：

- train `2449/2591`
- dev `203/213`
- test `201/214`

`decoupled_verdictwrong_focus`：

- train `2565/2591`
- dev `213/213`
- test `213/214`

对应文件：

- [generation_summary.json](/home/xyz/New%20project/data/processed_rationales_averitec_decoupled_raglite_v1_api7b_full_binary_official/generation_summary.json)
- [generation_summary.json](/home/xyz/New%20project/data/processed_rationales_averitec_two_stage_raglite_v1_api7b_full_binary_official/generation_summary.json)
- [generation_summary.json](/home/xyz/New%20project/data/processed_rationales_averitec_decoupled_verdictwrong_v1_api7b_full_binary_official/generation_summary.json)

结论：

- `decoupled_raglite` 和 `decoupled_verdictwrong_focus` 的完成率都很高，说明它们至少在生成稳定性上可进入后续 verifier。
- `two_stage_raglite` 明显更差，主要问题是第一步 `anchor_extraction` 经常截断或不按 schema 输出。

#### 对应 verifier 结果

`decoupled_raglite`：

- test `accuracy = 0.8601`
- test `AUROC = 0.9177`
- test `pairwise_accuracy = 0.6321`
- `ungrounded` pairwise `0.5943`
- `verdict_wrong` pairwise `0.6698`

对应文件：

- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260427_201821_distilroberta_averitec_decoupled_raglite_v1_api7b_full_binary_official_grounded/run_summary.json)
- [test_pair_slices.json](/home/xyz/New%20project/outputs/verifier_runs/20260427_201821_distilroberta_averitec_decoupled_raglite_v1_api7b_full_binary_official_grounded/test_pair_slices.json)

`two_stage_raglite`：

- test `accuracy = 0.8259`
- test `AUROC = 0.8854`
- test `pairwise_accuracy = 0.5995`
- `ungrounded` pairwise `0.5124`
- `verdict_wrong` pairwise `0.6866`

对应文件：

- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260427_202030_distilroberta_averitec_two_stage_raglite_v1_api7b_full_binary_official_grounded/run_summary.json)
- [test_pair_slices.json](/home/xyz/New%20project/outputs/verifier_runs/20260427_202030_distilroberta_averitec_two_stage_raglite_v1_api7b_full_binary_official_grounded/test_pair_slices.json)

`decoupled_verdictwrong_focus`：

- test `accuracy = 0.8623`
- test `AUROC = 0.9224`
- test `pairwise_accuracy = 0.6479`
- `ungrounded` pairwise `0.6009`
- `verdict_wrong` pairwise `0.6948`

对应文件：

- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260427_202236_distilroberta_averitec_decoupled_verdictwrong_v1_api7b_full_binary_official_grounded/run_summary.json)
- [test_pair_slices.json](/home/xyz/New%20project/outputs/verifier_runs/20260427_202236_distilroberta_averitec_decoupled_verdictwrong_v1_api7b_full_binary_official_grounded/test_pair_slices.json)

和旧 `decoupled_v1 grounded` 对比：

- 旧 `decoupled_v1` 总 `pairwise = 0.6480`
- 旧 `contradiction/verdict_wrong = 0.6837`
- 旧 `unsupported/ungrounded = 0.6122`

结论：

- `decoupled_verdictwrong_focus` 是这轮里最强的一条，整体 `pairwise = 0.6479`，几乎与旧 `decoupled_v1` 持平。
- 它的 `verdict_wrong` 切片略高于旧 `decoupled`：
  - `0.6948` vs `0.6837`
- 但 `ungrounded` 仍略低于旧 `decoupled`：
  - `0.6009` vs `0.6122`
- `decoupled_raglite` 有一定价值，但还没有超过旧 `decoupled`。
- `two_stage_raglite` 说明：在当前 `7B` 条件下，anchor-first 两阶段协议的结构成本已经超过了它带来的收益。

### 2.10 follow-up 方向实验：hybrid / 双头 / DPO / `N=8` rerank

这组实验不再继续扩 prompt，而是沿着当前最强的几条链路直接往后推。

#### `hybrid decoupled + verdictwrong`

混合策略：

- `positive_rationale`：来自 `decoupled_v1`
- `negative_unsupported`：来自 `decoupled_v1`
- `negative_contradiction`：优先替换为 `decoupled_verdictwrong_focus`

替换覆盖率：

- train：`2537 / 2556`
- dev：`211 / 211`
- test：`211 / 212`

对应文件：

- [summary.json](/home/xyz/New%20project/data/processed_rationales_averitec_hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official/summary.json)

对应 grounded verifier：

- test `accuracy = 0.8601`
- test `AUROC = 0.9171`
- test `pairwise_accuracy = 0.6392`
- `ungrounded = 0.5943`
- `verdict_wrong = 0.6840`

对应文件：

- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260427_204014_distilroberta_averitec_hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official_grounded/run_summary.json)
- [test_pair_slices.json](/home/xyz/New%20project/outputs/verifier_runs/20260427_204014_distilroberta_averitec_hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official_grounded/test_pair_slices.json)

结论：

- 这条线在 verifier 上没有超过 `decoupled_verdictwrong_focus`。
- 它更多像是“修复自身 baseline”的局部混合，而不是新的最优理由数据线。

#### 双头 verifier

做法：

- head 1 预测 `verdict_correct`
- head 2 预测 `grounded`
- 最终质量分数使用 `sigmoid(verdict) * sigmoid(grounded)`

数据：

- 使用 [summary.json](/home/xyz/New%20project/data/verifier_dataset_averitec_decoupled_verdictwrong_v1_grounded_candidate/summary.json)

结果：

- test `accuracy = 0.8607`
- test `AUROC = 0.9225`
- test `pairwise_accuracy = 0.6479`
- `ungrounded = 0.6009`
- `verdict_wrong = 0.6948`

对应文件：

- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260427_210821_distilroberta_averitec_decoupled_verdictwrong_v1_multitask_grounded/run_summary.json)
- [test_pair_slices.json](/home/xyz/New%20project/outputs/verifier_runs/20260427_210821_distilroberta_averitec_decoupled_verdictwrong_v1_multitask_grounded/test_pair_slices.json)

结论：

- 双头版和单头 `decoupled_verdictwrong_focus` 在总 `pairwise` 和两类负例切片上完全相同。
- 这说明当前主瓶颈不是 verifier 头结构，而仍然是理由数据本身。

#### minimal DPO

做法：

- 使用最强单头 verifier `decoupled_verdictwrong_focus` 打分
- 用当前 hybrid base generator 的 candidates 构造 `chosen / rejected`
- 约束：
  - `require_chosen_correct = true`
  - `min_score_margin = 0.05`

pair 数量：

- train `127`
- dev `11`

对应文件：

- [summary.json](/home/xyz/New%20project/data/generator_dpo/averitec_hybrid_decoupled_verdictwrong_top_bottom/summary.json)

结果：

- DPO 单次生成 test `accuracy = 0.7170`
- DPO rerank test `accuracy = 0.7123`

对应文件：

- [run_summary.json](/home/xyz/New%20project/outputs/generator_runs/20260427_211625_flan_t5_small_averitec_hybrid_dpo_top_bottom/run_summary.json)
- [comparison.json](/home/xyz/New%20project/outputs/averitec_eval/hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official_dpo/dpo_rerank/comparison.json)

结论：

- 当前 DPO 数据太稀，导致：
  - generator 本身完全没提升
  - rerank 也低于 `hybrid filtered = 0.7170`
- 这版 minimal DPO 可以直接记为负面结果。

#### `N=8` 多候选推理期 rerank

做法：

- 仍使用当前 hybrid base generator
- scorer 使用 `decoupled_verdictwrong_focus`
- 在 test 上生成 `8` 个候选
- 比较：
  - `first_candidate`
  - `random_candidate`
  - `verifier_rerank`

结果：

- `first_candidate_n8 = 0.7264`
- `random_candidate_n8` 三次分别：
  - `0.6981`
  - `0.7075`
  - `0.7028`
  - 平均 `0.7028`
- `verifier_rerank_n8 = 0.7217`

对应文件：

- [comparison.json](/home/xyz/New%20project/outputs/averitec_eval/hybrid_base_n8_verdictwrong_rerank_sweep/comparison/comparison.json)

结论：

- `verifier_rerank` 明显优于随机选候选。
- 但它没有超过 `first_candidate_n8`。
- 所以当前 scorer 还不足以稳定证明“多候选推理期选择器”这条线已经成立。

## 3. 完整链路实验：verifier -> generator -> rerank

### 3.1 `decoupled_v1_api7b` 完整链路

verifier：

- test `accuracy = 0.8605`
- test `AUROC = 0.9233`
- test `pairwise_accuracy = 0.6480`

generator：

- baseline test `accuracy = 0.5306`, `macro_f1 = 0.4121`
- filtered SFT test `accuracy = 0.4898`, `macro_f1 = 0.3288`

rerank：

- baseline rerank `accuracy = 0.5306`
- filtered rerank `accuracy = 0.5204`

对应文件：

- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260418_085913_distilroberta_averitec_decoupled_v1_api7b/run_summary.json)
- [run_summary.json](/home/xyz/New%20project/outputs/generator_runs/20260418_085948_flan_t5_small_averitec_base_decoupled_v1_api7b/run_summary.json)
- [run_summary.json](/home/xyz/New%20project/outputs/generator_runs/20260418_090417_flan_t5_small_averitec_filtered_top1_decoupled_v1_api7b/run_summary.json)
- [comparison.json](/home/xyz/New%20project/outputs/averitec_eval/decoupled_v1_api7b/comparison/comparison.json)

结论：

- 这条线的 scorer 是有效的。
- 但用 scorer 过滤出来的数据去做 SFT，没有带来 generator 端提升，反而退化。

### 3.2 `decoupled_v1_v32pro` 完整链路

verifier：

- test `accuracy = 0.8900`
- test `AUROC = 0.9441`
- test `pairwise_accuracy = 0.6750`

generator：

- baseline test `accuracy = 0.6600`, `macro_f1 = 0.6264`
- filtered SFT test `accuracy = 0.5000`, `macro_f1 = 0.3333`

rerank：

- baseline rerank `accuracy = 0.5600`
- filtered rerank `accuracy = 0.5800`

对应文件：

- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260420_125732_distilroberta_averitec_decoupled_v1_v32pro_full/run_summary.json)
- [run_summary.json](/home/xyz/New%20project/outputs/generator_runs/20260420_125808_flan_t5_small_averitec_base_decoupled_v1_v32pro/run_summary.json)
- [run_summary.json](/home/xyz/New%20project/outputs/generator_runs/20260420_130237_flan_t5_small_averitec_filtered_top1_decoupled_v1_v32pro/run_summary.json)
- [comparison.json](/home/xyz/New%20project/outputs/averitec_eval/decoupled_v1_v32pro_full/comparison/comparison.json)

结论：

- 强模型确实让理由更强，verifier 更强。
- 但 filtered SFT 仍然没有稳定提升 generator，说明问题不只在“生成模型不够强”，还在训练对质量和监督形式。

### 3.3 `self_error_retrieval_binary_v1_api7b_full_binary_official` 完整链路

verifier：

- test `accuracy = 0.8184`
- test `AUROC = 0.9263`
- test `pairwise_accuracy = 0.6745`

generator：

- baseline test `accuracy = 0.7170`, `macro_f1 = 0.4176`
- filtered SFT test `accuracy = 0.7170`, `macro_f1 = 0.4176`

rerank：

- baseline rerank `accuracy = 0.7075`
- filtered rerank `accuracy = 0.7170`

对应文件：

- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260421_175812_distilroberta_averitec_self_error_retrieval_binary_v1_api7b_full_binary_official/run_summary.json)
- [run_summary.json](/home/xyz/New%20project/outputs/generator_runs/20260421_184419_flan_t5_small_averitec_base_self_error_retrieval_binary_v1_api7b_full_binary_official/run_summary.json)
- [run_summary.json](/home/xyz/New%20project/outputs/generator_runs/20260421_190029_flan_t5_small_averitec_filtered_top1_self_error_retrieval_binary_v1_api7b_full_binary_official/run_summary.json)
- [comparison.json](/home/xyz/New%20project/outputs/averitec_eval/self_error_retrieval_binary_v1_api7b_full_binary_official/comparison/comparison.json)

结论：

- 这条线是当前“全量二分类 + 完整链路”里最有代表性的一条。
- filtered SFT 本身没有把 generator 拉开。
- 但 verifier rerank 仍然带来了小幅提升：
  - `0.7075 -> 0.7170`

### 3.4 `hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official` 完整链路

verifier：

- test `accuracy = 0.8601`
- test `AUROC = 0.9171`
- test `pairwise_accuracy = 0.6392`

generator：

- baseline test `accuracy = 0.7170`, `macro_f1 = 0.4176`
- filtered SFT test `accuracy = 0.7170`, `macro_f1 = 0.4176`

rerank：

- baseline rerank `accuracy = 0.6981`
- filtered rerank `accuracy = 0.7170`

对应文件：

- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260427_204014_distilroberta_averitec_hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official_grounded/run_summary.json)
- [run_summary.json](/home/xyz/New%20project/outputs/generator_runs/20260427_204219_flan_t5_small_averitec_base_hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official/run_summary.json)
- [run_summary.json](/home/xyz/New%20project/outputs/generator_runs/20260427_205813_flan_t5_small_averitec_filtered_top1_hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official/run_summary.json)
- [comparison.json](/home/xyz/New%20project/outputs/averitec_eval/hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official/comparison/comparison.json)

结论：

- 这条混合线只能把自己的 baseline rerank 修回到 `0.7170`。
- 它没有提升 generator 本身，也没有超过当前最好 full-chain。

## 4. 当前最重要的实验结论

### 4.1 关于理由生成

- 早期 prompt 微调能解决“是否能生成”问题，但解决不了“是否能构成强监督”问题。
- `decoupled_v1` 是当前 `7B` 条件下最稳定的结构化 baseline。
- `binary_generic_v1` 是明确失败对照，说明过度泛化的负例设计会直接破坏 verifier。
- `contradiction_retrieval_v1` 没有显著优于 decoupled，说明“相似样本检索”不等于“相似错法检索”。
- `self_error_retrieval_binary_v1` 方向是对的，但始终受制于：
  - first-pass 高质量 wrong exemplar 太少
  - fallback 比例高
  - 负例经常没有真正翻转关键事实
- `firstpass_multi_v3` 当前证明：多次自然生成可以挖出天然分歧，但在 `7B` 上，能力瓶颈比同质化更先暴露。
- `claim-aware evidence selection / RAG-lite` 作为轻量结构改法是有效的，但当前只带来了局部改善，没有形成压倒性提升。
- `two_stage_raglite` 暴露出 7B 在更复杂结构协议下的稳定性瓶颈，尤其是 `anchor_extraction` 阶段。
- `decoupled_verdictwrong_focus` 是目前新一轮结构改法里最值得保留的一条，因为它几乎追平了旧 `decoupled` verifier。

### 4.2 关于 verifier/scorer

- scorer 在 AVeriTeC 二分类子任务上总体是可用的。
- 当前比较强的 scorer 结果有两类：
  - `decoupled_v1_v32pro`：高 `accuracy / AUROC`
  - `self_error_retrieval_binary_v1_api7b`：较强 `pairwise_accuracy`
- 说明 scorer 本身不是完全无效，当前主要瓶颈还是训练进来的理由质量。
- `multi_v3 + grounded verifier` 证明了：只要把 `ungrounded` 负例显式补进来，`multi_v3` 的 pairwise 会明显提升。
- 但它仍不如旧 `decoupled_v1` verifier：
  - `multi_v3_grounded pairwise = 0.5930`
  - `decoupled_v1 pairwise = 0.6480`
- 这意味着当前 `multi_v3` 数据虽然更贴近“自然生成”，但还没有形成比 `decoupled` 更强的 scorer 训练信号。
- 对 `multi_v3 grounded` 做 `verdict_wrong` 加权，只带来了局部修复：
  - `verdict_wrong pairwise 0.3958 -> 0.4583`
  - 但总 `pairwise 0.5930 -> 0.5812`
- 这说明 verifier 采样加权本身不是主解，核心问题仍然在理由数据。
- 新生成线里，`decoupled_verdictwrong_focus` 的 verifier 结果最好：
  - `pairwise = 0.6479`
  - 基本追平旧 `decoupled_v1 = 0.6480`
- 但截至目前，它仍然只是“追平 baseline”，还没有明确超过旧 `decoupled`。
- 双头 verifier 在 `decoupled_verdictwrong_focus grounded` 上没有带来任何提升：
  - 总 `pairwise` 不变
  - `ungrounded / verdict_wrong` 切片也不变
- 这说明 verifier 头结构本身暂时不是主瓶颈。

### 4.3 关于完整链路

- 截至目前，filtered SFT 还没有在 AVeriTeC 上稳定复现 FEVER 里的正向收益。
- 即使 verifier/scorer 本身有效，也没有自动转化成 generator 端收益。
- 当前最稳定的增益，仍然主要出现在 `verifier rerank`，而不是 `filtered SFT`。
- 旧 `decoupled_v1` 虽然仍是当前最强的 `7B` 结构化 verifier baseline，但它也没有支撑出稳定的后续 generator 提升。
- 因此当前项目上的一个关键判断是：
  - “比 `multi_v3` 更强”不等于“已经足够支撑后续”
  - 老 `decoupled` 仍是更强 baseline，但它本身的数据质量和后续收益都还不够
- `hybrid decoupled + verdictwrong` 说明：
  - 局部替换 `negative_contradiction` 可以修 baseline rerank
  - 但仍然没有把完整链路推到更高上界
- minimal DPO 在当前数据筛选条件下失败：
  - pair 数量太少
  - generator 本身不提升
  - rerank 也没有超过 filtered SFT
- `N=8` inference rerank 的结果也不支持“当前 scorer 已经足够强到稳定做推理期选择器”：
  - 它优于随机
  - 但还输给 `first_candidate_n8`

### 4.4 `filtered SFT` 选样逻辑修正

本轮修正：

- `build_filtered_generator_dataset.py` 不再默认按 verifier 分数盲选 `top1`。
- 新逻辑增加了：
  - `gold_consistent` 选择模式：只允许 `predicted_verdict == gold_label` 的候选进入 filtered SFT
  - 过滤 `parsed_ok = false` 的坏候选
  - 可选 `score / margin` 约束
  - 可选 `append_base_record_for_selected`，把 baseline 正例和高置信 filtered 记录混合输出

#### SciFact：修正后有效

- mixed filtered 数据：[summary.json](/home/xyz/New%20project/data/generator_sft/scifact_binary_v1_filtered_goldmix_v1/summary.json)
  - train `501` 个源样本里，`462` 个样本有 gold-consistent 候选，`39` 个直接 fallback
  - 最终 train 规模 `963`
- 新 filtered generator：[run_summary.json](/home/xyz/New%20project/outputs/generator_runs/flan_t5_small_scifact_binary_v1_filtered_goldmix_v1_offline/run_summary.json)
  - test `accuracy = 0.5851`
  - 与 baseline generator 持平，没有提升单次生成
- rerank 对比：[comparison.json](/home/xyz/New%20project/outputs/cross_dataset_eval/scifact_binary_v1_goldmix_fix/comparison/comparison.json)
  - baseline rerank `0.5638`
  - gold-consistent mixed filtered rerank `0.6489`

结论：

- SciFact 上，问题确实有一部分来自原来的 filtered builder 会把 `verdict 错但分高` 的候选送回 generator 训练。
- 修掉这点以后，rerank 明显恢复。
- 但单次 generator 准确率没有提升，说明“选样接口修正”解决的是污染问题，不等于已经解决 generator 优化本身。

#### AVeriTeC：修正后只追平，不突破

- mixed filtered 数据：[summary.json](/home/xyz/New%20project/data/generator_sft/averitec_hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official_filtered_goldmix_v1/summary.json)
  - train `2556` 个源样本里，`2152` 个样本有 gold-consistent 候选，`404` 个直接 fallback
  - 最终 train 规模 `4708`
- 新 filtered generator：[run_summary.json](/home/xyz/New%20project/outputs/generator_runs/flan_t5_small_averitec_filtered_top1_hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official_goldmix_v1/run_summary.json)
  - test `accuracy = 0.7170`
  - 与旧 filtered generator 一致
- rerank 对比：[comparison.json](/home/xyz/New%20project/outputs/averitec_eval/hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official_goldmix_fix/comparison/comparison.json)
  - baseline rerank `0.6981`
  - gold-consistent mixed filtered rerank `0.7170`

结论：

- AVeriTeC 上，这次修正没有带来比旧 filtered 线更高的最终 accuracy。
- 它说明 builder 的确应该改，但这不是当前 AVeriTeC 主线的决定性瓶颈。
- 对当前主线而言，修正后的 filtered SFT 最多只是“避免明显错误的训练污染”，还没有把 full-chain 推到新上界。
- 进一步检查后发现，当前这条线最好的 inference 结果其实不是 verifier rerank，而是直接取 filtered generator 的 `first_candidate`：
  - [comparison.json](/home/xyz/New%20project/outputs/averitec_eval/hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official_goldmix_fix/with_first_candidate_comparison/comparison.json)
  - `first_candidate = 0.7264`
  - `verifier_rerank = 0.7170`
  - `baseline_rerank = 0.6981`
- 这说明在当前 AVeriTeC 主线上，scorer 不但没有继续提升最终选择，反而在最好的 filtered generator 上轻微伤害了最终效果。

## 5. 当前最稳妥的项目叙事

截至 `2026-04-27`，最稳妥的结论是：

1. AVeriTeC 官方任务是四分类，但当前仓库里已经完整验证的是二分类子任务。
2. 在二分类子任务上，理由质量确实可以被 scorer 学到。
3. 但“更强 scorer”并不自动意味着“更强 generator 优化”。
4. 当前主要瓶颈仍然在理由数据质量，而不是打分器结构本身。
5. 对 `7B` 来说，单次或多次生成的主要问题是：
   - grounded 不稳定
   - 负例翻转不彻底
   - 天然高质量 wrong exemplar 稀缺
6. 如果后续继续推进，最关键的问题不是再加更多表面 prompt，而是：
   - 提高理由质量
   - 提高天然或高质量负例比例
   - 明确更适合 generator 优化的监督形式
7. 截至目前，必须明确记入实验日志的一点是：
   - `multi_v3 + grounded verifier` 虽然优于 `multi_v3 + 旧监督`
   - 但仍不如之前老架构的 `decoupled` verifier
   - 而老 `decoupled` 自身的数据质量和完整链路收益又都不足以支持后续优化
   - 所以当前没有一条理由数据线已经同时满足“verifier 足够强”和“可稳定支撑后续优化”
8. 新一轮结构改法的阶段性结论是：
   - `claim-aware evidence selection / RAG-lite` 值得保留，但单独使用还不够
   - `two-stage` 在当前 `7B` 上不稳，暂时不值得继续扩
   - `decoupled_verdictwrong_focus` 是目前最好的新生成线，但也只是追平旧 `decoupled`，还没有形成明确突破
9. follow-up 方向实验的阶段性结论是：
   - `hybrid decoupled + verdictwrong` 只能追平当前最好 full-chain，不能突破
   - 双头 verifier 不提升，说明当前主瓶颈还不是 scorer 头结构
   - minimal DPO 在当前 pair 数量下不起作用
   - `N=8` verifier rerank 虽然高于随机，但还没有稳定超过单次首候选
10. 因此如果继续推进，最有必要保留的只剩：
   - `decoupled_verdictwrong_focus` 这条理由生成线
   - `V3.2` 作为能力上界验证

## 6. 当前状态结论

## 6. 跨数据集补充：SciFact

这轮 SciFact 的目的不是替代 AVeriTeC 主线，而是验证：

- 当前问题是不是主要来自 AVeriTeC 的 `QA-style evidence`
- 如果换成更干净的句子级证据，`理由 -> scorer -> generator` 这条链是否会自然变顺

### 6.1 数据范围

- train `505`
- dev `94`
- test `94`

对应文件：

- [summary.json](/home/xyz/New%20project/data/processed_base_scifact_binary_v1/summary.json)

### 6.2 理由生成

- train `501/505`
- dev `94/94`
- test `94/94`

对应文件：

- [generation_summary.json](/home/xyz/New%20project/data/processed_rationales_scifact_binary_v1_api7b/generation_summary.json)

### 6.3 verifier

- test `accuracy = 0.6915`
- test `AUROC = 0.8573`
- test `pairwise_accuracy = 0.6489`

对应文件：

- [run_summary.json](/home/xyz/New%20project/outputs/verifier_runs/20260428_003157_distilroberta_scifact_binary_v1/run_summary.json)

阶段结论：

- verifier 本身并不弱，`pairwise` 已经接近当前一些 AVeriTeC decoupled 线。
- 这说明换成更干净的句子级证据以后，scorer 依然能学到理由质量信号。

### 6.4 generator 与 rerank

baseline generator：

- test `accuracy = 0.5851`
- [run_summary.json](/home/xyz/New%20project/outputs/generator_runs/flan_t5_small_scifact_binary_v1_base/run_summary.json)

旧 filtered generator：

- test `accuracy = 0.3511`
- [run_summary.json](/home/xyz/New%20project/outputs/generator_runs/flan_t5_small_scifact_binary_v1_filtered_top1/run_summary.json)

旧 rerank 对比：

- baseline rerank `0.5638`
- filtered rerank `0.4787`
- [comparison.json](/home/xyz/New%20project/outputs/cross_dataset_eval/scifact_binary_v1/comparison/comparison.json)

阶段结论：

- 这轮直接暴露出旧版 `filtered builder` 的问题：
  - 它会把 `verdict 错但 scorer 分高` 的候选送回 generator 训练
  - 最终导致 filtered SFT 明显退化

### 6.5 builder 修正后

修正内容：

- 只允许 `predicted_verdict == gold_label` 的候选进入 filtered SFT
- 混入 baseline 正例，避免全量替换

修正后的 mixed filtered 数据：

- `501` 个源样本里，`462` 个有 gold-consistent 候选，`39` 个 fallback
- 最终 train 规模 `963`
- [summary.json](/home/xyz/New%20project/data/generator_sft/scifact_binary_v1_filtered_goldmix_v1/summary.json)

修正后的 filtered generator：

- test `accuracy = 0.5851`
- 与 baseline 持平
- [run_summary.json](/home/xyz/New%20project/outputs/generator_runs/flan_t5_small_scifact_binary_v1_filtered_goldmix_v1_offline/run_summary.json)

修正后的 rerank：

- baseline rerank `0.5638`
- gold-consistent mixed filtered rerank `0.6489`
- [comparison.json](/home/xyz/New%20project/outputs/cross_dataset_eval/scifact_binary_v1_goldmix_fix/comparison/comparison.json)

阶段结论：

- SciFact 上，`filtered builder` 确实是一个真实 bug。
- 修掉以后，rerank 明显恢复。
- 但 generator 自身 accuracy 没继续上升，说明这一步解决的是训练污染，不等于 generator 优化本身已经跑通。

### 6.6 对主线的意义

SciFact 给出的关键信号是：

- 当前问题不只来自 AVeriTeC 的 `QA-style evidence`
- 即使换成更干净的句子级证据，verifier 仍然可以学到信号，但 generator 优化仍然不自动成立
- 因此主瓶颈已经不能简单归因为“证据类型太复杂”

补充说明：

- `CFEVER` 和 `CHEF` 当轮没有跑成，主要卡在原始数据下载链路，不计入有效对比结果

## 7. 当前状态结论

已完成：

- 小规模二分类 AVeriTeC 主线
- 全量官方二分类主线
- 多种理由生成策略对比
- verifier 训练与评估
- generator baseline / filtered SFT
- verifier rerank

最近完成：

- `firstpass_multi_v3` 多次自然生成扩增实验
- `hybrid decoupled + verdictwrong` 完整链路
- `双头 verifier`
- `minimal DPO`
- `N=8` inference rerank 对比
- `gold-consistent + mixed filtered SFT` 选样修正

尚未完整完成：

- 官方四分类 end-to-end 主线
- 基于高质量多轮自然生成结果的后续 scorer / generator 训练

### 7.1 V3.2 上界验证

这是当前 AVeriTeC 二分类主线的更强模型上界实验，生成模型切到 `Pro/deepseek-ai/DeepSeek-V3.2`，其余流程保持和 `hybrid decoupled + verdictwrong` 一致。

最终结果：

- verifier test `accuracy = 0.8614`
- verifier test `AUROC = 0.9324`
- verifier test `pairwise_accuracy = 0.6472`
- baseline generator test `accuracy = 0.7150`
- filtered generator test `accuracy = 0.7336`
- baseline rerank `0.7290`
- filtered rerank `0.7336`
- `first_candidate = 0.7617`

阶段结论：

- `V3.2` 确实比 7B 更干净，理由生成的格式稳定性、锚点质量和整体完成率都更好。
- 但它没有让 scorer / rerank 形成决定性突破；当前最好的选择反而仍然是 `first_candidate`。
- 这说明在 AVeriTeC 上，`generator 质量 -> verifier rerank` 之间仍然存在明显损耗，瓶颈已经不只是生成模型能力。
