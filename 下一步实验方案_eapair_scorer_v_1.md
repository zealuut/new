# 下一步实验方案：Evidence-Attributed Pairwise Scorer v1

## 0. 一句话结论

下一步不要先继续堆生成器、DPO 或多智能体。最适合当前项目状态的实验是：

**先做一个“证据归因 + 同题 pairwise 比较”的新版 scorer，用它替换当前单分数 verifier，再只通过 rerank 验证它是否真正优于现有 scorer、first candidate、NLI/overlap baseline。**

这个实验的目标不是马上证明 generator 能被训好，而是先回答一个更关键的问题：

**我们能不能训练出一个真正会判断“这条理由是否由正确证据支撑，并且是否比同题其他候选更可信”的 scorer？**

如果这个 scorer 不能稳定超过当前 scorer，就不应该继续做 filtered SFT / DPO / RL。  
如果这个 scorer 能稳定超过当前 scorer，再把它接到 generator 优化才有意义。

---

## 1. 为什么现在应该做这个实验

当前结果已经暴露出三个事实：

1. **Scorer 有信号，但不够适合最终选择。**  
   AVeriTeC 和 SciFact 上，verifier 都能学到一定 pairwise 信号；但在 AVeriTeC 上，verifier rerank 有时低于 first candidate，说明当前 scorer 的分数和最终 verdict accuracy 没有完全对齐。

2. **Filtered SFT 的接口已经修过，但 generator 仍没有稳定提升。**  
   `gold-consistent + mixed filtered SFT` 修掉了“verdict 错但 scorer 高分”污染训练集的问题。SciFact 上 rerank 明显恢复，AVeriTeC 上也避免退化，但 generator 自身没有超过 baseline。

3. **SciFact 说明问题不只是 AVeriTeC 数据集。**  
   即使在更干净的句子级证据上，scorer 仍有用，但 generator 优化仍不自动成立。因此主瓶颈更像是 scorer 的选择目标和 generator 训练目标没有对齐。

所以，下一步应该把研究问题从：

> scorer 能不能直接训好 generator？

暂时收缩成：

> scorer 能不能可靠选出同一 claim 下最可信的 label+rationale 候选？

---

## 2. 主实验名称

建议命名为：

**EAPair-Scorer v1**

全称：

**Evidence-Attributed Pairwise Rationale Scorer**

中文：

**证据归因增强的同题对比式理由打分器**

核心改动：

1. 不再只输入 `claim + evidence + verdict + rationale` 输出一个标量分数。
2. 先显式建模 rationale 和 evidence 的对应关系。
3. 再训练同一个 claim 下的候选两两比较。
4. 最终用 pairwise tournament 或加权分数做 rerank。

---

## 3. 目标与成功标准

### 3.1 目标

训练一个新的 scorer，使它在 AVeriTeC 和 SciFact 上都能更稳定地完成：

```text
给定 claim、evidence、多个候选 verdict+rationale，选出最终最可信的候选。
```

### 3.2 最小成功标准

至少满足以下两个条件：

1. **SciFact 上**：EAPair-Scorer rerank 高于当前 verifier rerank，并高于 NLI / overlap / verdict-only baseline。
2. **AVeriTeC 上**：EAPair-Scorer rerank 至少要超过当前 verifier rerank，并尽量接近或超过 first candidate。

### 3.3 强成功标准

满足以下任一条件即可作为后续 generator 优化的前置成功：

1. EAPair-Scorer 在两个数据集上都稳定超过当前 verifier rerank。
2. 在 AVeriTeC 上超过 first candidate。
3. 在 oracle rerank gap 存在的样本上，明显缩小 verifier 与 oracle 的差距。
4. 显著降低 `right label, wrong reason` 比例。

---

## 4. 数据来源

不新开复杂生成线，优先复用现有数据。

### 4.1 AVeriTeC

使用现有最强或最有代表性的候选来源：

1. `hybrid_decoupled_verdictwrong_v1_api7b_full_binary_official`
2. `goldmix_fix` 后的 filtered generator 候选
3. `N=8` 推理期候选
4. 现有 verifier 数据集中的：
   - positive rationale
   - verdict_wrong negative
   - ungrounded negative

### 4.2 SciFact

使用：

1. `processed_rationales_scifact_binary_v1_api7b`
2. baseline generator candidates
3. gold-consistent mixed filtered candidates
4. gold evidence sentence / abstract sentence 信息

SciFact 是这个实验的控制集，因为证据更干净，适合验证 scorer 是否真的利用 evidence attribution。

---

## 5. 数据构造

### 5.1 Candidate 统一格式

每个候选统一保存为：

```json
{
  "id": "sample_id",
  "claim": "...",
  "evidence": ["e1", "e2", "e3"],
  "gold_label": "SUPPORTS/REFUTES",
  "predicted_label": "SUPPORTS/REFUTES",
  "rationale": "...",
  "source": "generator/verifier_dataset/negative_constructed",
  "parsed_ok": true,
  "is_verdict_correct": true,
  "is_grounded": true,
  "negative_type": "positive/verdict_wrong/ungrounded/shuffled/wrong_evidence/overclaim"
}
```

### 5.2 负例类型

不要只保留 `negative_contradiction` 和 `negative_unsupported`，要构造成下面几类：

#### A. verdict_wrong

`predicted_label != gold_label`。

作用：让 scorer 学会优先保证结论正确。

#### B. ungrounded

`predicted_label == gold_label`，但 rationale 不被 evidence 支撑。

作用：防止“标签对但理由乱写”。

#### C. shuffled_rationale

把同一 split 内其他样本的 rationale 随机替换过来，保持当前 claim/evidence/verdict 不变。

作用：检查 scorer 是否真的看 rationale-grounding。

#### D. wrong_evidence

保留 claim 和 verdict，把 evidence 换成相关但不支持该 rationale 的 evidence。

SciFact 上可以用非 gold evidence sentence；AVeriTeC 上可以用同样 claim 下低相关 QA 或其他样本相似 evidence。

作用：让 scorer 学会 evidence attribution。

#### E. overclaim / partial_support

rationale 中包含 evidence 没有支持的更强结论。

可先用规则和 LLM 批量生成，数量不必很大。

作用：解决“看似合理但推过头”的理由。

---

## 6. Evidence Attribution 子任务

### 6.1 任务定义

给定：

```text
claim + evidence sentences + rationale
```

预测：

```text
哪些 evidence sentence 支撑该 rationale？
```

### 6.2 SciFact 实现

SciFact 优先用 gold evidence sentence。训练目标可以是：

```text
supporting_sentence_index
```

或者二分类：

```text
evidence_i 是否支持 rationale
```

### 6.3 AVeriTeC 实现

AVeriTeC 没有同样干净的句子级 rationale 标注，所以先用弱监督：

1. 把 QA evidence 拆成 evidence snippets。
2. 用 BM25 / embedding / lexical overlap 找 top-k。
3. 如果 rationale 和某条 evidence snippet 高重合，标为 weak positive。
4. 随机低相关 snippet 标为 negative。

这一步不追求完美标注，只是让 scorer 不再完全黑盒地吃全部 evidence。

---

## 7. 模型结构

### 7.1 Backbone

第一版建议继续使用轻量 cross-encoder，避免工程量失控：

```text
microsoft/deberta-v3-base
```

如果资源有限，可以继续用 DistilRoBERTa 复现一版；但正式实验建议换 DeBERTa-v3-base，因为当前 DistilRoBERTa 可能已经接近上限。

### 7.2 输入格式

```text
[CLS]
Claim: {claim}
Verdict: {predicted_label}
Rationale: {rationale}
Evidence 1: {selected_e1}
Evidence 2: {selected_e2}
Evidence 3: {selected_e3}
[SEP]
```

Evidence 不建议全塞，第一版只塞 top-3 或 top-5。

### 7.3 输出头

不要只输出一个 score。建议 5 个 head：

```text
h_verdict_correct      # verdict 是否正确
h_grounded             # rationale 是否 grounded
h_evidence_attribution # evidence 是否支撑 rationale
h_overclaim            # 是否过度推断
h_quality              # 格式/非模板/非复读质量
```

最终分数：

```text
score = sigmoid(h_verdict_correct)
      * sigmoid(h_grounded)
      * sigmoid(h_evidence_attribution)
      * (1 - sigmoid(h_overclaim))
```

`h_quality` 第一版只作为辅助，不直接主导最终选择，避免模型偏向“写得好看”。

---

## 8. Pairwise 训练目标

### 8.1 Pair 构造

同一个 sample 内构造 pair：

```text
positive > verdict_wrong
positive > ungrounded
positive > shuffled_rationale
positive > wrong_evidence
positive > overclaim
```

如果没有 gold positive，则用：

```text
gold-consistent + grounded candidate > high-score-but-wrong candidate
```

### 8.2 Loss

总 loss：

```text
L = L_multihead_BCE
  + λ1 * L_pairwise_margin
  + λ2 * L_inbatch_contrast
```

其中：

```text
L_pairwise_margin = max(0, margin - score_good + score_bad)
```

建议初始参数：

```text
λ1 = 1.0
λ2 = 0.1
margin = 0.2
```

第一版不要调太多超参，先跑通。

---

## 9. Self-Adversarial Hard Negative Refresh

这是本实验的关键增强，但可以作为第二轮。

### 9.1 Round 1

训练 EAPair-Scorer v1。

### 9.2 收集失败样本

在 dev/test 候选上找：

```text
scorer 高分，但 predicted_label 错
scorer 高分，但 rationale 明显 ungrounded
scorer 选择输给 first_candidate 的样本
scorer 与 oracle 不一致的样本
```

### 9.3 构造 hard negative pool

把这些失败样本加入训练集，标记为：

```text
scorer_fooling_negative
```

### 9.4 训练 EAPair-Scorer v2

比较：

```text
current verifier
EAPair-Scorer v1
EAPair-Scorer v2
```

这个阶段如果有效，就是比较强的方法贡献。

---

## 10. Rerank 方法

### 10.1 Pointwise rerank

对每个 candidate 直接算：

```text
score(candidate)
```

选最高分。

### 10.2 Pairwise tournament rerank

同一个 claim 下，候选两两比较：

```text
candidate_i vs candidate_j
```

每赢一次加 1 分，最后选胜场最多的候选。

第一版建议两种都做，因为你现在的问题正是 pointwise 分数可能不适合最终选择。

---

## 11. Baseline 必须补齐

这一组 baseline 比继续加复杂模块更重要。

### 11.1 Current verifier

当前 DistilRoBERTa verifier。

### 11.2 Verdict-only scorer

输入：

```text
claim + evidence + predicted_label
```

不输入 rationale。

目的：证明 rationale 是否真的有增量。

### 11.3 Shuffled-rationale control

输入完整，但 rationale 替换成其他样本的 rationale。

目的：证明 scorer 不是只看 claim/evidence/verdict。

### 11.4 NLI scorer

用通用 NLI 模型判断 evidence 是否支持 predicted label / claim。

目的：证明你的 scorer 不只是普通 entailment scorer。

### 11.5 Lexical / BM25 overlap scorer

按 evidence-rationale overlap 选候选。

目的：排除 SciFact 因为干净所以浅层 overlap 就能解决的问题。

### 11.6 Oracle rerank

按 gold label 选，或者按 gold label + grounded 选。

目的：判断 candidate pool 里是否真的有可选空间。

---

## 12. 评估指标

不要只看 final accuracy。

### 12.1 Final task

```text
accuracy
macro-F1
```

### 12.2 Rerank

```text
first_candidate
random_candidate
current_verifier_rerank
EAPair_pointwise_rerank
EAPair_pairwise_tournament_rerank
oracle_rerank
```

### 12.3 Scorer 本身

```text
classification accuracy
AUROC
pairwise accuracy
pairwise accuracy by negative type
```

### 12.4 Rationale consistency

新增两个指标：

```text
Right Label Wrong Reason Rate, RLWR
Wrong Label High Rationale Score Rate, WLHRS
```

定义：

```text
RLWR = label correct but rationale ungrounded / label correct samples
WLHRS = label wrong but scorer score above threshold / label wrong samples
```

你们现在真正需要降低的是这两个比例。

---

## 13. 实验顺序

### Step 1：只做诊断，不训练新 scorer

目标：确认现有 scorer 到底有没有看 rationale。

跑：

```text
current verifier
verdict-only scorer
shuffled-rationale control
NLI scorer
overlap scorer
oracle rerank
```

如果 current verifier 没超过 verdict-only 或 shuffled control，说明当前 scorer 的 rationale 信号很弱，必须进入 Step 2。

### Step 2：训练 EAPair-Scorer v1

功能：

```text
multi-head
pairwise margin
evidence top-k selection
```

不做 self-adversarial refresh。

比较：

```text
current verifier vs EAPair-Scorer v1
```

### Step 3：加入 evidence attribution 辅助任务

先在 SciFact 做，因为证据更干净。

如果 SciFact 有效，再迁移到 AVeriTeC 弱监督。

### Step 4：Self-adversarial refresh

收集 scorer 被骗过的样本，训练 v2。

### Step 5：只有 scorer 明显变强后，才重新考虑 generator

可选：

```text
DPO with EAPair chosen/rejected pairs
filtered SFT with strict gold-consistent + high grounding
```

如果 scorer 没有明显提升，不做这一步。

---

## 14. 预期结果与判断

### 情况 A：EAPair-Scorer 明显提升 rerank

结论：

```text
当前瓶颈确实是 scorer 不够细，不是理由监督方向无效。
```

后续：

```text
用 EAPair 构造 DPO pairs 或 filtered SFT。
```

### 情况 B：EAPair-Scorer 只在 SciFact 有效，AVeriTeC 无效

结论：

```text
理由判别在干净证据场景有效，但 AVeriTeC 二分类存在 evidence/noise/task-insensitivity 问题。
```

后续：

```text
考虑 AVeriTeC 四分类或引入 evidence attribution 评测，而不是继续只看二分类 accuracy。
```

### 情况 C：EAPair-Scorer 两边都无效

结论：

```text
当前候选池或 rationale supervision 本身不够支持 rerank。
```

后续：

```text
先看 oracle rerank gap。如果 oracle 也不高，改 generator；如果 oracle 很高，继续改 scorer。
```

### 情况 D：EAPair-Scorer 能降低 RLWR，但 accuracy 不升

结论：

```text
方法对 rationale consistency 有价值，但不能包装成 final accuracy 提升方法。
```

后续论文叙事应改成：

```text
right label for the right reasons / rationale consistency evaluation
```

---

## 15. 工程实现清单

### 15.1 新增脚本

```text
scripts/build_eapair_scorer_dataset.py
scripts/train_eapair_scorer.py
scripts/eval_eapair_rerank.py
scripts/collect_scorer_fooling_negatives.py
scripts/build_evidence_attribution_labels.py
```

### 15.2 新增数据目录

```text
data/eapair_scorer/averitec_v1/
data/eapair_scorer/scifact_v1/
outputs/eapair_scorer_runs/
outputs/eapair_rerank_eval/
```

### 15.3 数据 summary 必须记录

```json
{
  "num_samples": 0,
  "num_candidates": 0,
  "num_pairs": 0,
  "negative_type_counts": {},
  "avg_candidates_per_sample": 0,
  "samples_with_positive_and_negative": 0,
  "samples_with_oracle_gain": 0
}
```

---

## 16. 第一周可执行版本

如果只做最小版本，按下面做：

### Day 1-2

构造统一 candidate 文件和 pair 文件：

```text
positive > verdict_wrong
positive > ungrounded
positive > shuffled_rationale
```

### Day 3

训练 DeBERTa-v3-base scorer：

```text
multi-head BCE + pairwise margin
```

暂时不做 evidence attribution。

### Day 4

跑 SciFact rerank：

```text
first candidate
current verifier
verdict-only
shuffled control
EAPair pointwise
EAPair pairwise tournament
oracle
```

### Day 5

跑 AVeriTeC rerank，同样表格。

### Day 6-7

分析失败样本，收集 scorer-fooling negatives，准备 v2。

---

## 17. 最终建议

下一步只做这一条主实验：

**EAPair-Scorer v1：证据归因增强的同题 pairwise 理由打分器。**

不要同时做 DPO、RL、多智能体、V3.2 复杂生成、四分类扩展。当前最重要的是先回答：

```text
我们能不能训练一个比当前 verifier 更可靠的候选选择器？
```

如果答案是肯定的，后续 generator 优化才值得继续。  
如果答案是否定的，继续做 filtered SFT / DPO / RL 都会缺少基础。

