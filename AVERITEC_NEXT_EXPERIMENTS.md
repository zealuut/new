# AVeriTeC 下一步实验方向

日期：`2026-04-28`

## 使用规则

这个文件只记录“还没做、但值得做”的下一步实验方向。

维护规则：

- 每完成一个方向的实验，就把对应方向从本文档删除。
- 完成后的结果、指标和结论统一写入 [AVERITEC_EXPERIMENT_SUMMARY_20260422.md](/home/xyz/New%20project/AVERITEC_EXPERIMENT_SUMMARY_20260422.md)。
- 本文档不保留历史结果，避免和实验日志重复。
- 如果一个方向被证明不值得继续，也从本文档删除，并在实验日志中记录放弃原因。

当前背景：

- `hybrid decoupled + verdictwrong` 已经完成。
- 双头 verifier、minimal DPO、`N=8` inference rerank、filtered builder 修正都已经做完，并且都没有形成新的主线。
- 当前只剩更强模型上界验证这一条线。

## 方向 6：V3.2 上界验证

当前状态：

- `已完成`
- launcher：
  - [averitec_hybrid_v32pro_upperbound_launcher.log](/home/xyz/New%20project/outputs/launcher/averitec_hybrid_v32pro_upperbound_launcher.log)
- API 生成日志：
  - [averitec_decoupled_v32pro_full_binary_official_run.log](/home/xyz/New%20project/outputs/launcher/averitec_decoupled_v32pro_full_binary_official_run.log)
  - [averitec_decoupled_verdictwrong_v32pro_full_binary_official_run.log](/home/xyz/New%20project/outputs/launcher/averitec_decoupled_verdictwrong_v32pro_full_binary_official_run.log)
- GPU 链路日志：
  - [averitec_hybrid_v32pro_upperbound_gpu.log](/home/xyz/New%20project/outputs/launcher/averitec_hybrid_v32pro_upperbound_gpu.log)

结论：

- `V3.2` 比 7B 更干净，但没有把 scorer / rerank 拉出决定性突破。
- 当前这条上界线已经结束，不再作为待办方向保留。
