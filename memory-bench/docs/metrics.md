# Metrics 与 Schema 规范（v0.2 契约冻结）

## JSONL Schema 版本

核心样本结构保持 `schema_version=1`，字段不变：

- `id`
- `category`
- `dialogue`
- `target_query`
- `memory_points`
- `hard_constraints`
- `expected_facts`
- `distractor_level`

> v0.2 不允许破坏上述字段与语义；新增信息统一通过 sidecar 文件输出。

## EvalResult 核心字段（保持向后兼容）

每条评测结果继续输出以下核心字段：

- `run_id`
- `sample_id`
- `strategy`
- `adapter`
- `final_answer`
- `memory_hits`
- `constraint_violations`
- `contradictions`
- `latency_ms`

### category-aware scoring 语义（v0.2.1）

`memory_hits` 字段名保持不变，但评分口径按类别解释：

- `preference_memory` / `slot_memory` / `distractor_memory`：
  按 `expected_facts` 命中率计算。
- `constraint_memory`：
  按约束遵循度计算，公式为
  `memory_hits = 1 - constraint_violations / len(hard_constraints)`（截断到 `[0,1]`）。
  该类别不再要求在 `final_answer` 中复述约束值。

事实解析层统一做别名归一映射（不改 schema）：

- `style -> breakfast_style`
- `drink -> favorite_drink`
- `budget -> budget_usd`
- `name -> traveler_name`
- `date -> travel_date`
- `channel -> preferred_channel`

## v0.2 新增输出（Sidecar）

新增输出不改变核心 JSONL：

- `outputs/runs/<run_id>.analysis.jsonl`
- `outputs/reports/<run_label>.clusters.json`

`analysis.jsonl` 样本级建议字段：

- `matched_facts`
- `missed_facts`
- `violations`
- `contradictions`
- `retrieval_hits`
- `judge_rationale`

`clusters.json` 使用 deterministic signature clustering，建议结构：

- `schema_version`
- `run_label`
- `clusters[]`
  - `cluster_id`（由 signature 哈希生成，稳定）
  - `signature`
  - `size`
  - `sample_ids`
  - `category_mix`
  - `top_patterns`

clustering 模式归一化兜底规则：

- 当 `missed_facts` 为空且 `memory_hits < 1.0` 时，追加 `missed:unknown`
- 当 `violations` 为空（或无可用 token）且 `constraint_violations > 0` 时，追加 `violation:constraint`
- 当 `contradictions` 为空（或无可用 token）且 `contradictions > 0` 时，追加 `contradiction:unknown`

## 门禁策略（执行约束）

- **离线强阻断（offline required）**：规则判定链路、离线替身测试、回归测试必须通过。
- **在线弱阻断（online optional）**：依赖凭据或外部服务的检查仅在环境可用时运行。
- **混合裁判门禁阈值**：`judge_agreement_rate >= 0.85`。
- **判定优先级**：规则判定始终作为基线，LLM judge 作为增强信号。

## CLI 契约（仅新增可选参数）

- `eval`
  - `--judge-mode rule|hybrid`（默认 `rule`）
  - `--retrieval-backend lexical|vector|hybrid`（默认 `hybrid`）
  - `--emit-analysis <path>`
- `report`
  - `--analysis <path>`
  - `--baseline-run <run_id>.jsonl`
  - `--dataset-dir <path>`
  - `--with-clusters`
  - `--html`（v0.3 启用）
- `runtime-check`
  - `--config <path>`
  - `--timeout-ms <int>`（可选覆盖）

runtime 健康检查配置语义（`adapter.runtime.health_check`）：

- `expected_output`：主期望值（向后兼容）
- `accepted_outputs`：可接受输出集合（如 `ok/healthy/ready`）

检索配置优先级（`retrieval_memory`）：

- CLI 显式参数（如 `--retrieval-backend`）
- `configs/strategies.yaml`
- `configs/benchmark.yaml` 默认值

## 回归机制（保持 v0.1 锚点）

- 固定 seed：`20260301`
- golden subset：每类默认 5 条
- 漂移阈值：`±0.03`
- 超阈值行为：报告写 warning，不阻断离线流程
