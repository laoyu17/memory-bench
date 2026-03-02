# Memory Bench 设计说明（v0.2 契约冻结）

## 目标

Memory Bench 继续保持**轻量、可复现、可比较**的多轮对话记忆评测框架。v0.2 在不破坏 v0.1 兼容性的前提下，引入检索记忆、混合裁判、可解释性与失败聚类能力。

## 核心模块

- `datasets`：样本结构与数据生成（保持 v0.1 schema）。
- `strategies`：现有 4 种策略 + `retrieval_memory`（v0.2）。
- `retrieval`：`lexical` / `vector` / `hybrid` 双后端并行融合。
- `adapters`：`mock`、`openai`、`runtime`（runtime 在 v0.3 升级桥接协议）。
- `evaluators`：规则判定基线 + 可选混合裁判。
- `reports`：Markdown/CSV 报告，新增 explainability sidecar 与失败簇摘要。
- `cli`：保持 `generate/eval/compare/report` 命令不变，仅增加可选参数。

## v0.2 关键约束

### 兼容性

- CLI 向后兼容：现有参数行为不变，仅新增可选参数。
- 核心 JSONL 向后兼容：`schema_version=1` 与 EvalResult 核心字段不变。
- 规则判定优先：任何混合裁判策略不得替代规则基线。
- 评分语义向后兼容：字段不改名，但允许 category-aware 解释（见下）。

### 评分语义（v0.2.1）

- `preference_memory` / `slot_memory` / `distractor_memory`：
  `memory_hits` 为事实召回率（基于 `expected_facts`）。
- `constraint_memory`：
  `memory_hits` 为约束遵循度，不再要求答案复述约束值。
  计算方式为 `1 - constraint_violations / len(hard_constraints)`（截断到 `[0,1]`）。
- 解析层做键别名归一：`style/drink/budget/name/date/channel` 会映射到规范键名。

### 门禁策略

- 离线强阻断：本地可复现链路必须通过。
- 在线弱阻断：外部依赖检查仅在凭据可用时执行。
- 混合裁判阈值：`judge_agreement_rate >= 0.85`。

### 检索策略边界

- `retrieval_memory` 默认后端为 `hybrid`。
- `vector` 后端不可用时允许降级到 `lexical`，并记录 warning。
- 不引入数据库/消息队列等重型依赖。
- 配置优先级：CLI 显式参数 > `strategies.yaml` > `benchmark.yaml` 默认值。

## 输出策略

为避免破坏既有解析链路，新增信息全部通过 sidecar 交付：

- `outputs/runs/<run_id>.analysis.jsonl`
- `outputs/reports/<run_label>.clusters.json`

v0.3 再扩展：

- `outputs/reports/<run_label>.html`
- `outputs/reports/<run_label>.html.json`

## v0.3 Runtime 协议层（B1）

Runtime bridge 使用 **JSONL over stdio**（UTF-8，一行一个 JSON 对象）：

- transport：请求写入 bridge stdin；响应从 bridge stdout 读取
- framing：每个消息必须以 `\\n` 结尾，且一行只包含一个 JSON 对象
- envelope 固定字段：
  - `protocol`: `memory-bench.runtime`
  - `schema_version`: `1`
  - `type`: `request | response | error`

### request contract

必选字段：

- `request_id`：非空字符串（调用侧生成，用于关联请求/响应）
- `method`：非空字符串（B1 固定为 `generate`）
- `messages`：消息数组，元素需包含 `role` 与 `content`

可选字段：

- `metadata`：对象
- `timeout_ms`：正整数（毫秒）

`method` 约定（B2）：

- `generate`：评测主请求
- `health_check`：连通性检查请求（`messages` 可为空数组）

示例：

```json
{"protocol":"memory-bench.runtime","schema_version":1,"type":"request","request_id":"req-001","method":"generate","messages":[{"role":"user","content":"remember city=Kyoto"}],"metadata":{"sample_id":"slot_memory_001"}}
```

### success response contract

必选字段：

- `request_id`：与 request 对应
- `output`：模型输出文本（非空）

可选字段：

- `metadata`：对象

示例：

```json
{"protocol":"memory-bench.runtime","schema_version":1,"type":"response","request_id":"req-001","output":"city=Kyoto","metadata":{"provider":"runtime-stub"}}
```

### error response contract

必选字段：

- `request_id`：与 request 对应
- `error.code`：错误码（非空字符串）
- `error.message`：错误描述（非空字符串）

可选字段：

- `error.retryable`：是否可重试（bool，默认 `false`）
- `error.details`：附加上下文对象

建议错误码集合（B1）：

- `invalid_request`
- `unsupported_method`
- `timeout`
- `upstream_error`
- `internal_error`

示例：

```json
{"protocol":"memory-bench.runtime","schema_version":1,"type":"error","request_id":"req-001","error":{"code":"timeout","message":"bridge timed out","retryable":true,"details":{"timeout_ms":30000}}}
```

### 兼容性与演进规则

- `schema_version=1` 为当前固定值；不兼容变更必须升级 schema_version。
- B1 仅固化协议对象与编解码契约，不引入外部进程管理逻辑。
- B2 在此契约上实现 runtime bridge、mock fallback 与 health-check。

### runtime adapter 配置契约（v0.3）

`configs/benchmark.yaml` 的 `adapter.runtime` 建议字段：

- `bridge_command`：bridge 启动命令（数组或 shell 字符串）
- `timeout_ms`：generate 超时
- `mock_fallback`：bridge 异常时是否回退 mock
- `health_check.method`：默认 `health_check`
- `health_check.expected_output`：默认 `ok`
- `health_check.accepted_outputs`：可接受健康输出列表（如 `ok/healthy/ready`）
- `health_check.timeout_ms`：健康检查超时

验收入口：

- `memory-bench runtime-check --config configs/benchmark.yaml`

### strategies 配置语义

- `configs/strategies.yaml` 的 `enabled` 字段为元信息，不控制运行时是否执行。
- 实际执行策略由 CLI 的 `--strategy` 显式选择。

## 版本边界

- v0.2：retrieval_memory、hybrid judge、explainability、failure clustering。
- v0.3：runtime bridge 协议化、本地桥接 stub、HTML 报告可视化。
