# Runtime / Memory-Manager 接入 Runbook（v0.3）

## 目标

基于 `memory-bench.runtime` JSONL over stdio 契约，完成 memory-manager 的契约级接入与验收，
不改变现有 `schema_version=1` 和离线优先门禁策略。

## 接入前检查

1. 确认 bridge 可执行命令（数组命令优先）：
   - 推荐直接使用仓内 bridge：`["python", "-m", "memory_bench.runtime_bridge.memory_manager_bridge"]`
2. 确认 bridge 支持两个 method：
   - `generate`
   - `health_check`
3. 确认响应 envelope 固定字段完整：
   - `protocol=memory-bench.runtime`
   - `schema_version=1`
   - `type=response|error`

## 运行时环境变量

- `MEMORY_MANAGER_BASE_URL`（必填）：memory-manager HTTP 地址
- `MEMORY_MANAGER_API_KEY`（可选）：Bearer token
- `MEMORY_MANAGER_GENERATE_PATH`（可选，默认 `/v1/memory/generate`）
- `MEMORY_MANAGER_HEALTH_PATH`（可选，默认 `/health`）
- `MEMORY_MANAGER_TIMEOUT_MS`（可选，默认 `30000`）
- `MEMORY_MANAGER_EXTRA_PAYLOAD_JSON`（可选，JSON object）

## benchmark.yaml 最小配置模板

可直接使用：`configs/benchmark.runtime-memory-manager.yaml`

其中 `adapter.runtime.bridge_command` 已配置为：

```yaml
bridge_command:
  - python
  - -m
  - memory_bench.runtime_bridge.memory_manager_bridge
```

## 验收步骤

### Step 1: 协议连通性

执行：

```bash
export MEMORY_MANAGER_BASE_URL=http://127.0.0.1:8080
memory-bench runtime-check --config configs/benchmark.runtime-memory-manager.yaml
```

通过标准：

- 返回 `ok=true`
- 返回 `status=healthy`
- `output` 在 `accepted_outputs` 集合内

### Step 2: 评测链路回归

执行：

```bash
memory-bench eval \
  --strategy retrieval_memory \
  --adapter runtime \
  --config configs/benchmark.runtime-memory-manager.yaml \
  --dataset-dir data/benchmark_sets \
  --output-dir outputs/runs
```

通过标准：

- run JSONL 正常生成
- 无协议解析错误（invalid_response / empty_response）

### Step 3: 报告链路回归

执行：

```bash
memory-bench report \
  --run outputs/runs/<run_id>.jsonl \
  --config configs/benchmark.runtime-memory-manager.yaml \
  --dataset-dir data/benchmark_sets \
  --with-clusters \
  --html
```

通过标准：

- `.md/.csv/.clusters.json/.html/.html.json` 产物完整

## 失败场景与处理

- `bridge_unconfigured`：补齐 `bridge_command`
- `timeout`：增大 `timeout_ms` 或排查 bridge 延迟
- `invalid_response`：检查 bridge stdout 是否为单行 JSON
- `upstream_error`：根据 `error.code/error.details` 排查上游

## 回退策略

在 bridge 不稳定阶段可临时开启：

```yaml
adapter:
  runtime:
    mock_fallback: true
```

注意：该模式仅用于保障链路可用，不用于最终契约验收。
