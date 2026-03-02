# 使用说明（中文）

## 安装

```bash
cd memory-bench
python3 -m pip install -e .[dev]
```

## 生成数据

```bash
memory-bench generate --config configs/benchmark.yaml --output-dir data/benchmark_sets
```

## 运行评测

```bash
memory-bench eval --strategy full_context --adapter mock --config configs/benchmark.yaml
```

v0.2 推荐离线命令（retrieval + hybrid judge）：

```bash
memory-bench eval \
  --strategy retrieval_memory \
  --adapter mock \
  --judge-mode hybrid \
  --retrieval-backend hybrid \
  --config configs/benchmark.yaml \
  --dataset-dir data/benchmark_sets \
  --output-dir outputs/runs \
  --strategy-config configs/strategies.yaml
```

可选在线适配器：

```bash
export OPENAI_API_KEY=***
memory-bench eval --strategy structured_memory --adapter openai --config configs/benchmark.yaml
```

## 生成报告

```bash
memory-bench report \
  --run outputs/runs/<run_id>.jsonl \
  --baseline-run outputs/runs/<baseline_run_id>.jsonl \
  --config configs/benchmark.yaml \
  --dataset-dir data/benchmark_sets
memory-bench compare --runs outputs/runs/run_a.jsonl outputs/runs/run_b.jsonl --name baseline_compare
```

`report` 会自动生成并消费 explainability sidecar（若不存在会自动补写）：

- `outputs/runs/<run_id>.analysis.jsonl`
- `outputs/reports/<run_id>.clusters.json`

当 `--analysis` 未提供时，`report` 会从 `--dataset-dir`（或 config 推断默认目录）加载样本索引；
若目录不存在或为空，会 fail-fast 报错，不再静默产出空 explainability。
当提供 `--baseline-run` 时，`report` 会基于 baseline 的 summary 产出 drift warnings。

## Runtime 集成（契约级）

先在 `configs/benchmark.yaml` 填好 `adapter.runtime.bridge_command` 与 `health_check`：

```yaml
adapter:
  runtime:
    bridge_command: ["python", "path/to/bridge.py"]
    timeout_ms: 30000
    mock_fallback: false
    health_check:
      method: health_check
      expected_output: ok
      accepted_outputs: [ok, healthy, ready]
      timeout_ms: 5000
```

`expected_output` 继续保留为主期望值（向后兼容），`accepted_outputs` 用于兼容不同 bridge 返回语义。

执行连通性验收：

```bash
export MEMORY_MANAGER_BASE_URL=http://127.0.0.1:8080
memory-bench runtime-check --config configs/benchmark.runtime-memory-manager.yaml
```

通过后即可用 runtime 适配器跑评测：

```bash
memory-bench eval \
  --strategy retrieval_memory \
  --adapter runtime \
  --config configs/benchmark.runtime-memory-manager.yaml \
  --dataset-dir data/benchmark_sets \
  --output-dir outputs/runs
```

## 测试

```bash
ruff check src tests
pytest --cov=memory_bench --cov-fail-under=80
```

## 门禁策略

- 离线强阻断（offline required）：lint + 全量测试 + 覆盖率阈值必须通过。
- 在线弱阻断（online optional）：仅在环境存在 `OPENAI_API_KEY` 时运行 smoke。

## 配置语义说明

- `configs/strategies.yaml` 中的 `enabled` 为元信息字段，不作为执行开关；
  实际执行由 CLI 的 `--strategy` 参数决定。
