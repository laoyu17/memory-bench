# Memory Bench

Memory Bench is a lightweight and reproducible toolkit for evaluating multi-turn conversational memory in LLM/Agent systems.

Current release line: **v0.2.1** (v0.2 semantics hardening + v0.3 runtime contract bridge/HTML pipeline).

## v0.2 Scope

- Offline required + online optional evaluation gates
- Five strategies:
  - `full_context`
  - `sliding_window`
  - `summary_memory`
  - `structured_memory`
  - `retrieval_memory` (`lexical` / `vector` / `hybrid`)
- 120 benchmark samples (`4 categories x 30`)
- Rule-first + hybrid judge (`judge_agreement_rate` output)
- Markdown + CSV reports with explainability and failure clusters

## Quick Start

```bash
cd memory-bench
python3 -m pip install -e .[dev]
```

Generate dataset:

```bash
memory-bench generate --config configs/benchmark.yaml --output-dir data/benchmark_sets
```

Run evaluation:

```bash
memory-bench eval --strategy full_context --adapter mock --config configs/benchmark.yaml
```

Run v0.2 retrieval + hybrid judge:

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

Create reports:

```bash
memory-bench report \
  --run outputs/runs/<run_id>.jsonl \
  --baseline-run outputs/runs/<baseline_run_id>.jsonl \
  --config configs/benchmark.yaml \
  --dataset-dir data/benchmark_sets
memory-bench compare --runs outputs/runs/run_a.jsonl outputs/runs/run_b.jsonl --name baseline_compare
```

Report artifacts include:

- `outputs/runs/<run_id>.analysis.jsonl`
- `outputs/reports/<run_label>.clusters.json`

Runtime integration contract check:

```bash
memory-bench runtime-check --config configs/benchmark.yaml
```

For memory-manager bridge rollout, use:

```bash
export MEMORY_MANAGER_BASE_URL=http://127.0.0.1:8080
memory-bench runtime-check --config configs/benchmark.runtime-memory-manager.yaml
```

Runtime/memory-manager contract runbook: `docs/runtime_memory_manager_runbook.md`

Runtime health-check config (compatible with `ok/healthy/ready`):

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

## CLI

```bash
memory-bench generate --config configs/benchmark.yaml
memory-bench eval --strategy <name> --adapter <mock|openai|runtime> --config configs/benchmark.yaml \
  [--judge-mode rule|hybrid] [--retrieval-backend lexical|vector|hybrid]
memory-bench compare --runs outputs/runs/*.jsonl
memory-bench report --run <run_id>.jsonl [--baseline-run <baseline_run_id>.jsonl] [--dataset-dir data/benchmark_sets]
memory-bench runtime-check --config configs/benchmark.yaml
```

Notes:

- `strategies.yaml` field `enabled` is metadata-only; CLI `--strategy` selects what actually runs.

## Quality Gates

- Python versions: 3.11, 3.12
- Tests: unit + integration + CLI E2E
- Coverage gate: `>= 80%`
- Online smoke is optional and runs only when `OPENAI_API_KEY` is provided

## Security

- API keys are loaded from environment variables only.
- Do not commit secrets.

## License

MIT
