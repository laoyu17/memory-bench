# Memory Bench Roadmap

## v0.1 - Benchmark Core

- Status: ✅ implemented
- Dataset: 4 categories, 120 total samples
- Strategies: `full_context`, `sliding_window`, `summary_memory`, `structured_memory`
- Metrics: recall, constraint retention, contradiction, latency stats
- Deliverables: CLI, JSONL run outputs, Markdown + CSV reports, CI and tests

## v0.2 - Strategy Enhancements

- Status: ✅ completed and verified on 2026-03-02
- Add `retrieval_memory`
- Failure sample clustering
- Better metric explainability
- Hybrid judge (rule + LLM-as-judge) as optional extension

## v0.3 - Visualization & Integration

- Status: 🚧 in progress (runtime contract + HTML landed, memory-manager closure ongoing)
- HTML report and charts ✅
- Runtime adapter bridge + `runtime-check` health gate ✅
- Integration with agent-runtime-lab memory manager (contract-level runbook) 🚧

## Release Plan

- `0.2.1`: scoring semantics fix + report sidecar fail-fast + status/doc alignment ✅
- `0.3.0`: runtime integration closure with memory-manager contract acceptance (next)
