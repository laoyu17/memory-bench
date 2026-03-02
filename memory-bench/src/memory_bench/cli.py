from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from memory_bench.adapters.runtime import RuntimeAdapter
from memory_bench.datasets import generate_samples, load_benchmark_config, write_jsonl
from memory_bench.evaluators import (
    infer_default_dataset_dir,
    infer_default_output_dir,
    infer_strategy_config_path,
    run_evaluation,
    summarize_results,
)
from memory_bench.reports import load_run, render_compare_report, render_single_run_report


def _default_dataset_dir(config_path: Path) -> Path:
    return config_path.resolve().parent.parent / "data" / "benchmark_sets"


def _cmd_generate(args: argparse.Namespace) -> int:
    config_path = Path(args.config)
    config = load_benchmark_config(config_path)
    by_category = generate_samples(config)

    output_dir = Path(args.output_dir) if args.output_dir else _default_dataset_dir(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    written_files: list[str] = []
    total = 0
    for category, samples in by_category.items():
        path = output_dir / f"{category}.jsonl"
        write_jsonl(samples, path)
        written_files.append(str(path))
        total += len(samples)

    print(
        json.dumps(
            {
                "ok": True,
                "total_samples": total,
                "categories": {k: len(v) for k, v in by_category.items()},
                "output_dir": str(output_dir),
                "files": written_files,
            },
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    benchmark_config_path = Path(args.config)
    dataset_dir = (
        Path(args.dataset_dir)
        if args.dataset_dir
        else infer_default_dataset_dir(benchmark_config_path)
    )
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else infer_default_output_dir(benchmark_config_path)
    )
    strategy_config_path = (
        Path(args.strategy_config)
        if args.strategy_config
        else infer_strategy_config_path(benchmark_config_path)
    )

    result = run_evaluation(
        strategy_name=args.strategy,
        adapter_name=args.adapter,
        benchmark_config_path=benchmark_config_path,
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        strategy_config_path=strategy_config_path,
        judge_mode=args.judge_mode or None,
        retrieval_backend=args.retrieval_backend or None,
        emit_analysis_path=(Path(args.emit_analysis) if args.emit_analysis else None),
    )
    print(json.dumps({"ok": True, **result}, ensure_ascii=False))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    run_paths = [Path(item) for item in args.runs]
    output_dir = Path(args.output_dir)

    run_entries = []
    for run_path in run_paths:
        results = load_run(run_path)
        run_entries.append((run_path.stem, results))

    markdown_path, csv_path = render_compare_report(
        run_entries=run_entries,
        output_dir=output_dir,
        report_name=args.name,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "markdown": str(markdown_path),
                "csv": str(csv_path),
                "runs": [str(path) for path in run_paths],
            },
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    run_path = Path(args.run)
    baseline_run_path = Path(args.baseline_run) if args.baseline_run else None
    benchmark_config_path = Path(args.config)
    config = load_benchmark_config(benchmark_config_path)
    output_dir = Path(args.output_dir)
    dataset_dir = (
        Path(args.dataset_dir)
        if args.dataset_dir
        else infer_default_dataset_dir(benchmark_config_path)
    )
    baseline_summary: dict[str, float] | None = None
    if baseline_run_path is not None:
        baseline_results = load_run(baseline_run_path)
        baseline_constraint_counts = {
            result.sample_id: 1 if result.sample_id.startswith("constraint_memory_") else 0
            for result in baseline_results
        }
        baseline_summary = summarize_results(
            baseline_results,
            baseline_constraint_counts,
        ).model_dump()

    artifacts = render_single_run_report(
        run_results=load_run(run_path),
        output_dir=output_dir,
        run_label=run_path.stem,
        golden_per_category=config.evaluation.golden_subset_per_category,
        drift_threshold=config.evaluation.drift_threshold,
        baseline_summary=baseline_summary,
        analysis_path=(Path(args.analysis) if args.analysis else None),
        dataset_dir=dataset_dir,
        with_clusters=args.with_clusters,
        html=args.html,
    )

    payload: dict[str, object] = {
        "ok": True,
        "markdown": str(artifacts.markdown_path),
        "csv": str(artifacts.csv_path),
        "summary": artifacts.summary,
        "warnings": artifacts.warnings,
    }
    if artifacts.analysis_path is not None:
        payload["analysis"] = str(artifacts.analysis_path)
    if artifacts.clusters_path is not None:
        payload["clusters"] = str(artifacts.clusters_path)
    if artifacts.html_path is not None:
        payload["html"] = str(artifacts.html_path)

    print(
        json.dumps(payload, ensure_ascii=False)
    )
    return 0


def _cmd_runtime_check(args: argparse.Namespace) -> int:
    config_path = Path(args.config)
    raw = _load_yaml(config_path)
    runtime_cfg = dict((raw.get("adapter") or {}).get("runtime") or {})
    if args.timeout_ms:
        runtime_cfg["timeout_ms"] = int(args.timeout_ms)
        health_cfg = dict(runtime_cfg.get("health_check") or {})
        health_cfg.setdefault("timeout_ms", int(args.timeout_ms))
        runtime_cfg["health_check"] = health_cfg

    adapter = RuntimeAdapter(runtime_cfg)
    health = adapter.health_check()
    print(json.dumps({"ok": True, "status": "healthy", **health}, ensure_ascii=False))
    return 0


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="memory-bench")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="Generate benchmark dataset JSONL files")
    generate.add_argument("--config", default="configs/benchmark.yaml")
    generate.add_argument("--output-dir", default="")

    eval_parser = subparsers.add_parser("eval", help="Evaluate a strategy")
    eval_parser.add_argument("--strategy", required=True)
    eval_parser.add_argument(
        "--adapter",
        choices=["mock", "openai", "runtime"],
        required=True,
    )
    eval_parser.add_argument("--config", default="configs/benchmark.yaml")
    eval_parser.add_argument("--dataset-dir", default="")
    eval_parser.add_argument("--output-dir", default="")
    eval_parser.add_argument("--strategy-config", default="")
    eval_parser.add_argument(
        "--judge-mode",
        choices=["rule", "hybrid"],
        default="",
        help="Judge mode: default from config when omitted.",
    )
    eval_parser.add_argument(
        "--retrieval-backend",
        choices=["lexical", "vector", "hybrid"],
        default="",
        help="Only used by retrieval_memory strategy.",
    )
    eval_parser.add_argument(
        "--emit-analysis",
        default="",
        help="Optional path to write per-sample analysis JSONL.",
    )

    compare_parser = subparsers.add_parser("compare", help="Compare run outputs")
    compare_parser.add_argument("--runs", nargs="+", required=True)
    compare_parser.add_argument("--output-dir", default="outputs/reports")
    compare_parser.add_argument("--name", default="compare")

    report_parser = subparsers.add_parser("report", help="Generate report for one run")
    report_parser.add_argument("--run", required=True)
    report_parser.add_argument(
        "--baseline-run",
        default="",
        help="Optional baseline run JSONL for drift warning comparison.",
    )
    report_parser.add_argument("--config", default="configs/benchmark.yaml")
    report_parser.add_argument("--output-dir", default="outputs/reports")
    report_parser.add_argument(
        "--analysis",
        default="",
        help="Optional analysis JSONL path for load-or-generate.",
    )
    report_parser.add_argument(
        "--dataset-dir",
        default="",
        help="Dataset directory for analysis sidecar generation.",
    )
    report_parser.add_argument(
        "--with-clusters",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include failure clusters in report outputs.",
    )
    report_parser.add_argument(
        "--html",
        action="store_true",
        help="Emit an HTML report artifact.",
    )

    runtime_parser = subparsers.add_parser(
        "runtime-check",
        help="Run runtime bridge health-check and validate contract response.",
    )
    runtime_parser.add_argument("--config", default="configs/benchmark.yaml")
    runtime_parser.add_argument(
        "--timeout-ms",
        type=int,
        default=0,
        help="Optional timeout override for this health-check run.",
    )

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.command == "generate":
            return _cmd_generate(args)
        if args.command == "eval":
            return _cmd_eval(args)
        if args.command == "compare":
            return _cmd_compare(args)
        if args.command == "report":
            return _cmd_report(args)
        if args.command == "runtime-check":
            return _cmd_runtime_check(args)

        parser.error(f"unsupported command: {args.command}")
        return 2
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
