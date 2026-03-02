from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from memory_bench.reports.html_schema import HtmlPayload
from memory_bench.types import EvalResult


def load_run(path: str | Path) -> list[EvalResult]:
    run_path = Path(path)
    if not run_path.exists():
        raise ValueError(f"run file not found: {run_path}")

    results: list[EvalResult] = []
    with run_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            payload = line.strip()
            if not payload:
                continue
            try:
                parsed = json.loads(payload)
                results.append(EvalResult.model_validate(parsed))
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"invalid run row at {run_path}:{line_number}") from exc

    return results


def load_analysis(path: str | Path) -> list[dict[str, Any]]:
    analysis_path = Path(path)
    if not analysis_path.exists():
        raise ValueError(f"analysis file not found: {analysis_path}")

    rows: list[dict[str, Any]] = []
    with analysis_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            payload = line.strip()
            if not payload:
                continue
            try:
                parsed = json.loads(payload)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(
                    f"invalid analysis row at {analysis_path}:{line_number}"
                ) from exc
            if not isinstance(parsed, dict):
                raise ValueError(f"invalid analysis row at {analysis_path}:{line_number}")
            rows.append(parsed)
    return rows


def write_analysis(path: str | Path, entries: list[dict[str, Any]]) -> Path:
    analysis_path = Path(path)
    analysis_path.parent.mkdir(parents=True, exist_ok=True)
    with analysis_path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return analysis_path


def write_html_payload(path: str | Path, payload: HtmlPayload) -> Path:
    html_json_path = Path(path)
    html_json_path.parent.mkdir(parents=True, exist_ok=True)
    html_json_path.write_text(
        json.dumps(payload.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return html_json_path


def load_html_payload(path: str | Path) -> HtmlPayload:
    html_json_path = Path(path)
    if not html_json_path.exists():
        raise ValueError(f"html payload file not found: {html_json_path}")
    try:
        payload = json.loads(html_json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid html payload json: {html_json_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"invalid html payload root at {html_json_path}")
    return HtmlPayload.from_dict(payload)
