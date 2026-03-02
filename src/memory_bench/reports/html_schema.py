from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from memory_bench.reports.clustering import FailureCluster

SCHEMA_VERSION = 1


@dataclass(slots=True)
class HtmlPayload:
    schema_version: int
    run_label: str
    summary: dict[str, float]
    by_category: dict[str, dict[str, float]]
    warnings: list[str]
    explainability: dict[str, float]
    clusters: list[dict[str, Any]]
    analysis_path: str | None = None
    markdown_path: str | None = None
    csv_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_label": self.run_label,
            "summary": self.summary,
            "by_category": self.by_category,
            "warnings": self.warnings,
            "explainability": self.explainability,
            "clusters": self.clusters,
            "analysis_path": self.analysis_path,
            "markdown_path": self.markdown_path,
            "csv_path": self.csv_path,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "HtmlPayload":
        schema_version = int(payload.get("schema_version", 0))
        if schema_version != SCHEMA_VERSION:
            raise ValueError(
                "unsupported html payload schema_version: "
                f"{schema_version}, expected {SCHEMA_VERSION}"
            )

        run_label = str(payload.get("run_label", "")).strip()
        if not run_label:
            raise ValueError("invalid html payload: run_label must be non-empty")

        summary = _normalize_nested_float_map(payload.get("summary"), "summary")
        by_category = _normalize_two_level_float_map(payload.get("by_category"), "by_category")
        warnings = _normalize_string_list(payload.get("warnings"), "warnings")
        explainability = _normalize_nested_float_map(
            payload.get("explainability"),
            "explainability",
        )
        clusters = _normalize_clusters(payload.get("clusters"))

        return cls(
            schema_version=schema_version,
            run_label=run_label,
            summary=summary,
            by_category=by_category,
            warnings=warnings,
            explainability=explainability,
            clusters=clusters,
            analysis_path=_normalize_optional_string(payload.get("analysis_path")),
            markdown_path=_normalize_optional_string(payload.get("markdown_path")),
            csv_path=_normalize_optional_string(payload.get("csv_path")),
        )


def build_html_payload(
    *,
    run_label: str,
    summary: dict[str, float],
    by_category: dict[str, dict[str, float]],
    warnings: list[str],
    explainability: dict[str, float],
    clusters: list[FailureCluster],
    analysis_path: str | None = None,
    markdown_path: str | None = None,
    csv_path: str | None = None,
) -> HtmlPayload:
    return HtmlPayload(
        schema_version=SCHEMA_VERSION,
        run_label=run_label.strip(),
        summary=_normalize_nested_float_map(summary, "summary"),
        by_category=_normalize_two_level_float_map(by_category, "by_category"),
        warnings=_normalize_string_list(warnings, "warnings"),
        explainability=_normalize_nested_float_map(explainability, "explainability"),
        clusters=[asdict(cluster) for cluster in clusters],
        analysis_path=_normalize_optional_string(analysis_path),
        markdown_path=_normalize_optional_string(markdown_path),
        csv_path=_normalize_optional_string(csv_path),
    )


def _normalize_nested_float_map(raw: Any, field_name: str) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise ValueError(f"invalid html payload: {field_name} must be an object")

    normalized: dict[str, float] = {}
    for key, value in raw.items():
        key_text = str(key).strip()
        if not key_text:
            continue
        if not isinstance(value, (int, float)):
            raise ValueError(
                f"invalid html payload: {field_name}.{key_text} must be numeric"
            )
        normalized[key_text] = float(value)
    return normalized


def _normalize_two_level_float_map(raw: Any, field_name: str) -> dict[str, dict[str, float]]:
    if not isinstance(raw, dict):
        raise ValueError(f"invalid html payload: {field_name} must be an object")

    normalized: dict[str, dict[str, float]] = {}
    for key, value in raw.items():
        key_text = str(key).strip()
        if not key_text:
            continue
        normalized[key_text] = _normalize_nested_float_map(
            value,
            f"{field_name}.{key_text}",
        )
    return normalized


def _normalize_string_list(raw: Any, field_name: str) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"invalid html payload: {field_name} must be a list")

    output: list[str] = []
    for item in raw:
        text = str(item).strip()
        if text:
            output.append(text)
    return output


def _normalize_optional_string(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return text


def _normalize_clusters(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("invalid html payload: clusters must be a list")

    output: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("invalid html payload: cluster item must be an object")
        output.append(dict(item))
    return output
