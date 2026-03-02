from __future__ import annotations

from html import escape as escape_html
from pathlib import Path

from memory_bench.reports.html_schema import HtmlPayload


def render_html_report(payload: HtmlPayload) -> str:
    lines: list[str] = [
        "<!doctype html>",
        "<html lang=\"en\">",
        "<head>",
        "  <meta charset=\"utf-8\" />",
        f"  <title>Run Report: {escape_html(payload.run_label)}</title>",
        "  <style>",
        (
            "    body { font-family: -apple-system, BlinkMacSystemFont, "
            "'Segoe UI', sans-serif; }"
        ),
        "    table { border-collapse: collapse; margin: 12px 0; width: 100%; }",
        "    th, td { border: 1px solid #ddd; padding: 6px 8px; text-align: left; }",
        "    th { background: #f7f7f7; }",
        "    code { background: #f3f3f3; padding: 1px 4px; }",
        "  </style>",
        "</head>",
        "<body>",
        f"  <h1>Run Report: {escape_html(payload.run_label)}</h1>",
        f"  <p>Schema Version: <code>{payload.schema_version}</code></p>",
        _render_artifacts(payload),
        _render_metric_table("Overall Metrics", payload.summary),
        _render_category_table(payload.by_category),
        _render_metric_table("Explainability Metrics", payload.explainability),
        _render_clusters_table(payload.clusters),
        _render_warnings(payload.warnings),
        "</body>",
        "</html>",
    ]
    return "\n".join(lines) + "\n"


def write_html_report(path: Path, payload: HtmlPayload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html_report(payload), encoding="utf-8")
    return path


def _render_artifacts(payload: HtmlPayload) -> str:
    rows = [
        ("analysis", payload.analysis_path),
        ("markdown", payload.markdown_path),
        ("csv", payload.csv_path),
    ]
    lines = [
        "  <h2>Artifacts</h2>",
        "  <table>",
        "    <thead><tr><th>name</th><th>path</th></tr></thead>",
        "    <tbody>",
    ]
    has_row = False
    for name, value in rows:
        if not value:
            continue
        has_row = True
        lines.append(
            "      <tr><td>{}</td><td><code>{}</code></td></tr>".format(
                escape_html(name),
                escape_html(value),
            )
        )
    if not has_row:
        lines.append("      <tr><td colspan=\"2\">none</td></tr>")
    lines.extend(["    </tbody>", "  </table>"])
    return "\n".join(lines)


def _render_metric_table(title: str, metrics: dict[str, float]) -> str:
    lines = [
        f"  <h2>{escape_html(title)}</h2>",
        "  <table>",
        "    <thead><tr><th>metric</th><th>value</th></tr></thead>",
        "    <tbody>",
    ]
    for key in sorted(metrics.keys()):
        lines.append(
            "      <tr><td>{}</td><td>{:.6f}</td></tr>".format(
                escape_html(key),
                float(metrics[key]),
            )
        )
    if not metrics:
        lines.append("      <tr><td colspan=\"2\">none</td></tr>")
    lines.extend(["    </tbody>", "  </table>"])
    return "\n".join(lines)


def _render_category_table(by_category: dict[str, dict[str, float]]) -> str:
    lines = ["  <h2>Metrics by Category</h2>", "  <table>"]
    if not by_category:
        lines.extend(
            [
                "    <thead><tr><th>category</th><th>metrics</th></tr></thead>",
                "    <tbody><tr><td colspan=\"2\">none</td></tr></tbody>",
                "  </table>",
            ]
        )
        return "\n".join(lines)

    metric_names: list[str] = []
    for metrics in by_category.values():
        for key in sorted(metrics.keys()):
            if key not in metric_names:
                metric_names.append(key)

    header_cells = "".join(f"<th>{escape_html(name)}</th>" for name in metric_names)
    lines.append(f"    <thead><tr><th>category</th>{header_cells}</tr></thead>")
    lines.append("    <tbody>")
    for category in sorted(by_category.keys()):
        metrics = by_category[category]
        value_cells = "".join(
            "<td>{}</td>".format(
                "{:.6f}".format(float(metrics[name])) if name in metrics else "-"
            )
            for name in metric_names
        )
        lines.append(
            "      <tr><td>{}</td>{}</tr>".format(
                escape_html(category),
                value_cells,
            )
        )

    lines.extend(["    </tbody>", "  </table>"])
    return "\n".join(lines)


def _render_clusters_table(clusters: list[dict[str, object]]) -> str:
    lines = [
        "  <h2>Failure Clusters</h2>",
        "  <table>",
        (
            "    <thead><tr><th>cluster_id</th><th>size</th><th>signature</th>"
            "<th>top_patterns</th></tr></thead>"
        ),
        "    <tbody>",
    ]
    if not clusters:
        lines.append("      <tr><td colspan=\"4\">none</td></tr>")
    for cluster in clusters:
        cluster_id = escape_html(str(cluster.get("cluster_id", "none")))
        size = int(cluster.get("size", 0))
        signature = ", ".join(str(item) for item in cluster.get("signature", [])[:4])
        patterns = ", ".join(str(item) for item in cluster.get("top_patterns", [])[:4])
        lines.append(
            "      <tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                cluster_id,
                size,
                escape_html(signature or "none"),
                escape_html(patterns or "none"),
            )
        )
    lines.extend(["    </tbody>", "  </table>"])
    return "\n".join(lines)


def _render_warnings(warnings: list[str]) -> str:
    lines = ["  <h2>Drift Warnings</h2>", "  <ul>"]
    if not warnings:
        lines.append("    <li>none</li>")
    else:
        for warning in warnings:
            lines.append(f"    <li>{escape_html(warning)}</li>")
    lines.append("  </ul>")
    return "\n".join(lines)
