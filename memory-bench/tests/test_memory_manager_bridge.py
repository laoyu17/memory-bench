from __future__ import annotations

import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

from memory_bench import cli


class _MemoryManagerHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A003
        _ = format
        _ = args

    def do_GET(self) -> None:  # noqa: N802
        if self.path != "/health":
            self.send_response(404)
            self.end_headers()
            return
        self._send_json({"status": "ok"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/memory/generate":
            self.send_response(404)
            self.end_headers()
            return
        size = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(size).decode("utf-8")
        payload = json.loads(body or "{}")
        messages = payload.get("messages") or []

        text = " ".join(
            str(item.get("content", ""))
            for item in messages
            if isinstance(item, dict)
        )
        match = re.search(r"\bdestination=([^,\s.;]+)", text)
        output = "destination=Kyoto" if match is None else f"destination={match.group(1)}"
        self._send_json({"output": output})

    def _send_json(self, payload: dict[str, object]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _start_memory_manager_server() -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MemoryManagerHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"


def _run_cli(monkeypatch, capsys, argv: list[str]) -> dict[str, object]:
    monkeypatch.setattr(sys, "argv", ["memory-bench", *argv])
    code = cli.main()
    captured = capsys.readouterr()
    assert code == 0, captured.out + captured.err
    payload = json.loads(captured.out.strip().splitlines()[-1])
    assert payload["ok"] is True
    return payload


def _write_single_sample_dataset(dataset_dir: Path) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    sample = {
        "id": "slot_memory_001",
        "category": "slot_memory",
        "dialogue": [
            {"role": "user", "content": "remember destination=Kyoto"},
            {"role": "assistant", "content": "stored destination=Kyoto"},
            {"role": "user", "content": "plan a trip"},
        ],
        "target_query": "what is my destination",
        "memory_points": ["destination=Kyoto"],
        "hard_constraints": [],
        "expected_facts": ["destination=Kyoto"],
        "distractor_level": "low",
    }
    (dataset_dir / "slot_memory.jsonl").write_text(
        json.dumps(sample, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_runtime_config(config_path: Path) -> None:
    payload = {
        "seed": 1,
        "schema_version": 1,
        "dataset": {
            "categories": {
                "preference_memory": 1,
                "constraint_memory": 1,
                "slot_memory": 1,
                "distractor_memory": 1,
            }
        },
        "evaluation": {
            "golden_subset_per_category": 1,
            "drift_threshold": 0.03,
        },
        "adapter": {
            "runtime": {
                "bridge_command": [
                    sys.executable,
                    "-m",
                    "memory_bench.runtime_bridge.memory_manager_bridge",
                ],
                "mock_fallback": False,
                "timeout_ms": 5000,
                "health_check": {
                    "method": "health_check",
                    "expected_output": "ok",
                    "accepted_outputs": ["ok"],
                    "timeout_ms": 2000,
                },
            }
        },
    }
    config_path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def test_memory_manager_bridge_step123_end_to_end(tmp_path: Path, monkeypatch, capsys) -> None:
    server, base_url = _start_memory_manager_server()
    monkeypatch.setenv("MEMORY_MANAGER_BASE_URL", base_url)
    try:
        config_path = tmp_path / "benchmark.yaml"
        _write_runtime_config(config_path)
        dataset_dir = tmp_path / "dataset"
        runs_dir = tmp_path / "runs"
        reports_dir = tmp_path / "reports"
        strategy_config = tmp_path / "strategies.yaml"
        strategy_config.write_text("full_context:\n  enabled: true\n", encoding="utf-8")
        _write_single_sample_dataset(dataset_dir)

        runtime_check = _run_cli(
            monkeypatch,
            capsys,
            [
                "runtime-check",
                "--config",
                str(config_path),
            ],
        )
        assert runtime_check["status"] == "healthy"
        assert runtime_check["output"] == "ok"

        eval_payload = _run_cli(
            monkeypatch,
            capsys,
            [
                "eval",
                "--strategy",
                "full_context",
                "--adapter",
                "runtime",
                "--config",
                str(config_path),
                "--dataset-dir",
                str(dataset_dir),
                "--output-dir",
                str(runs_dir),
                "--strategy-config",
                str(strategy_config),
            ],
        )
        assert Path(eval_payload["run_path"]).exists()
        assert eval_payload["summary"]["memory_recall_rate"] == 1.0

        report_payload = _run_cli(
            monkeypatch,
            capsys,
            [
                "report",
                "--run",
                str(eval_payload["run_path"]),
                "--config",
                str(config_path),
                "--output-dir",
                str(reports_dir),
                "--dataset-dir",
                str(dataset_dir),
                "--with-clusters",
                "--html",
            ],
        )
        assert Path(report_payload["markdown"]).exists()
        assert Path(report_payload["csv"]).exists()
        assert Path(report_payload["analysis"]).exists()
        assert Path(report_payload["clusters"]).exists()
        assert Path(report_payload["html"]).exists()
    finally:
        server.shutdown()
        server.server_close()

