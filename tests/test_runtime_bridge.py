from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

from memory_bench import cli
from memory_bench.adapters.runtime import RuntimeAdapter, RuntimeBridgeError
from memory_bench.evaluators.runner import run_evaluation
from memory_bench.runtime_protocol import (
    RuntimeErrorPayload,
    RuntimeErrorResponse,
    RuntimeRequest,
    RuntimeSuccessResponse,
    decode_request_jsonl,
    decode_response_jsonl,
    encode_request_jsonl,
    encode_response_jsonl,
)


def _write_bridge_script(tmp_path: Path, file_name: str, body: str) -> Path:
    path = tmp_path / file_name
    path.write_text(body, encoding="utf-8")
    return path


def test_runtime_adapter_bridge_success(tmp_path: Path) -> None:
    script = _write_bridge_script(
        tmp_path,
        "bridge_success.py",
        (
            "import json\n"
            "import sys\n"
            "request = json.loads(sys.stdin.readline().strip())\n"
            "response = {\n"
            "  'protocol': 'memory-bench.runtime',\n"
            "  'schema_version': 1,\n"
            "  'type': 'response',\n"
            "  'request_id': request['request_id'],\n"
            "  'output': 'city=Kyoto',\n"
            "  'metadata': {'provider': 'stub'}\n"
            "}\n"
            "print(json.dumps(response, ensure_ascii=False))\n"
        ),
    )
    adapter = RuntimeAdapter(
        {
            "bridge_command": [sys.executable, str(script)],
            "mock_fallback": False,
            "timeout_ms": 5000,
        }
    )

    answer = adapter.generate(
        [{"role": "user", "content": "remember city=Kyoto"}],
        metadata={"sample_id": "slot_memory_001"},
    )
    assert answer == "city=Kyoto"


def test_runtime_adapter_bridge_error_raises_without_fallback(tmp_path: Path) -> None:
    script = _write_bridge_script(
        tmp_path,
        "bridge_error.py",
        (
            "import json\n"
            "import sys\n"
            "request = json.loads(sys.stdin.readline().strip())\n"
            "response = {\n"
            "  'protocol': 'memory-bench.runtime',\n"
            "  'schema_version': 1,\n"
            "  'type': 'error',\n"
            "  'request_id': request['request_id'],\n"
            "  'error': {\n"
            "    'code': 'upstream_error',\n"
            "    'message': 'bridge failed',\n"
            "    'retryable': False,\n"
            "    'details': {'phase': 'generate'}\n"
            "  }\n"
            "}\n"
            "print(json.dumps(response, ensure_ascii=False))\n"
        ),
    )
    adapter = RuntimeAdapter(
        {
            "bridge_command": [sys.executable, str(script)],
            "mock_fallback": False,
            "timeout_ms": 5000,
        }
    )

    with pytest.raises(RuntimeError, match="upstream_error"):
        adapter.generate([{"role": "user", "content": "project=atlas"}])


def test_runtime_adapter_bridge_timeout_falls_back_to_mock(tmp_path: Path) -> None:
    script = _write_bridge_script(
        tmp_path,
        "bridge_timeout.py",
        (
            "import time\n"
            "import json\n"
            "import sys\n"
            "request = json.loads(sys.stdin.readline().strip())\n"
            "time.sleep(0.3)\n"
            "response = {\n"
            "  'protocol': 'memory-bench.runtime',\n"
            "  'schema_version': 1,\n"
            "  'type': 'response',\n"
            "  'request_id': request['request_id'],\n"
            "  'output': 'late-response',\n"
            "  'metadata': {}\n"
            "}\n"
            "print(json.dumps(response, ensure_ascii=False))\n"
        ),
    )
    adapter = RuntimeAdapter(
        {
            "bridge_command": [sys.executable, str(script)],
            "timeout_ms": 50,
            "mock_fallback": True,
        }
    )

    answer = adapter.generate([{"role": "user", "content": "project=atlas"}])
    assert "atlas" in answer


def test_runtime_adapter_invalid_response_falls_back_to_mock(tmp_path: Path) -> None:
    script = _write_bridge_script(
        tmp_path,
        "bridge_invalid.py",
        "print('not-json-response')\n",
    )
    adapter = RuntimeAdapter(
        {
            "bridge_command": [sys.executable, str(script)],
            "mock_fallback": True,
            "timeout_ms": 5000,
        }
    )

    answer = adapter.generate([{"role": "user", "content": "destination=Kyoto"}])
    assert "destination" in answer.lower()


def test_runtime_adapter_health_check_success(tmp_path: Path) -> None:
    script = _write_bridge_script(
        tmp_path,
        "bridge_health_success.py",
        (
            "import json\n"
            "import sys\n"
            "request = json.loads(sys.stdin.readline().strip())\n"
            "response = {\n"
            "  'protocol': 'memory-bench.runtime',\n"
            "  'schema_version': 1,\n"
            "  'type': 'response',\n"
            "  'request_id': request['request_id'],\n"
            "  'output': 'ok',\n"
            "  'metadata': {'method': request.get('method', '')}\n"
            "}\n"
            "print(json.dumps(response, ensure_ascii=False))\n"
        ),
    )
    adapter = RuntimeAdapter(
        {
            "bridge_command": [sys.executable, str(script)],
            "mock_fallback": False,
            "timeout_ms": 5000,
            "health_check": {"method": "health_check", "expected_output": "ok"},
        }
    )

    payload = adapter.health_check()
    assert payload["method"] == "health_check"
    assert payload["output"] == "ok"
    assert payload["metadata"]["method"] == "health_check"


def test_runtime_adapter_health_check_accepts_configured_alias_outputs(tmp_path: Path) -> None:
    script = _write_bridge_script(
        tmp_path,
        "bridge_health_alias.py",
        (
            "import json\n"
            "import sys\n"
            "request = json.loads(sys.stdin.readline().strip())\n"
            "response = {\n"
            "  'protocol': 'memory-bench.runtime',\n"
            "  'schema_version': 1,\n"
            "  'type': 'response',\n"
            "  'request_id': request['request_id'],\n"
            "  'output': 'healthy',\n"
            "  'metadata': {'method': request.get('method', '')}\n"
            "}\n"
            "print(json.dumps(response, ensure_ascii=False))\n"
        ),
    )
    adapter = RuntimeAdapter(
        {
            "bridge_command": [sys.executable, str(script)],
            "mock_fallback": False,
            "timeout_ms": 5000,
            "health_check": {
                "method": "health_check",
                "expected_output": "ok",
                "accepted_outputs": ["ok", "healthy", "ready"],
            },
        }
    )

    payload = adapter.health_check()
    assert payload["output"] == "healthy"
    assert payload["expected_output"] == "ok"
    assert payload["accepted_outputs"] == ["ok", "healthy", "ready"]


def test_runtime_adapter_health_check_detects_mismatch(tmp_path: Path) -> None:
    script = _write_bridge_script(
        tmp_path,
        "bridge_health_mismatch.py",
        (
            "import json\n"
            "import sys\n"
            "request = json.loads(sys.stdin.readline().strip())\n"
            "response = {\n"
            "  'protocol': 'memory-bench.runtime',\n"
            "  'schema_version': 1,\n"
            "  'type': 'response',\n"
            "  'request_id': request['request_id'],\n"
            "  'output': 'ready',\n"
            "  'metadata': {}\n"
            "}\n"
            "print(json.dumps(response, ensure_ascii=False))\n"
        ),
    )
    adapter = RuntimeAdapter(
        {
            "bridge_command": [sys.executable, str(script)],
            "mock_fallback": False,
            "timeout_ms": 5000,
            "health_check": {"expected_output": "ok"},
        }
    )

    with pytest.raises(RuntimeBridgeError, match="output mismatch"):
        adapter.health_check()


def test_runtime_adapter_health_check_timeout(tmp_path: Path) -> None:
    script = _write_bridge_script(
        tmp_path,
        "bridge_health_timeout.py",
        (
            "import time\n"
            "import json\n"
            "import sys\n"
            "_ = json.loads(sys.stdin.readline().strip())\n"
            "time.sleep(0.3)\n"
            "print('{\"protocol\":\"memory-bench.runtime\",\"schema_version\":1,"
            "\\\"type\\\":\\\"response\\\",\\\"request_id\\\":\\\"req\\\",\\\"output\\\":\\\"ok\\\","
            "\\\"metadata\\\":{}}')\n"
        ),
    )
    adapter = RuntimeAdapter(
        {
            "bridge_command": [sys.executable, str(script)],
            "mock_fallback": False,
            "timeout_ms": 5000,
            "health_check": {"timeout_ms": 50, "expected_output": "ok"},
        }
    )

    with pytest.raises(RuntimeBridgeError, match="timed out"):
        adapter.health_check()


def test_runtime_protocol_request_roundtrip() -> None:
    request = RuntimeRequest(
        request_id="req-1",
        method="generate",
        messages=[{"role": "user", "content": "remember city=Kyoto"}],
        metadata={"sample_id": "slot_memory_001"},
        timeout_ms=30000,
    )
    line = encode_request_jsonl(request)
    parsed = decode_request_jsonl(line)

    assert parsed.request_id == "req-1"
    assert parsed.method == "generate"
    assert parsed.messages[0]["role"] == "user"
    assert parsed.timeout_ms == 30000


def test_runtime_protocol_response_roundtrip_success_and_error() -> None:
    success_line = encode_response_jsonl(
        RuntimeSuccessResponse(
            request_id="req-2",
            output="city=Kyoto",
            metadata={"provider": "stub"},
        )
    )
    success_parsed = decode_response_jsonl(success_line)
    assert isinstance(success_parsed, RuntimeSuccessResponse)
    assert success_parsed.output == "city=Kyoto"

    error_line = encode_response_jsonl(
        RuntimeErrorResponse(
            request_id="req-2",
            error=RuntimeErrorPayload(
                code="timeout",
                message="bridge timed out",
                retryable=True,
                details={"timeout_ms": 30000},
            ),
        )
    )
    error_parsed = decode_response_jsonl(error_line)
    assert isinstance(error_parsed, RuntimeErrorResponse)
    assert error_parsed.error.code == "timeout"
    assert error_parsed.error.retryable is True


def test_runtime_protocol_rejects_invalid_schema_and_role() -> None:
    invalid_schema_line = json.dumps(
        {
            "protocol": "memory-bench.runtime",
            "schema_version": 2,
            "type": "request",
            "request_id": "req-3",
            "method": "generate",
            "messages": [{"role": "user", "content": "hello"}],
        }
    )
    with pytest.raises(ValueError, match="schema_version"):
        decode_request_jsonl(invalid_schema_line)

    invalid_role_line = json.dumps(
        {
            "protocol": "memory-bench.runtime",
            "schema_version": 1,
            "type": "request",
            "request_id": "req-3",
            "method": "generate",
            "messages": [{"role": "tool", "content": "hello"}],
        }
    )
    with pytest.raises(ValueError, match="unsupported message role"):
        decode_request_jsonl(invalid_role_line)


def test_runtime_bridge_stub_e2e_via_runner(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    sample = {
        "id": "slot_memory_001",
        "category": "slot_memory",
        "dialogue": [
            {"role": "user", "content": "remember city=Kyoto"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "where should I go"},
        ],
        "target_query": "where should I go",
        "memory_points": ["city=Kyoto"],
        "hard_constraints": [],
        "expected_facts": ["bridge_value=tokyo"],
        "distractor_level": "low",
    }
    (dataset_dir / "slot_memory.jsonl").write_text(
        json.dumps(sample, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    script = _write_bridge_script(
        tmp_path,
        "bridge_eval.py",
        (
            "import json\n"
            "import sys\n"
            "request = json.loads(sys.stdin.readline().strip())\n"
            "response = {\n"
            "  'protocol': 'memory-bench.runtime',\n"
            "  'schema_version': 1,\n"
            "  'type': 'response',\n"
            "  'request_id': request['request_id'],\n"
            "  'output': 'bridge_value=tokyo',\n"
            "  'metadata': {'provider': 'stub'}\n"
            "}\n"
            "print(json.dumps(response, ensure_ascii=False))\n"
        ),
    )

    benchmark_config_path = tmp_path / "benchmark.yaml"
    benchmark_config_path.write_text(
        yaml.safe_dump(
            {
                "evaluation": {
                    "judge": {"default_mode": "rule"},
                    "gate_policy": {"online_optional": False},
                },
                "adapter": {
                    "runtime": {
                        "bridge_command": [sys.executable, str(script)],
                        "mock_fallback": False,
                        "timeout_ms": 5000,
                    }
                },
            },
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    strategy_config_path = tmp_path / "strategies.yaml"
    strategy_config_path.write_text("full_context:\n  enabled: true\n", encoding="utf-8")

    output = run_evaluation(
        strategy_name="full_context",
        adapter_name="runtime",
        benchmark_config_path=benchmark_config_path,
        dataset_dir=dataset_dir,
        output_dir=tmp_path / "runs",
        strategy_config_path=strategy_config_path,
    )

    assert output["total_samples"] == 1
    assert output["summary"]["memory_recall_rate"] == 1.0

    run_path = Path(str(output["run_path"]))
    rows = run_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 1
    row = json.loads(rows[0])
    assert row["adapter"] == "runtime"
    assert row["final_answer"] == "bridge_value=tokyo"


def test_runtime_check_cli_command(tmp_path: Path, monkeypatch, capsys) -> None:
    script = _write_bridge_script(
        tmp_path,
        "bridge_health_cli.py",
        (
            "import json\n"
            "import sys\n"
            "request = json.loads(sys.stdin.readline().strip())\n"
            "response = {\n"
            "  'protocol': 'memory-bench.runtime',\n"
            "  'schema_version': 1,\n"
            "  'type': 'response',\n"
            "  'request_id': request['request_id'],\n"
            "  'output': 'ok',\n"
            "  'metadata': {'phase': 'runtime-check'}\n"
            "}\n"
            "print(json.dumps(response, ensure_ascii=False))\n"
        ),
    )
    config_path = tmp_path / "benchmark.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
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
                        "bridge_command": [sys.executable, str(script)],
                        "mock_fallback": False,
                        "timeout_ms": 2000,
                        "health_check": {
                            "method": "health_check",
                            "expected_output": "ok",
                            "timeout_ms": 1000,
                        },
                    }
                },
            },
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "memory-bench",
            "runtime-check",
            "--config",
            str(config_path),
        ],
    )
    code = cli.main()
    captured = capsys.readouterr()
    assert code == 0, captured.out + captured.err
    payload = json.loads(captured.out.strip().splitlines()[-1])
    assert payload["ok"] is True
    assert payload["status"] == "healthy"
    assert payload["output"] == "ok"
