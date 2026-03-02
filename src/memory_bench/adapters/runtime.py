from __future__ import annotations

import shlex
import subprocess
import uuid
from typing import Any

from memory_bench.adapters.base import ChatAdapter
from memory_bench.adapters.mock import MockAdapter
from memory_bench.runtime_protocol import (
    RuntimeErrorResponse,
    RuntimeRequest,
    RuntimeSuccessResponse,
    decode_response_jsonl,
    encode_request_jsonl,
)
from memory_bench.strategies.base import Message


class RuntimeBridgeError(RuntimeError):
    def __init__(
        self,
        *,
        code: str,
        message: str,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.details = dict(details or {})


class RuntimeAdapter(ChatAdapter):
    """Runtime adapter with stdio JSONL bridge and mock fallback."""

    name = "runtime"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = dict(config or {})
        self._fallback = MockAdapter()
        self._bridge_command = _resolve_bridge_command(cfg)
        self._timeout_ms = _resolve_timeout_ms(cfg.get("timeout_ms", 30000))
        self._mock_fallback = bool(cfg.get("mock_fallback", True))
        health_cfg = dict(cfg.get("health_check") or {})
        self._health_method = _resolve_non_empty_string(
            health_cfg.get("method", "health_check"),
            "runtime adapter health_check.method",
        )
        self._health_expected_output = _resolve_non_empty_string(
            health_cfg.get("expected_output", "ok"),
            "runtime adapter health_check.expected_output",
        )
        self._health_accepted_outputs = _resolve_non_empty_string_list(
            health_cfg.get("accepted_outputs"),
            fallback=[self._health_expected_output],
            field_name="runtime adapter health_check.accepted_outputs",
        )
        accepted_lower = {item.lower() for item in self._health_accepted_outputs}
        if self._health_expected_output.lower() not in accepted_lower:
            self._health_accepted_outputs.insert(0, self._health_expected_output)
        health_timeout_default = min(self._timeout_ms, 5000)
        self._health_timeout_ms = _resolve_timeout_ms(
            health_cfg.get("timeout_ms", health_timeout_default)
        )

    def generate(self, messages: list[Message], *, metadata: dict[str, Any] | None = None) -> str:
        if not self._bridge_command:
            return self._fallback.generate(messages, metadata=metadata)

        request = RuntimeRequest(
            request_id=_build_request_id(metadata),
            method="generate",
            messages=messages,
            metadata=dict(metadata or {}),
            timeout_ms=self._timeout_ms,
        )
        try:
            response = self._invoke_bridge(request)
            return response.output
        except RuntimeBridgeError as exc:
            if self._mock_fallback:
                return self._fallback.generate(messages, metadata=metadata)
            raise RuntimeError(f"runtime bridge error [{exc.code}]: {exc}") from exc

    def health_check(self) -> dict[str, Any]:
        if not self._bridge_command:
            raise RuntimeBridgeError(
                code="bridge_unconfigured",
                message="runtime bridge command is not configured",
                retryable=False,
            )

        request = RuntimeRequest(
            request_id=f"mb-runtime-health-{uuid.uuid4().hex[:12]}",
            method=self._health_method,
            messages=[],
            metadata={"check": "health_check"},
            timeout_ms=self._health_timeout_ms,
        )
        response = self._invoke_bridge(request)
        output = response.output.strip()
        accepted_lower = {item.lower() for item in self._health_accepted_outputs}
        if output.lower() not in accepted_lower:
            raise RuntimeBridgeError(
                code="invalid_health_response",
                message=(
                    "runtime health check output mismatch: "
                    f"expected one of={self._health_accepted_outputs!r}, got={output!r}"
                ),
                retryable=False,
                details={
                    "expected_output": self._health_expected_output,
                    "accepted_outputs": list(self._health_accepted_outputs),
                    "actual_output": output,
                },
            )
        return {
            "request_id": response.request_id,
            "method": self._health_method,
            "expected_output": self._health_expected_output,
            "accepted_outputs": list(self._health_accepted_outputs),
            "output": output,
            "metadata": dict(response.metadata),
        }

    def _invoke_bridge(self, request: RuntimeRequest) -> RuntimeSuccessResponse:
        request_line = encode_request_jsonl(request)
        timeout_ms = request.timeout_ms or self._timeout_ms
        try:
            completed = subprocess.run(  # noqa: S603
                self._bridge_command,
                input=request_line,
                capture_output=True,
                text=True,
                timeout=timeout_ms / 1000.0,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeBridgeError(
                code="timeout",
                message=f"runtime bridge timed out after {timeout_ms}ms",
                retryable=True,
            ) from exc
        except OSError as exc:
            raise RuntimeBridgeError(
                code="bridge_unavailable",
                message=f"failed to start runtime bridge: {exc}",
                retryable=False,
            ) from exc

        response_line = _last_non_empty_line(completed.stdout)
        if not response_line:
            stderr = (completed.stderr or "").strip()
            raise RuntimeBridgeError(
                code="empty_response",
                message=f"runtime bridge returned no response line (stderr={stderr})",
                retryable=completed.returncode == 0,
            )

        try:
            response = decode_response_jsonl(response_line)
        except ValueError as exc:
            raise RuntimeBridgeError(
                code="invalid_response",
                message=str(exc),
                retryable=False,
            ) from exc

        if isinstance(response, RuntimeErrorResponse):
            raise RuntimeBridgeError(
                code=response.error.code,
                message=response.error.message,
                retryable=response.error.retryable,
                details=response.error.details,
            )

        if not isinstance(response, RuntimeSuccessResponse):
            raise RuntimeBridgeError(
                code="invalid_response",
                message="unknown runtime response type",
            )

        if completed.returncode != 0:
            raise RuntimeBridgeError(
                code="bridge_process_error",
                message=f"runtime bridge exited with code {completed.returncode}",
                retryable=False,
            )
        return response


def _resolve_bridge_command(config: dict[str, Any]) -> list[str]:
    raw = config.get("bridge_command", config.get("command"))
    if raw is None:
        return []
    if isinstance(raw, list):
        output = [str(part).strip() for part in raw if str(part).strip()]
        return output
    text = str(raw).strip()
    if not text:
        return []
    return shlex.split(text)


def _resolve_timeout_ms(raw: Any) -> int:
    timeout_ms = int(raw)
    if timeout_ms <= 0:
        raise ValueError("runtime adapter timeout_ms must be > 0")
    return timeout_ms


def _resolve_non_empty_string(raw: Any, field_name: str) -> str:
    text = str(raw).strip()
    if not text:
        raise ValueError(f"{field_name} must be non-empty")
    return text


def _resolve_non_empty_string_list(
    raw: Any,
    *,
    fallback: list[str],
    field_name: str,
) -> list[str]:
    if raw is None:
        raw_values = list(fallback)
    elif isinstance(raw, (list, tuple, set)):
        raw_values = list(raw)
    else:
        raise ValueError(f"{field_name} must be a list of strings")

    values: list[str] = []
    seen: set[str] = set()
    for item in raw_values:
        value = str(item).strip()
        if not value:
            continue
        lowered = value.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        values.append(value)

    if not values:
        raise ValueError(f"{field_name} must include at least one non-empty value")
    return values


def _build_request_id(metadata: dict[str, Any] | None) -> str:
    sample_id = str((metadata or {}).get("sample_id", "")).strip()
    suffix = uuid.uuid4().hex[:12]
    if sample_id:
        return f"mb-{sample_id}-{suffix}"
    return f"mb-runtime-{suffix}"


def _last_non_empty_line(text: str | None) -> str:
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    return lines[-1]
