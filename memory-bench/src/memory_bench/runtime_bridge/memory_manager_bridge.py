from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from memory_bench.runtime_protocol import (
    RuntimeErrorPayload,
    RuntimeErrorResponse,
    RuntimeRequest,
    RuntimeSuccessResponse,
    decode_request_jsonl,
    encode_response_jsonl,
)

DEFAULT_GENERATE_PATH = "/v1/memory/generate"
DEFAULT_HEALTH_PATH = "/health"
DEFAULT_TIMEOUT_MS = 30000


@dataclass(slots=True)
class BridgeConfig:
    base_url: str
    generate_path: str
    health_path: str
    health_http_method: str
    api_key: str
    timeout_ms: int
    extra_payload: dict[str, Any]
    health_output_field: str


class BridgeUpstreamError(RuntimeError):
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


def main() -> int:
    request_line = sys.stdin.readline()
    if not request_line.strip():
        _emit_error(
            request_id="mb-runtime-bridge",
            code="invalid_request",
            message="empty request line",
            retryable=False,
        )
        return 0

    request_id = "mb-runtime-bridge"
    try:
        request = decode_request_jsonl(request_line)
        request_id = request.request_id
    except ValueError as exc:
        _emit_error(
            request_id=request_id,
            code="invalid_request",
            message=str(exc),
            retryable=False,
        )
        return 0

    try:
        config = _load_config()
    except ValueError as exc:
        _emit_error(
            request_id=request_id,
            code="bridge_unconfigured",
            message=str(exc),
            retryable=False,
        )
        return 0

    try:
        if request.method == "health_check":
            output = _invoke_health_check(request=request, config=config)
        elif request.method == "generate":
            output = _invoke_generate(request=request, config=config)
        else:
            _emit_error(
                request_id=request.request_id,
                code="unsupported_method",
                message=f"unsupported method: {request.method}",
                retryable=False,
            )
            return 0
    except BridgeUpstreamError as exc:
        _emit_error(
            request_id=request.request_id,
            code=exc.code,
            message=str(exc),
            retryable=exc.retryable,
            details=exc.details,
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        _emit_error(
            request_id=request.request_id,
            code="internal_error",
            message=f"bridge internal error: {exc}",
            retryable=False,
        )
        return 0

    payload = RuntimeSuccessResponse(
        request_id=request.request_id,
        output=output,
        metadata={
            "provider": "memory-manager-http",
            "base_url": config.base_url,
            "method": request.method,
        },
    )
    sys.stdout.write(encode_response_jsonl(payload))
    sys.stdout.flush()
    return 0


def _load_config() -> BridgeConfig:
    base_url = os.getenv("MEMORY_MANAGER_BASE_URL", "").strip().rstrip("/")
    if not base_url:
        raise ValueError("MEMORY_MANAGER_BASE_URL is required")

    timeout_raw = os.getenv("MEMORY_MANAGER_TIMEOUT_MS", str(DEFAULT_TIMEOUT_MS)).strip()
    try:
        timeout_ms = int(timeout_raw)
    except ValueError as exc:
        raise ValueError("MEMORY_MANAGER_TIMEOUT_MS must be an integer") from exc
    if timeout_ms <= 0:
        raise ValueError("MEMORY_MANAGER_TIMEOUT_MS must be > 0")

    extra_payload = _load_extra_payload()
    return BridgeConfig(
        base_url=base_url,
        generate_path=_normalize_path(
            os.getenv("MEMORY_MANAGER_GENERATE_PATH", DEFAULT_GENERATE_PATH)
        ),
        health_path=_normalize_path(
            os.getenv("MEMORY_MANAGER_HEALTH_PATH", DEFAULT_HEALTH_PATH)
        ),
        health_http_method=os.getenv("MEMORY_MANAGER_HEALTH_HTTP_METHOD", "GET")
        .strip()
        .upper(),
        api_key=os.getenv("MEMORY_MANAGER_API_KEY", "").strip(),
        timeout_ms=timeout_ms,
        extra_payload=extra_payload,
        health_output_field=os.getenv("MEMORY_MANAGER_HEALTH_OUTPUT_FIELD", "status")
        .strip()
        .lower(),
    )


def _load_extra_payload() -> dict[str, Any]:
    raw = os.getenv("MEMORY_MANAGER_EXTRA_PAYLOAD_JSON", "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("MEMORY_MANAGER_EXTRA_PAYLOAD_JSON must be valid JSON") from exc
    if not isinstance(parsed, dict):
        raise ValueError("MEMORY_MANAGER_EXTRA_PAYLOAD_JSON must be a JSON object")
    return parsed


def _invoke_health_check(*, request: RuntimeRequest, config: BridgeConfig) -> str:
    method = config.health_http_method or "GET"
    status_code, body = _http_request(
        method=method,
        url=_join_url(config.base_url, config.health_path),
        payload=None,
        timeout_ms=request.timeout_ms or config.timeout_ms,
        api_key=config.api_key,
    )
    _ensure_success(status_code, body, code="upstream_error")
    output = _extract_health_output(body, field=config.health_output_field)
    if not output:
        raise BridgeUpstreamError(
            code="invalid_response",
            message="health response missing usable output",
            retryable=False,
            details={"body": body[:200]},
        )
    return output


def _invoke_generate(*, request: RuntimeRequest, config: BridgeConfig) -> str:
    payload: dict[str, Any] = {
        "messages": request.messages,
        "metadata": request.metadata,
        "timeout_ms": request.timeout_ms or config.timeout_ms,
    }
    payload.update(config.extra_payload)
    status_code, body = _http_request(
        method="POST",
        url=_join_url(config.base_url, config.generate_path),
        payload=payload,
        timeout_ms=request.timeout_ms or config.timeout_ms,
        api_key=config.api_key,
    )
    _ensure_success(status_code, body, code="upstream_error")

    output = _extract_output_text(body)
    if not output:
        raise BridgeUpstreamError(
            code="invalid_response",
            message="generate response missing output text",
            retryable=False,
            details={"body": body[:200]},
        )
    return output


def _http_request(
    *,
    method: str,
    url: str,
    payload: dict[str, Any] | None,
    timeout_ms: int,
    api_key: str,
) -> tuple[int, str]:
    body_bytes: bytes | None = None
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    if payload is not None:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    request = urllib.request.Request(
        url=url,
        data=body_bytes,
        method=method.upper(),
        headers=headers,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_ms / 1000.0) as response:
            body = response.read().decode("utf-8", errors="replace")
            return int(response.status), body
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        return int(exc.code), detail
    except urllib.error.URLError as exc:
        raise BridgeUpstreamError(
            code="upstream_error",
            message=f"memory-manager connection error: {exc.reason}",
            retryable=True,
        ) from exc
    except TimeoutError as exc:
        raise BridgeUpstreamError(
            code="timeout",
            message=f"memory-manager request timed out after {timeout_ms}ms",
            retryable=True,
        ) from exc


def _ensure_success(status_code: int, body: str, *, code: str) -> None:
    if 200 <= status_code < 300:
        return
    raise BridgeUpstreamError(
        code=code,
        message=f"memory-manager http status={status_code}",
        retryable=status_code >= 500,
        details={"status_code": status_code, "body": body[:500]},
    )


def _extract_health_output(body: str, *, field: str) -> str:
    parsed = _try_parse_json(body)
    if isinstance(parsed, dict):
        if field in parsed:
            value = str(parsed[field]).strip()
            if value:
                return value
        output = _extract_output_from_dict(parsed)
        if output:
            return output
        serialized = json.dumps(parsed, ensure_ascii=False)
        return serialized.strip()
    return body.strip()


def _extract_output_text(body: str) -> str:
    parsed = _try_parse_json(body)
    if isinstance(parsed, dict):
        return _extract_output_from_dict(parsed)
    if isinstance(parsed, str):
        return parsed.strip()
    return body.strip()


def _extract_output_from_dict(payload: dict[str, Any]) -> str:
    for key in ("output", "answer", "text", "response"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    result = payload.get("result")
    if isinstance(result, str) and result.strip():
        return result.strip()
    if isinstance(result, dict):
        nested = _extract_output_from_dict(result)
        if nested:
            return nested

    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()
                if isinstance(content, list):
                    parts = [
                        str(part.get("text", ""))
                        for part in content
                        if isinstance(part, dict) and str(part.get("text", "")).strip()
                    ]
                    joined = "".join(parts).strip()
                    if joined:
                        return joined
    return ""


def _try_parse_json(text: str) -> Any:
    stripped = text.strip()
    if not stripped:
        return ""
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return stripped


def _normalize_path(path: str) -> str:
    normalized = path.strip()
    if not normalized:
        raise ValueError("bridge path must be non-empty")
    if normalized.startswith("http://") or normalized.startswith("https://"):
        parsed = urllib.parse.urlparse(normalized)
        normalized = parsed.path or "/"
        if parsed.query:
            normalized = f"{normalized}?{parsed.query}"
    if not normalized.startswith("/"):
        normalized = "/" + normalized
    return normalized


def _join_url(base_url: str, path: str) -> str:
    if path.startswith("http://") or path.startswith("https://"):
        return path
    return f"{base_url}{path}"


def _emit_error(
    *,
    request_id: str,
    code: str,
    message: str,
    retryable: bool,
    details: dict[str, Any] | None = None,
) -> None:
    payload = RuntimeErrorResponse(
        request_id=request_id,
        error=RuntimeErrorPayload(
            code=code,
            message=message,
            retryable=retryable,
            details=dict(details or {}),
        ),
    )
    sys.stdout.write(encode_response_jsonl(payload))
    sys.stdout.flush()


if __name__ == "__main__":
    raise SystemExit(main())

