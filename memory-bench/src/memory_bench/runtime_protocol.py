from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from memory_bench.strategies.base import Message

PROTOCOL_NAME = "memory-bench.runtime"
SCHEMA_VERSION = 1
ALLOWED_MESSAGE_ROLES = {"system", "user", "assistant"}


@dataclass(slots=True)
class RuntimeRequest:
    request_id: str
    method: str
    messages: list[Message]
    metadata: dict[str, Any] = field(default_factory=dict)
    timeout_ms: int | None = None


@dataclass(slots=True)
class RuntimeSuccessResponse:
    request_id: str
    output: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RuntimeErrorPayload:
    code: str
    message: str
    retryable: bool = False
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RuntimeErrorResponse:
    request_id: str
    error: RuntimeErrorPayload


RuntimeResponse = RuntimeSuccessResponse | RuntimeErrorResponse


def encode_request_jsonl(request: RuntimeRequest) -> str:
    payload: dict[str, Any] = {
        "protocol": PROTOCOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "type": "request",
        "request_id": _normalize_non_empty_string(request.request_id, "request_id"),
        "method": _normalize_non_empty_string(request.method, "method"),
        "messages": _normalize_messages(request.messages),
        "metadata": _normalize_dict(request.metadata, "metadata"),
    }
    if request.timeout_ms is not None:
        payload["timeout_ms"] = _normalize_timeout_ms(request.timeout_ms)
    return json.dumps(payload, ensure_ascii=False) + "\n"


def decode_request_jsonl(line: str) -> RuntimeRequest:
    payload = _load_jsonl_line(line)
    _validate_common_envelope(payload, expected_type="request")

    timeout_ms: int | None = None
    if "timeout_ms" in payload and payload["timeout_ms"] is not None:
        timeout_ms = _normalize_timeout_ms(payload["timeout_ms"])

    return RuntimeRequest(
        request_id=_normalize_non_empty_string(payload.get("request_id", ""), "request_id"),
        method=_normalize_non_empty_string(payload.get("method", ""), "method"),
        messages=_normalize_messages(payload.get("messages")),
        metadata=_normalize_dict(payload.get("metadata"), "metadata"),
        timeout_ms=timeout_ms,
    )


def encode_response_jsonl(response: RuntimeResponse) -> str:
    if isinstance(response, RuntimeSuccessResponse):
        payload = {
            "protocol": PROTOCOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "type": "response",
            "request_id": _normalize_non_empty_string(response.request_id, "request_id"),
            "output": _normalize_output_text(response.output),
            "metadata": _normalize_dict(response.metadata, "metadata"),
        }
        return json.dumps(payload, ensure_ascii=False) + "\n"

    payload = {
        "protocol": PROTOCOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "type": "error",
        "request_id": _normalize_non_empty_string(response.request_id, "request_id"),
        "error": {
            "code": _normalize_non_empty_string(response.error.code, "error.code"),
            "message": _normalize_non_empty_string(response.error.message, "error.message"),
            "retryable": bool(response.error.retryable),
            "details": _normalize_dict(response.error.details, "error.details"),
        },
    }
    return json.dumps(payload, ensure_ascii=False) + "\n"


def decode_response_jsonl(line: str) -> RuntimeResponse:
    payload = _load_jsonl_line(line)
    raw_type = _validate_common_envelope(payload, expected_type=None)
    if raw_type == "response":
        return RuntimeSuccessResponse(
            request_id=_normalize_non_empty_string(payload.get("request_id", ""), "request_id"),
            output=_normalize_output_text(payload.get("output", "")),
            metadata=_normalize_dict(payload.get("metadata"), "metadata"),
        )
    if raw_type == "error":
        error_payload = payload.get("error")
        if not isinstance(error_payload, dict):
            raise ValueError("invalid runtime response: error must be an object")
        return RuntimeErrorResponse(
            request_id=_normalize_non_empty_string(payload.get("request_id", ""), "request_id"),
            error=RuntimeErrorPayload(
                code=_normalize_non_empty_string(error_payload.get("code", ""), "error.code"),
                message=_normalize_non_empty_string(
                    error_payload.get("message", ""), "error.message"
                ),
                retryable=bool(error_payload.get("retryable", False)),
                details=_normalize_dict(error_payload.get("details"), "error.details"),
            ),
        )
    raise ValueError(f"invalid runtime response type: {raw_type}")


def _load_jsonl_line(line: str) -> dict[str, Any]:
    text = line.strip()
    if not text:
        raise ValueError("invalid runtime protocol line: empty input")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid runtime protocol line: malformed json") from exc
    if not isinstance(payload, dict):
        raise ValueError("invalid runtime protocol line: root must be an object")
    return payload


def _validate_common_envelope(
    payload: dict[str, Any],
    *,
    expected_type: str | None,
) -> str:
    protocol = _normalize_non_empty_string(payload.get("protocol", ""), "protocol")
    if protocol != PROTOCOL_NAME:
        raise ValueError(f"invalid runtime protocol: expected {PROTOCOL_NAME}, got {protocol}")

    schema_version = payload.get("schema_version")
    if not isinstance(schema_version, int):
        raise ValueError("invalid runtime protocol: schema_version must be an integer")
    if schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported runtime schema_version: {schema_version}, expected {SCHEMA_VERSION}"
        )

    raw_type = _normalize_non_empty_string(payload.get("type", ""), "type")
    if expected_type is not None and raw_type != expected_type:
        raise ValueError(f"invalid runtime message type: expected {expected_type}, got {raw_type}")
    return raw_type


def _normalize_non_empty_string(raw: Any, field_name: str) -> str:
    text = str(raw).strip()
    if not text:
        raise ValueError(f"invalid runtime protocol: {field_name} must be non-empty")
    return text


def _normalize_timeout_ms(raw: Any) -> int:
    if not isinstance(raw, int):
        raise ValueError("invalid runtime protocol: timeout_ms must be an integer")
    if raw <= 0:
        raise ValueError("invalid runtime protocol: timeout_ms must be > 0")
    return raw


def _normalize_messages(raw: Any) -> list[Message]:
    if not isinstance(raw, list):
        raise ValueError("invalid runtime protocol: messages must be a list")

    messages: list[Message] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("invalid runtime protocol: each message must be an object")

        role = _normalize_non_empty_string(item.get("role", ""), "messages.role")
        if role not in ALLOWED_MESSAGE_ROLES:
            raise ValueError(
                f"invalid runtime protocol: unsupported message role {role}"
            )
        content = _normalize_non_empty_string(item.get("content", ""), "messages.content")
        messages.append({"role": role, "content": content})

    return messages


def _normalize_dict(raw: Any, field_name: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"invalid runtime protocol: {field_name} must be an object")
    return dict(raw)


def _normalize_output_text(raw: Any) -> str:
    text = str(raw).strip()
    if not text:
        raise ValueError("invalid runtime protocol: output must be non-empty")
    return text
