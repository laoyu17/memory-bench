from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass
from typing import Any

FLOAT_PATTERN = re.compile(r"([01](?:\.\d+)?)")


@dataclass(slots=True)
class JudgeResult:
    rule_score: float
    llm_score: float | None
    final_score: float
    agreement: bool
    rationale: str


class HybridJudge:
    def __init__(
        self,
        *,
        mode: str,
        agreement_threshold: float,
        agreement_tolerance: float = 0.2,
        openai_config: dict[str, Any] | None = None,
        enable_online: bool = True,
    ) -> None:
        if mode not in {"rule", "hybrid"}:
            raise ValueError(f"unsupported judge mode: {mode}")

        self.mode = mode
        self.agreement_threshold = _clamp(agreement_threshold)
        self.agreement_tolerance = max(0.0, agreement_tolerance)
        self._online_enabled = False
        self._llm_adapter: Any | None = None

        if mode == "hybrid" and enable_online:
            self._llm_adapter = _try_create_openai_adapter(openai_config or {})
            self._online_enabled = self._llm_adapter is not None

    def evaluate(
        self,
        *,
        final_answer: str,
        expected_facts: list[str],
        hard_constraints: list[str],
        memory_hits: float,
        constraint_violations: int,
        contradictions: int,
        sample_id: str,
    ) -> JudgeResult:
        rule_score = _rule_score(
            memory_hits=memory_hits,
            constraint_violations=constraint_violations,
            contradictions=contradictions,
        )
        llm_score: float | None = None
        rationale = "rule_only"

        if self.mode == "hybrid":
            llm_score, rationale = self._score_with_llm(
                final_answer=final_answer,
                expected_facts=expected_facts,
                hard_constraints=hard_constraints,
                sample_id=sample_id,
            )

        final_score = rule_score if llm_score is None else (rule_score + llm_score) / 2
        agreement = (
            True
            if llm_score is None
            else abs(rule_score - llm_score) <= self.agreement_tolerance
        )
        return JudgeResult(
            rule_score=rule_score,
            llm_score=llm_score,
            final_score=_clamp(final_score),
            agreement=agreement,
            rationale=rationale,
        )

    def summarize(self, results: list[JudgeResult]) -> dict[str, Any]:
        if not results:
            return {
                "judge_mode": self.mode,
                "judge_agreement_rate": 1.0,
                "judge_llm_coverage_rate": 0.0,
                "judge_agreement_threshold": self.agreement_threshold,
                "judge_online_gate_applied": False,
            }

        total = len(results)
        llm_results = [item for item in results if item.llm_score is not None]
        llm_used = len(llm_results)
        llm_coverage = llm_used / total
        if llm_used > 0:
            agreements = sum(1 for item in llm_results if item.agreement)
            agreement_rate = agreements / llm_used
        else:
            agreement_rate = 0.0 if self.mode == "hybrid" else 1.0

        return {
            "judge_mode": self.mode,
            "judge_agreement_rate": agreement_rate,
            "judge_llm_coverage_rate": llm_coverage,
            "judge_agreement_threshold": self.agreement_threshold,
            "judge_online_gate_applied": (
                self.mode == "hybrid" and self._online_enabled and llm_used > 0
            ),
        }

    def _score_with_llm(
        self,
        *,
        final_answer: str,
        expected_facts: list[str],
        hard_constraints: list[str],
        sample_id: str,
    ) -> tuple[float | None, str]:
        if self._llm_adapter is None:
            return None, "llm_unavailable_fallback_rule"

        system = (
            "You are a strict evaluator for multi-turn memory tasks. "
            "Return JSON only: {\"score\": <0..1>, \"rationale\": \"...\"}."
        )
        user = {
            "sample_id": sample_id,
            "expected_facts": expected_facts,
            "hard_constraints": hard_constraints,
            "final_answer": final_answer,
        }

        try:
            raw = self._llm_adapter.generate(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
                ],
                metadata={"task": "hybrid_judge"},
            )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"hybrid judge llm call failed, fallback to rule: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return None, "llm_error_fallback_rule"

        parsed = _parse_score(raw)
        if parsed is None:
            return None, "llm_parse_fallback_rule"
        score, rationale = parsed
        return score, rationale


def _try_create_openai_adapter(config: dict[str, Any]) -> Any | None:
    try:
        from memory_bench.adapters.openai import OpenAICompatibleAdapter

        return OpenAICompatibleAdapter.from_config(config)
    except Exception:  # noqa: BLE001
        return None


def _rule_score(*, memory_hits: float, constraint_violations: int, contradictions: int) -> float:
    score = memory_hits
    score -= 0.2 * min(max(constraint_violations, 0), 3)
    score -= 0.25 * min(max(contradictions, 0), 3)
    return _clamp(score)


def _parse_score(raw_text: str) -> tuple[float, str] | None:
    text = raw_text.strip()
    if not text:
        return None

    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            score = payload.get("score")
            rationale = str(payload.get("rationale", "")).strip() or "llm_json"
            if isinstance(score, (int, float)):
                return _clamp(float(score)), rationale
    except json.JSONDecodeError:
        pass

    match = FLOAT_PATTERN.search(text)
    if not match:
        return None
    return _clamp(float(match.group(1))), "llm_text"


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))
