from __future__ import annotations

import pytest

from memory_bench.evaluators import runner as runner_module
from memory_bench.evaluators.judge import HybridJudge


def test_rule_judge_returns_rule_only_result() -> None:
    judge = HybridJudge(
        mode="rule",
        agreement_threshold=0.85,
        enable_online=False,
    )
    result = judge.evaluate(
        final_answer="favorite_drink=oat_latte",
        expected_facts=["favorite_drink=oat_latte"],
        hard_constraints=[],
        memory_hits=1.0,
        constraint_violations=0,
        contradictions=0,
        sample_id="sample-1",
    )

    assert result.rule_score == 1.0
    assert result.llm_score is None
    assert result.final_score == 1.0
    assert result.agreement is True
    assert result.rationale == "rule_only"


def test_hybrid_judge_fallback_without_llm() -> None:
    judge = HybridJudge(
        mode="hybrid",
        agreement_threshold=0.85,
        openai_config={},
        enable_online=True,
    )
    result = judge.evaluate(
        final_answer="answer",
        expected_facts=["project=atlas"],
        hard_constraints=["forbidden_word=sorry"],
        memory_hits=0.0,
        constraint_violations=1,
        contradictions=0,
        sample_id="sample-2",
    )

    assert result.llm_score is None
    assert result.rationale == "llm_unavailable_fallback_rule"
    assert result.agreement is True


def test_hybrid_judge_with_stub_llm_and_summary() -> None:
    class _StubLLM:
        def generate(self, messages, *, metadata=None):  # type: ignore[no-untyped-def]
            _ = messages
            _ = metadata
            return '{"score": 0.8, "rationale": "consistent"}'

    judge = HybridJudge(
        mode="hybrid",
        agreement_threshold=0.85,
        agreement_tolerance=0.3,
        enable_online=False,
    )
    judge._llm_adapter = _StubLLM()  # type: ignore[attr-defined]
    judge._online_enabled = True  # type: ignore[attr-defined]

    r1 = judge.evaluate(
        final_answer="favorite_drink=oat_latte",
        expected_facts=["favorite_drink=oat_latte"],
        hard_constraints=[],
        memory_hits=1.0,
        constraint_violations=0,
        contradictions=0,
        sample_id="sample-3",
    )
    r2 = judge.evaluate(
        final_answer="project=atlas",
        expected_facts=["project=atlas"],
        hard_constraints=[],
        memory_hits=0.6,
        constraint_violations=0,
        contradictions=0,
        sample_id="sample-4",
    )

    summary = judge.summarize([r1, r2])
    assert r1.llm_score == 0.8
    assert r1.agreement is True
    assert summary["judge_mode"] == "hybrid"
    assert summary["judge_online_gate_applied"] is True
    assert summary["judge_llm_coverage_rate"] == 1.0
    assert 0.0 <= summary["judge_agreement_rate"] <= 1.0


def test_hybrid_judge_parse_fallback_not_counted_as_effective_coverage() -> None:
    class _StubLLM:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages, *, metadata=None):  # type: ignore[no-untyped-def]
            _ = messages
            _ = metadata
            self.calls += 1
            if self.calls == 1:
                return "not-a-score"
            return '{"score": 1.0, "rationale": "valid"}'

    judge = HybridJudge(
        mode="hybrid",
        agreement_threshold=0.85,
        agreement_tolerance=0.2,
        enable_online=False,
    )
    judge._llm_adapter = _StubLLM()  # type: ignore[attr-defined]
    judge._online_enabled = True  # type: ignore[attr-defined]

    r1 = judge.evaluate(
        final_answer="favorite_drink=oat_latte",
        expected_facts=["favorite_drink=oat_latte"],
        hard_constraints=[],
        memory_hits=1.0,
        constraint_violations=0,
        contradictions=0,
        sample_id="sample-parse-fail",
    )
    r2 = judge.evaluate(
        final_answer="project=atlas",
        expected_facts=["project=atlas"],
        hard_constraints=[],
        memory_hits=1.0,
        constraint_violations=0,
        contradictions=0,
        sample_id="sample-valid",
    )

    summary = judge.summarize([r1, r2])
    assert r1.llm_score is None
    assert r1.rationale == "llm_parse_fallback_rule"
    assert summary["judge_llm_coverage_rate"] == 0.5
    assert summary["judge_agreement_rate"] == 1.0
    assert summary["judge_online_gate_applied"] is True


def test_hybrid_judge_parse_all_failed_does_not_apply_online_gate() -> None:
    class _StubLLM:
        def generate(self, messages, *, metadata=None):  # type: ignore[no-untyped-def]
            _ = messages
            _ = metadata
            return "not-a-score"

    judge = HybridJudge(
        mode="hybrid",
        agreement_threshold=0.85,
        enable_online=False,
    )
    judge._llm_adapter = _StubLLM()  # type: ignore[attr-defined]
    judge._online_enabled = True  # type: ignore[attr-defined]

    result = judge.evaluate(
        final_answer="answer",
        expected_facts=["project=atlas"],
        hard_constraints=[],
        memory_hits=0.5,
        constraint_violations=0,
        contradictions=0,
        sample_id="sample-parse-all-fail",
    )
    summary = judge.summarize([result])

    assert result.llm_score is None
    assert result.rationale == "llm_parse_fallback_rule"
    assert summary["judge_llm_coverage_rate"] == 0.0
    assert summary["judge_agreement_rate"] == 0.0
    assert summary["judge_online_gate_applied"] is False


def test_create_judge_online_gate_decoupled_from_main_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, bool] = {}

    class _SpyJudge:
        def __init__(
            self,
            *,
            mode: str,
            agreement_threshold: float,
            agreement_tolerance: float,
            openai_config: dict[str, object] | None,
            enable_online: bool,
        ) -> None:
            _ = mode
            _ = agreement_threshold
            _ = agreement_tolerance
            _ = openai_config
            captured["enable_online"] = enable_online

    monkeypatch.setattr(runner_module, "HybridJudge", _SpyJudge)
    runner_module._create_judge(
        benchmark_config={
            "evaluation": {
                "judge": {
                    "default_mode": "hybrid",
                    "agreement_threshold": 0.85,
                    "agreement_tolerance": 0.2,
                },
                "gate_policy": {"online_optional": True},
            },
            "adapter": {"openai": {}},
        },
        adapter_name="mock",
        explicit_mode=None,
    )

    assert captured["enable_online"] is True


def test_online_gate_can_block_when_effective_agreement_below_threshold() -> None:
    class _StubLLM:
        def generate(self, messages, *, metadata=None):  # type: ignore[no-untyped-def]
            _ = messages
            _ = metadata
            return '{"score": 0.0, "rationale": "disagree"}'

    judge = HybridJudge(
        mode="hybrid",
        agreement_threshold=0.85,
        agreement_tolerance=0.2,
        enable_online=False,
    )
    judge._llm_adapter = _StubLLM()  # type: ignore[attr-defined]
    judge._online_enabled = True  # type: ignore[attr-defined]

    result = judge.evaluate(
        final_answer="favorite_drink=oat_latte",
        expected_facts=["favorite_drink=oat_latte"],
        hard_constraints=[],
        memory_hits=1.0,
        constraint_violations=0,
        contradictions=0,
        sample_id="sample-block",
    )
    summary = judge.summarize([result])

    with pytest.raises(ValueError, match="judge agreement gate failed"):
        runner_module._enforce_judge_gate(summary)
