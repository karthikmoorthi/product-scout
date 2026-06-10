"""Synthesizer + eval layer tests with the LLM stubbed out.

Properties proved: claims citing unknown evidence are dropped at
synthesis; partial flags propagate; the verifier's verdicts strip
unsupported claims after one bounded repair round; budget exhaustion
degrades to flagged-not-stripped; deterministic checks catch uncovered
sub-questions and dead URLs.
"""

from datetime import datetime, timezone

import pytest

from src import workflow
from src.agents import evaluator, synthesizer
from src.schemas import (
    Brief,
    BriefSection,
    Claim,
    ClaimVerdict,
    Evidence,
    Phase,
    ResearchPlan,
    ResearchTarget,
    SessionState,
    SubQuestion,
)
from src.utils.llm import BudgetExceededError


def make_session(phase: Phase = Phase.SYNTHESIZING) -> SessionState:
    plan = ResearchPlan(
        sub_questions=[SubQuestion(question=f"q{i}", rationale="r") for i in range(3)],
        approved_at=datetime.now(timezone.utc),
    )
    s = SessionState(
        target=ResearchTarget(name="TestCo", goal="test goal"),
        plan=plan,
        phase=phase,
    )
    for i, sq in enumerate(plan.sub_questions):
        s.evidence.append(
            Evidence(
                sub_question_id=sq.id,
                snippet=f"fact {i}",
                source_url=f"https://example.com/{i}",
                source_title=f"Source {i}",
            )
        )
    return s


class SeqLLM:
    """Pops queued responses in order; enforces the same budget gate."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = 0

    def __call__(self, budget, prompt, *, system_instruction=None,
                 response_schema=None, temperature=0.3):
        if not budget.allows_llm_call():
            raise BudgetExceededError("cap")
        budget.record_llm_usage(500, 100)
        self.calls += 1
        return self.responses.pop(0)


@pytest.fixture(autouse=True)
def no_disk_or_network(monkeypatch):
    monkeypatch.setattr(workflow, "save_session", lambda s: None)
    monkeypatch.setattr(evaluator, "_url_resolves", lambda url: True)


# ─── Synthesizer ─────────────────────────────────────────────────────────

def make_draft(session, extra_claim_ids=None):
    real_id = session.evidence[0].id
    return synthesizer._DraftBrief(
        title="TestCo Brief",
        summary="The thesis.",
        sections=[
            synthesizer._LLMSection(
                title="Landscape",
                framing="What the evidence shows.",
                claims=[
                    synthesizer._LLMClaim(text="grounded", evidence_ids=[real_id]),
                    synthesizer._LLMClaim(
                        text="hallucinated citation",
                        evidence_ids=extra_claim_ids or ["not-a-real-id"],
                    ),
                ],
            )
        ],
        open_questions=["oq1", "oq2", "oq3"],
    )


def test_synthesizer_drops_claims_with_unknown_evidence(monkeypatch):
    s = make_session()
    monkeypatch.setattr(synthesizer, "generate", SeqLLM(make_draft(s)))
    s = synthesizer.synthesize(s)

    claims = [c for sec in s.brief.sections for c in sec.claims]
    assert [c.text for c in claims] == ["grounded"]
    assert not s.brief.partial
    assert len(s.brief.open_questions) == 3


def test_synthesizer_sets_partial_when_budget_tripped(monkeypatch):
    s = make_session()
    s.budget.exhausted_reason = "loop step cap"
    monkeypatch.setattr(synthesizer, "generate", SeqLLM(make_draft(s)))
    assert synthesizer.synthesize(s).brief.partial


def test_synthesizer_skeleton_on_zero_evidence(monkeypatch):
    def must_not_call(*a, **k):
        raise AssertionError("LLM must not be called with zero evidence")

    monkeypatch.setattr(synthesizer, "generate", must_not_call)
    s = make_session()
    s.evidence = []
    s = synthesizer.synthesize(s)

    assert s.brief is not None and s.brief.partial
    assert s.brief.sections == []
    assert s.brief.open_questions == [sq.question for sq in s.plan.sub_questions]


def test_synthesizer_skeleton_when_budget_blocks_call(monkeypatch):
    s = make_session()
    s.budget.max_llm_calls = 0
    monkeypatch.setattr(synthesizer, "generate", SeqLLM())  # gate trips before pop
    s = synthesizer.synthesize(s)
    assert s.brief is not None and s.brief.partial and s.brief.sections == []


# ─── Evaluator ───────────────────────────────────────────────────────────

def session_with_brief() -> SessionState:
    s = make_session(Phase.EVALUATING)
    s.brief = Brief(
        title="B",
        summary="S",
        sections=[
            BriefSection(
                title="Sec",
                claims=[
                    Claim(text="claim ok", evidence_ids=[s.evidence[0].id]),
                    Claim(text="claim fixable", evidence_ids=[s.evidence[1].id]),
                    Claim(text="claim bogus", evidence_ids=[s.evidence[2].id]),
                ],
            )
        ],
        open_questions=["oq"],
    )
    return s


def test_eval_verify_repair_strip_cycle(monkeypatch):
    s = session_with_brief()
    llm = SeqLLM(
        # pass 1: claim 0 supported, claims 1 & 2 unsupported
        evaluator._VerdictList(verdicts=[
            evaluator._Verdict(claim_index=0, supported=True),
            evaluator._Verdict(claim_index=1, supported=False),
            evaluator._Verdict(claim_index=2, supported=False),
        ]),
        # repair (indices relative to the failed list): rewrite one, drop one
        evaluator._RepairList(repairs=[
            evaluator._Repair(claim_index=0, action="rewrite", new_text="claim fixed"),
            evaluator._Repair(claim_index=1, action="drop"),
        ]),
        # re-verify the single rewritten claim
        evaluator._VerdictList(verdicts=[
            evaluator._Verdict(claim_index=0, supported=True),
        ]),
    )
    monkeypatch.setattr(evaluator, "generate", llm)
    s = evaluator.evaluate(s)

    remaining = [c for sec in s.brief.sections for c in sec.claims]
    assert [c.text for c in remaining] == ["claim ok", "claim fixed"]
    assert all(c.verdict == ClaimVerdict.SUPPORTED for c in remaining)
    r = s.eval_report
    assert (r.claims_total, r.claims_supported, r.claims_unsupported) == (3, 2, 1)
    assert r.citation_precision == round(2 / 3, 3)
    assert r.repair_rounds_used == 1 and llm.calls == 3


def test_eval_budget_blocked_flags_instead_of_strips(monkeypatch):
    s = session_with_brief()
    s.budget.max_llm_calls = 0
    monkeypatch.setattr(evaluator, "generate", SeqLLM())
    s = evaluator.evaluate(s)

    remaining = [c for sec in s.brief.sections for c in sec.claims]
    assert len(remaining) == 3  # nothing silently stripped
    assert all(c.verdict == ClaimVerdict.UNVERIFIED for c in remaining)
    failed = [c for c in s.eval_report.deterministic_checks if not c.passed]
    assert any("verification" in c.name.lower() for c in failed)


def test_eval_missing_verdict_is_conservative(monkeypatch):
    s = session_with_brief()
    llm = SeqLLM(
        evaluator._VerdictList(verdicts=[
            evaluator._Verdict(claim_index=0, supported=True),
            # claims 1 and 2 get no ruling → unsupported
        ]),
        evaluator._RepairList(repairs=[]),  # repair drops nothing, rewrites nothing
    )
    monkeypatch.setattr(evaluator, "generate", llm)
    s = evaluator.evaluate(s)
    remaining = [c for sec in s.brief.sections for c in sec.claims]
    assert [c.text for c in remaining] == ["claim ok"]


def test_eval_coverage_check_catches_uncovered_subquestion(monkeypatch):
    s = session_with_brief()
    # all claims cite evidence from sub-question 0 only
    sq0 = s.plan.sub_questions[0].id
    for ev in s.evidence:
        ev.sub_question_id = sq0
    llm = SeqLLM(
        evaluator._VerdictList(verdicts=[
            evaluator._Verdict(claim_index=i, supported=True) for i in range(3)
        ]),
    )
    monkeypatch.setattr(evaluator, "generate", llm)
    s = evaluator.evaluate(s)

    coverage = next(
        c for c in s.eval_report.deterministic_checks if "covered" in c.name
    )
    assert not coverage.passed and "q1" in coverage.detail


def test_eval_dead_url_check(monkeypatch):
    s = session_with_brief()
    monkeypatch.setattr(evaluator, "_url_resolves", lambda url: False)
    llm = SeqLLM(
        evaluator._VerdictList(verdicts=[
            evaluator._Verdict(claim_index=i, supported=True) for i in range(3)
        ]),
    )
    monkeypatch.setattr(evaluator, "generate", llm)
    s = evaluator.evaluate(s)

    url_check = next(c for c in s.eval_report.deterministic_checks if "URL" in c.name)
    assert not url_check.passed


def test_workflow_chain_synth_then_eval(monkeypatch):
    s = make_session(Phase.SYNTHESIZING)
    monkeypatch.setattr(synthesizer, "generate", SeqLLM(make_draft(s)))
    monkeypatch.setattr(
        evaluator,
        "generate",
        SeqLLM(
            evaluator._VerdictList(verdicts=[
                evaluator._Verdict(claim_index=0, supported=True)
            ])
        ),
    )
    s = workflow.advance(s)
    assert s.phase == Phase.EVALUATING and s.brief is not None
    s = workflow.advance(s)
    assert s.phase == Phase.REPORTING and s.eval_report is not None
    assert s.error is None
