"""Loop-mechanics tests with the LLM, search, and fetch stubbed out.

These prove the properties that matter — the loop terminates, every cap
stops it gracefully, statuses resolve, and evidence URLs can only come
from search results — without any API key or spend.
"""

from datetime import datetime, timezone

import pytest

from src import workflow
from src.agents import researcher
from src.schemas import (
    Phase,
    ResearchPlan,
    ResearchTarget,
    SessionState,
    SubQuestion,
    SubQuestionStatus,
)
from src.utils.llm import BudgetExceededError
from src.utils.search import SearchResult

FAKE_URL = "https://example.com/article"


def make_session(n_sq: int = 3) -> SessionState:
    plan = ResearchPlan(
        sub_questions=[SubQuestion(question=f"q{i}", rationale="r") for i in range(n_sq)],
        approved_at=datetime.now(timezone.utc),
    )
    return SessionState(
        target=ResearchTarget(name="TestCo", goal="test goal"),
        plan=plan,
        phase=Phase.RESEARCHING,
    )


class FakeLLM:
    """Stands in for llm.generate: enforces the same budget gate, returns
    a junk sub_question_id (exercising the fallback guard) and a fixed
    sufficiency verdict."""

    def __init__(self, sufficiency: str = "sufficient"):
        self.sufficiency = sufficiency

    def __call__(self, budget, prompt, *, system_instruction=None,
                 response_schema=None, temperature=0.3):
        if not budget.allows_llm_call():
            raise BudgetExceededError("llm cap")
        budget.record_llm_usage(1000, 200)
        if response_schema is researcher._NextAction:
            return researcher._NextAction(
                reasoning="r", sub_question_id="not-a-real-id", search_query="some query"
            )
        return researcher._StepOutcome(
            snippets=[researcher._Snippet(page_index=0, snippet="A grounded fact.")],
            sufficiency=self.sufficiency,
            gap_note="missing X",
        )


def fake_search(budget, query, max_results=4):
    if not budget.allows_search():
        raise BudgetExceededError("search cap")
    budget.searches += 1
    return [SearchResult(url=FAKE_URL, title="Article", content="c" * 1000)]


@pytest.fixture(autouse=True)
def stub_io(monkeypatch):
    monkeypatch.setattr(researcher.search, "search", fake_search)
    monkeypatch.setattr(researcher.fetch, "fetch_text", lambda url, fallback="": "t" * 1000)
    monkeypatch.setattr(researcher, "save_session", lambda s: None)
    monkeypatch.setattr(workflow, "save_session", lambda s: None)


def test_happy_path_resolves_all_subquestions(monkeypatch):
    monkeypatch.setattr(researcher, "generate", FakeLLM("sufficient"))
    s = make_session(3)
    s = researcher.run_research(s)

    assert all(sq.status == SubQuestionStatus.SUFFICIENT for sq in s.plan.sub_questions)
    assert s.budget.loop_steps == 3          # one step per sub-question
    assert len(s.evidence) == 3
    assert s.budget.exhausted_reason is None


def test_evidence_urls_come_only_from_search_results(monkeypatch):
    monkeypatch.setattr(researcher, "generate", FakeLLM("sufficient"))
    s = researcher.run_research(make_session(3))
    assert s.evidence and all(e.source_url == FAKE_URL for e in s.evidence)
    assert all(e.sub_question_id in {sq.id for sq in s.plan.sub_questions}
               for e in s.evidence)


def test_needs_more_hits_per_subq_backstop(monkeypatch):
    from src import config
    monkeypatch.setattr(researcher, "generate", FakeLLM("needs_more"))
    s = make_session(3)
    s = researcher.run_research(s)

    # never sufficient → each sub-question gets MAX_SEARCHES_PER_SUBQ tries, then EXHAUSTED
    assert all(sq.status == SubQuestionStatus.EXHAUSTED for sq in s.plan.sub_questions)
    assert s.budget.loop_steps == 3 * config.MAX_SEARCHES_PER_SUBQ


def test_dead_end_marks_exhausted_immediately(monkeypatch):
    monkeypatch.setattr(researcher, "generate", FakeLLM("dead_end"))
    s = researcher.run_research(make_session(3))
    assert all(sq.status == SubQuestionStatus.EXHAUSTED for sq in s.plan.sub_questions)
    assert s.budget.loop_steps == 3  # one step each — no retries on a dead end


def test_llm_cap_stops_loop_gracefully(monkeypatch):
    monkeypatch.setattr(researcher, "generate", FakeLLM("sufficient"))
    s = make_session(3)
    s.budget.max_llm_calls = 3  # enough for ~1.5 steps
    s = researcher.run_research(s)

    assert s.budget.exhausted_reason is not None
    assert s.budget.llm_calls <= 3  # never exceeded
    assert any(sq.status == SubQuestionStatus.PENDING for sq in s.plan.sub_questions)


def test_loop_step_cap_stops_loop(monkeypatch):
    monkeypatch.setattr(researcher, "generate", FakeLLM("sufficient"))
    s = make_session(3)
    s.budget.max_loop_steps = 1
    s = researcher.run_research(s)

    assert s.budget.loop_steps == 1
    assert "loop step cap" in s.budget.exhausted_reason


def test_search_cap_stops_loop(monkeypatch):
    monkeypatch.setattr(researcher, "generate", FakeLLM("needs_more"))
    s = make_session(3)
    s.budget.max_searches = 2
    s = researcher.run_research(s)

    assert s.budget.searches <= 2
    assert s.budget.exhausted_reason is not None


def test_usd_cap_stops_loop(monkeypatch):
    monkeypatch.setattr(researcher, "generate", FakeLLM("sufficient"))
    s = make_session(3)
    s.budget.max_usd = 0.000001  # planner already 'spent' this much after 1 call
    s = researcher.run_research(s)

    assert s.budget.exhausted_reason is not None
    assert s.budget.loop_steps <= 1


def test_workflow_advances_to_synthesizing_even_when_budget_trips(monkeypatch):
    monkeypatch.setattr(researcher, "generate", FakeLLM("sufficient"))
    s = make_session(3)
    s.budget.max_loop_steps = 1
    s = workflow.advance(s)

    # graceful degradation: research never fails the run, it hands off partial evidence
    assert s.phase == Phase.SYNTHESIZING
    assert s.error is None
