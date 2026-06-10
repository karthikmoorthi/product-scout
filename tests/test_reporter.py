"""Reporter tests: faithful, escaped rendering of verified state.

The renderer is deterministic, so these assert directly on the HTML:
citations link to numbered sources, warning labels (partial banner,
unverified tags, stale flags) appear exactly when state says so, and
hostile snippet text cannot inject markup.
"""

from datetime import datetime, timedelta, timezone

import pytest

from src import workflow
from src.agents import reporter
from src.schemas import (
    Brief,
    BriefSection,
    Claim,
    ClaimVerdict,
    EvalReport,
    Evidence,
    Phase,
    ResearchPlan,
    ResearchTarget,
    SessionState,
    SubQuestion,
)


def make_session(**brief_kwargs) -> SessionState:
    plan = ResearchPlan(
        sub_questions=[SubQuestion(question=f"q{i}", rationale="r") for i in range(3)],
        approved_at=datetime.now(timezone.utc),
    )
    s = SessionState(
        target=ResearchTarget(name="TestCo", goal="goal"),
        plan=plan,
        phase=Phase.REPORTING,
    )
    s.evidence = [
        Evidence(
            sub_question_id=plan.sub_questions[0].id,
            snippet="fact one",
            source_url="https://example.com/one",
            source_title="Source One",
            published="2026-05-01",
        ),
        Evidence(
            sub_question_id=plan.sub_questions[1].id,
            snippet="fact two",
            source_url="https://example.com/two",
            source_title="Source Two",
            published=None,
        ),
    ]
    claims = [
        Claim(text="claim one", evidence_ids=[s.evidence[0].id],
              verdict=ClaimVerdict.SUPPORTED),
        Claim(text="claim two", evidence_ids=[s.evidence[1].id],
              verdict=ClaimVerdict.UNVERIFIED),
    ]
    s.brief = Brief(
        title="TestCo — Landscape",
        summary="The thesis.",
        sections=[BriefSection(title="Market", narrative="framing", claims=claims)],
        open_questions=["open q1", "open q2", "open q3"],
        **brief_kwargs,
    )
    s.eval_report = EvalReport(claims_total=2, claims_supported=1,
                               claims_unsupported=1, citation_precision=0.5)
    return s


@pytest.fixture(autouse=True)
def tmp_reports(monkeypatch, tmp_path):
    monkeypatch.setattr(reporter, "reports_dir", lambda: tmp_path)
    monkeypatch.setattr(workflow, "save_session", lambda s: None)
    return tmp_path


def test_report_renders_claims_with_citations_and_sources():
    html = reporter.build_html(make_session())
    assert "claim one" in html and "claim two" in html
    assert 'href="#src-1"' in html and 'id="src-1"' in html
    assert "Source One" in html and "https://example.com/one" in html
    # design language landmarks
    for marker in ("doc-label", "thesis", "section-title", "oneliner", "metric-card"):
        assert marker in html
    # mandatory closer
    assert "Open Strategic Questions" in html and "open q3" in html


def test_unverified_claims_are_visibly_flagged():
    html = reporter.build_html(make_session())
    assert ">unverified</span>" in html
    assert html.count(">unverified</span>") == 1  # only the unverified claim


def test_partial_banner_only_when_partial():
    assert "Partial — budget reached" not in reporter.build_html(make_session())
    s = make_session(partial=True)
    s.budget.exhausted_reason = "loop step cap"
    html = reporter.build_html(s)
    assert "Partial — budget reached" in html and "loop step cap" in html


def test_freshness_tags():
    s = make_session()
    old = (datetime.now(timezone.utc) - timedelta(days=900)).strftime("%Y-%m-%d")
    s.evidence[0].published = old      # cited by claim one → stale
    html = reporter.build_html(s)
    assert ">stale</span>" in html
    assert ">undated</span>" in html   # evidence two has no publish date


def test_hostile_text_is_escaped():
    s = make_session()
    s.brief.sections[0].claims[0].text = '<script>alert("x")</script>'
    s.evidence[0].source_title = "<img src=x onerror=y>"
    html = reporter.build_html(s)
    assert "<script>alert" not in html
    assert "&lt;script&gt;" in html
    assert "<img src=x" not in html


def test_sources_numbered_in_first_citation_order_and_deduped():
    s = make_session()
    # second claim also cites evidence from source one — must not renumber
    s.brief.sections[0].claims[1].evidence_ids.append(s.evidence[0].id)
    html = reporter.build_html(s)
    assert html.count('id="src-1"') == 1 and html.count('id="src-2"') == 1
    assert html.index("Source One") < html.index("Source Two")


def test_workflow_report_node_completes_session(tmp_reports):
    s = make_session()
    s = workflow.advance(s)
    assert s.phase == Phase.DONE and s.error is None
    assert s.report_html and s.report_html.startswith("<!DOCTYPE html>")
    assert (tmp_reports / f"{s.id}.html").exists()
    # zero LLM calls / searches consumed by rendering
    assert s.budget.llm_calls == 0 and s.budget.searches == 0
