"""Research loop — THE one genuine agent in Product Scout.

Each loop step is one act-observe cycle, two LLM calls:

    ┌─▶ DECIDE   (LLM) pick a pending sub-question + form a search query,
    │            given every sub-question's status, evidence count, and
    │            the gap note from its last attempt
    │   SEARCH   (Tavily, budget-gated)
    │   READ     fetch the top results' page text (requests/bs4, Tavily
    │            extract as JS-heavy fallback)
    │   EXTRACT+ (LLM) pull verbatim-ish snippets out of the fetched text
    │   ASSESS   and judge sufficiency: sufficient | needs_more | dead_end
    └── branch:  loop while pending sub-questions remain

This is agentic because the model chooses what to do next from what it
has observed. It is *bounded* because every step is fenced:
  - budget.allows_loop_step() / allows_search() / allows_llm_call() are
    checked BEFORE each action; any trip ends the loop immediately and
    research degrades gracefully (synthesis runs on evidence so far);
  - MAX_SEARCHES_PER_SUBQ stops the loop from spinning on one question.

Grounding mechanics worth defending: the extractor returns snippets keyed
by *page index*, and the URL/title/publish-date are attached by US from
the fetch record — the model never writes a URL, so it cannot invent one.
"""

from typing import Literal

from pydantic import BaseModel, Field

from src import config
from src.schemas import Evidence, SessionState, SubQuestion, SubQuestionStatus
from src.utils import fetch, search
from src.utils.llm import BudgetExceededError, generate
from src.utils.persistence import save_session

# ─── LLM-facing shapes (internal: IDs/URLs stay ours) ───────────────────

class _NextAction(BaseModel):
    reasoning: str = Field(description="One sentence: why this sub-question and query now")
    sub_question_id: str
    search_query: str


class _Snippet(BaseModel):
    page_index: int
    snippet: str = Field(
        description="Verbatim or near-verbatim factual text copied from that page"
    )


class _StepOutcome(BaseModel):
    snippets: list[_Snippet] = Field(default_factory=list)
    sufficiency: Literal["sufficient", "needs_more", "dead_end"]
    gap_note: str = Field(
        default="", description="What is still missing — steers the next query"
    )


_DECIDE_SYSTEM = """You drive the research loop of a market-research agent. Given the \
research target, the PM's goal, and the current state of every sub-question, choose \
ONE sub-question with status=pending to work on next and write ONE focused web search \
query for it.
- Prefer recent information; add a year or "latest"/"2026" when freshness matters.
- Use the gap note from the previous attempt to sharpen the query, and never repeat \
a past query verbatim.
- Good queries name concrete entities (companies, products, metrics), not abstractions."""

_EXTRACT_SYSTEM = """You are the evidence extractor of a market-research agent. You are \
given ONE sub-question and the fetched text of web pages, labeled [0], [1], ...

Extract 1-4 snippets that help answer the sub-question. HARD RULES:
- A snippet must be text actually present in a page (verbatim or near-verbatim trim). \
NEVER add facts from your own knowledge — if the pages don't contain it, it doesn't exist.
- Each snippet must be self-contained: named entities, numbers, dates — no dangling \
pronouns.
- page_index must reference the page the snippet came from.
- If the pages are irrelevant, return zero snippets.

Then judge sufficiency for this sub-question given ALL evidence collected so far \
(count shown) plus your new snippets:
- "sufficient": the question can now be answered with concrete, sourced facts.
- "needs_more": progress made or possible, but real gaps remain (say what, in gap_note).
- "dead_end": these pages are irrelevant and rephrasing is unlikely to help."""


# ─── The loop ────────────────────────────────────────────────────────────

def run_research(session: SessionState) -> SessionState:
    """Run the bounded research loop until every sub-question is resolved
    or a budget cap trips. Never raises on budget exhaustion — it returns
    whatever evidence exists so synthesis can proceed (partial brief)."""
    assert session.plan is not None and session.plan.approved
    budget = session.budget

    attempts: dict[str, int] = {}
    gap_notes: dict[str, str] = {}
    past_queries: list[str] = []

    while pending := _pending(session):
        if not budget.allows_loop_step():
            budget.exhausted_reason = (
                f"loop step cap: {budget.loop_steps}/{budget.max_loop_steps} steps, "
                f"spent ${budget.spent_usd:.4f} of ${budget.max_usd:.2f}"
            )
            break
        budget.loop_steps += 1

        try:
            action = _decide(session, pending, attempts, gap_notes, past_queries)
            # Guard the model's pick: an unknown ID falls back deterministically.
            sq = next((s for s in pending if s.id == action.sub_question_id), pending[0])
            past_queries.append(action.search_query)
            attempts[sq.id] = attempts.get(sq.id, 0) + 1

            results = search.search(budget, action.search_query)
            pages = _read_pages(results)

            if not any(p.content for p in pages):
                gap_notes[sq.id] = "search returned nothing readable; try a different angle"
            else:
                outcome = _extract_and_assess(session, sq, pages)
                _append_evidence(session, sq, pages, outcome.snippets)
                gap_notes[sq.id] = outcome.gap_note
                if outcome.sufficiency == "sufficient":
                    sq.status = SubQuestionStatus.SUFFICIENT
                elif outcome.sufficiency == "dead_end":
                    sq.status = SubQuestionStatus.EXHAUSTED

            # Deterministic per-question backstop: give up rather than spin.
            if (
                sq.status == SubQuestionStatus.PENDING
                and attempts[sq.id] >= config.MAX_SEARCHES_PER_SUBQ
            ):
                sq.status = SubQuestionStatus.EXHAUSTED

        except BudgetExceededError as exc:
            budget.exhausted_reason = str(exc)
            break

        save_session(session)  # progress survives a crash mid-loop

    return session


def _pending(session: SessionState) -> list[SubQuestion]:
    assert session.plan is not None
    return [s for s in session.plan.sub_questions if s.status == SubQuestionStatus.PENDING]


def _decide(
    session: SessionState,
    pending: list[SubQuestion],
    attempts: dict[str, int],
    gap_notes: dict[str, str],
    past_queries: list[str],
) -> _NextAction:
    assert session.plan is not None
    rows = []
    for sq in session.plan.sub_questions:
        rows.append(
            f"- id={sq.id} | status={sq.status.value} | "
            f"evidence={len(session.evidence_for(sq.id))} | "
            f"attempts={attempts.get(sq.id, 0)} | {sq.question}"
            + (f"\n  gap: {gap_notes[sq.id]}" if sq.id in gap_notes else "")
        )
    prompt = (
        f"Target: {session.target.name} ({session.target.kind.value})\n"
        f"PM's goal: {session.target.goal}\n\n"
        f"Sub-questions:\n" + "\n".join(rows) + "\n\n"
        f"Past queries (do not repeat): {past_queries or 'none'}\n\n"
        f"Pick one PENDING sub-question and write the next search query."
    )
    return generate(
        session.budget,
        prompt,
        system_instruction=_DECIDE_SYSTEM,
        response_schema=_NextAction,
        temperature=0.4,
    )


def _read_pages(results: list[search.SearchResult]) -> list[search.SearchResult]:
    """Fetch real page text for the top results; Tavily's extracted
    content stands in for JS-heavy pages. Returns results with .content
    replaced by the best available fetched text."""
    pages = []
    for result in results[: config.PAGES_PER_STEP]:
        text = fetch.fetch_text(result.url, fallback=result.content)
        pages.append(result.model_copy(update={"content": text}))
    return pages


def _extract_and_assess(
    session: SessionState, sq: SubQuestion, pages: list[search.SearchResult]
) -> _StepOutcome:
    blocks = [
        f"[{i}] {p.title or p.url}\nURL: {p.url}\nPublished: {p.published or 'unknown'}\n"
        f"TEXT: {p.content}"
        for i, p in enumerate(pages)
    ]
    prompt = (
        f"Sub-question: {sq.question}\n"
        f"(Why it matters: {sq.rationale})\n"
        f"Evidence snippets already collected for it: {len(session.evidence_for(sq.id))}\n\n"
        + "\n\n".join(blocks)
    )
    return generate(
        session.budget,
        prompt,
        system_instruction=_EXTRACT_SYSTEM,
        response_schema=_StepOutcome,
        temperature=0.2,
    )


def _append_evidence(
    session: SessionState,
    sq: SubQuestion,
    pages: list[search.SearchResult],
    snippets: list[_Snippet],
) -> None:
    """Turn extractor snippets into Evidence, attaching source metadata
    from OUR fetch records (the model only ever names a page index)."""
    # Dedupe per sub-question: the same fact may legitimately back two
    # different questions, but never twice for the same one.
    seen = {(e.sub_question_id, e.source_url, e.snippet[:120]) for e in session.evidence}
    for snip in snippets:
        if not (0 <= snip.page_index < len(pages)) or not snip.snippet.strip():
            continue
        page = pages[snip.page_index]
        text = snip.snippet.strip()[:800]
        if (sq.id, page.url, text[:120]) in seen:
            continue
        session.evidence.append(
            Evidence(
                sub_question_id=sq.id,
                snippet=text,
                source_url=page.url,
                source_title=page.title,
                published=page.published,
            )
        )
        seen.add((sq.id, page.url, text[:120]))
