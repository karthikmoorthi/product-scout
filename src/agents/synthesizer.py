"""Synthesizer node: gathered Evidence → a drafted Brief.

One structured LLM call (not an agent — no tools, no control flow). The
grounding contract is mechanical, not aspirational:

  - The prompt contains ONLY the evidence snippets; the system prompt
    forbids outside knowledge, and the eval layer then verifies
    entailment claim-by-claim anyway.
  - The model cites evidence by the IDs we printed in the prompt. Claims
    citing unknown IDs are dropped here — a claim that cannot point at
    real fetched text never reaches the eval layer, let alone the report.
  - If the budget can't even afford the synthesis call (it should always
    be able to, thanks to the loop's reserve — see BudgetState), we fall
    back to a no-LLM skeleton brief rather than failing the run.

The Brief always ends with Open Strategic Questions: the agent structures
the landscape, the PM brings the strategy.
"""

from pydantic import BaseModel, Field

from src.schemas import Brief, BriefSection, Claim, SessionState
from src.utils.llm import BudgetExceededError, generate

_SYSTEM = """You are the synthesis step of a market-research agent. Write a strategy \
brief for a senior product manager, composed EXCLUSIVELY from the evidence snippets \
provided in the prompt.

HARD RULES:
- Every claim must be fully supported by the evidence snippets whose ids you put in \
its evidence_ids. If the evidence doesn't establish a fact, the brief doesn't say it. \
NEVER use your own knowledge, even when you are sure.
- Claims are atomic: ONE verifiable factual statement each (a number, a dated event, \
a named competitor/relationship). 3-6 claims per section.
- framing: at most one sentence of connective setup per section, introducing NO facts.
- summary: a 2-4 sentence thesis-style synthesis of what the evidence shows.
- open_questions: 3-6 sharp strategic questions the PM should reason through — \
unresolved tensions the evidence surfaces. You NEVER make recommendations.
- Organize sections around the research plan's themes. If evidence is thin on a \
theme, say so in that section's framing rather than padding."""


class _LLMClaim(BaseModel):
    text: str
    evidence_ids: list[str]


class _LLMSection(BaseModel):
    title: str
    framing: str = ""
    claims: list[_LLMClaim] = Field(default_factory=list)


class _DraftBrief(BaseModel):
    title: str
    summary: str
    sections: list[_LLMSection]
    open_questions: list[str] = Field(min_length=3, max_length=6)


def synthesize(session: SessionState) -> SessionState:
    assert session.plan is not None
    partial = session.budget.exhausted_reason is not None

    if not session.evidence:
        session.brief = _skeleton_brief(session, reason="no evidence was gathered")
        return session

    try:
        draft: _DraftBrief = generate(
            session.budget,
            _build_prompt(session),
            system_instruction=_SYSTEM,
            response_schema=_DraftBrief,
            temperature=0.3,
        )
    except BudgetExceededError:
        # Loop reserve should prevent this; degrade rather than fail anyway.
        session.brief = _skeleton_brief(session, reason="budget exhausted before synthesis")
        return session

    known_ids = {e.id for e in session.evidence}
    sections: list[BriefSection] = []
    for sec in draft.sections:
        claims = []
        for c in sec.claims:
            valid_ids = [i for i in c.evidence_ids if i in known_ids]
            if valid_ids:  # a claim with no real backing evidence cannot exist
                claims.append(Claim(text=c.text, evidence_ids=valid_ids))
        sections.append(
            BriefSection(title=sec.title, narrative=sec.framing, claims=claims)
        )

    session.brief = Brief(
        title=draft.title,
        summary=draft.summary,
        sections=sections,
        open_questions=draft.open_questions,
        partial=partial,
    )
    return session


def _build_prompt(session: SessionState) -> str:
    assert session.plan is not None
    plan_rows = [
        f"- [{sq.status.value}] {sq.question}" for sq in session.plan.sub_questions
    ]
    ev_blocks = []
    sq_by_id = {sq.id: sq for sq in session.plan.sub_questions}
    for ev in session.evidence:
        sq = sq_by_id.get(ev.sub_question_id)
        ev_blocks.append(
            f"[{ev.id}] (theme: {sq.question if sq else 'unknown'} | "
            f"source: {ev.source_title or ev.source_url} | "
            f"published: {ev.published or 'unknown'})\n{ev.snippet}"
        )
    note = ""
    if session.budget.exhausted_reason:
        note = (
            "\nNOTE: research stopped early on budget — coverage is incomplete; "
            "be explicit about gaps.\n"
        )
    return (
        f"Target: {session.target.name} ({session.target.kind.value})\n"
        f"PM's goal: {session.target.goal}\n\n"
        f"Research plan:\n" + "\n".join(plan_rows) + "\n"
        + note
        + f"\nEVIDENCE ({len(session.evidence)} snippets — the only permitted source "
        f"of facts):\n\n" + "\n\n".join(ev_blocks)
    )


def _skeleton_brief(session: SessionState, reason: str) -> Brief:
    """No-LLM fallback so a budget-starved run still yields an artifact:
    no claims (nothing grounded to say), open questions from the plan."""
    assert session.plan is not None
    return Brief(
        title=f"{session.target.name} — research brief (incomplete)",
        summary=f"This brief could not be synthesized: {reason}. "
        "The research plan below is preserved as open questions.",
        sections=[],
        open_questions=[sq.question for sq in session.plan.sub_questions],
        partial=True,
    )
