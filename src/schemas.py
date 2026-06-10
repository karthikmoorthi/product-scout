"""All Product Scout state, as Pydantic models. No raw dicts cross node
boundaries — every workflow node takes and returns typed state, and the
whole session serializes to one JSON file in history/.

Model map (top-down):

    SessionState                 ← the single source of truth, persisted per run
    ├── ResearchTarget           ← what the user asked to scout
    ├── ResearchPlan             ← planner output, gated on human approval
    │   └── SubQuestion[]        ← units of work for the research loop
    ├── Evidence[]               ← grounded snippets; the ONLY raw material
    │                              the synthesizer may draw from
    ├── Brief                    ← synthesized output
    │   └── BriefSection[] → Claim[]  ← atomic, individually cited statements
    ├── EvalReport               ← claim verification + deterministic checks
    └── BudgetState              ← running spend vs. caps
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field

from src import config


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _new_id() -> str:
    return uuid.uuid4().hex[:10]


# ═══════════════════════════════════════════════════════════════════════
# Input
# ═══════════════════════════════════════════════════════════════════════

class TargetKind(str, Enum):
    COMPANY = "company"
    PRODUCT = "product"
    DOMAIN = "domain"


class ResearchTarget(BaseModel):
    """What the user wants scouted, captured from the Streamlit input form."""

    name: str = Field(description="Company, product, or domain to research")
    kind: TargetKind = TargetKind.COMPANY
    goal: str = Field(
        description="Why this research exists, e.g. 'strategy interview at X' "
        "or 'seed market research for a loop presentation'"
    )
    focus_areas: list[str] = Field(
        default_factory=list,
        description="Optional angles the user wants emphasized "
        "(e.g. 'monetization', 'competitive moats')",
    )


# ═══════════════════════════════════════════════════════════════════════
# Plan (outer workflow — human-gated)
# ═══════════════════════════════════════════════════════════════════════

class SubQuestionStatus(str, Enum):
    PENDING = "pending"          # not yet researched
    SUFFICIENT = "sufficient"    # loop judged evidence adequate
    EXHAUSTED = "exhausted"      # loop gave up (no good sources / budget)


class SubQuestion(BaseModel):
    """One unit of work for the research loop. The loop picks a pending
    sub-question, searches, reads, extracts evidence, and assesses
    sufficiency — flipping status when done."""

    id: str = Field(default_factory=_new_id)
    question: str
    rationale: str = Field(description="Why this matters for the user's goal")
    status: SubQuestionStatus = SubQuestionStatus.PENDING


class ResearchPlan(BaseModel):
    """Planner output. Nothing downstream runs until a human approves it —
    this is the workflow's hard interrupt, not a soft confirmation."""

    sub_questions: list[SubQuestion] = Field(
        min_length=config.MIN_SUB_QUESTIONS, max_length=config.MAX_SUB_QUESTIONS
    )
    approach_note: str = Field(
        default="",
        description="One-paragraph planner explanation of the chosen angles",
    )
    approved_at: datetime | None = None

    @property
    def approved(self) -> bool:
        return self.approved_at is not None


# ═══════════════════════════════════════════════════════════════════════
# Evidence (grounding — non-negotiable)
# ═══════════════════════════════════════════════════════════════════════

class Evidence(BaseModel):
    """A snippet of FETCHED text tied to a real URL. The synthesizer is
    only ever shown Evidence objects — never asked to recall facts — so
    every claim in the brief traces back to one of these."""

    id: str = Field(default_factory=_new_id)
    sub_question_id: str
    snippet: str = Field(description="Verbatim or lightly-trimmed fetched text")
    source_url: str
    source_title: str = ""
    published: str | None = Field(
        default=None, description="Publish date as reported by the source, if any"
    )
    fetched_at: datetime = Field(default_factory=_now)


# ═══════════════════════════════════════════════════════════════════════
# Brief (synthesis output)
# ═══════════════════════════════════════════════════════════════════════

class ClaimVerdict(str, Enum):
    UNVERIFIED = "unverified"    # not yet checked by the eval layer
    SUPPORTED = "supported"      # entailed by its cited evidence text
    UNSUPPORTED = "unsupported"  # failed verification → strip or flag


class Claim(BaseModel):
    """An atomic factual statement in the brief. Carries its own citations
    so the eval layer can verify entailment claim-by-claim, and the HTML
    renderer can attach inline citations."""

    id: str = Field(default_factory=_new_id)
    text: str
    evidence_ids: list[str] = Field(
        min_length=1, description="Backing Evidence — a claim with no source cannot exist"
    )
    verdict: ClaimVerdict = ClaimVerdict.UNVERIFIED


class BriefSection(BaseModel):
    title: str
    claims: list[Claim] = Field(default_factory=list)
    narrative: str = Field(
        default="",
        description="Section prose composed from this section's claims",
    )


class Brief(BaseModel):
    """The strategy brief. Always ends with open_questions — the agent
    gathers and structures the landscape; the user brings the strategy."""

    title: str
    summary: str = Field(description="Thesis-style summary block")
    sections: list[BriefSection] = Field(default_factory=list)
    open_questions: list[str] = Field(
        default_factory=list,
        description="Open Strategic Questions — mandatory closing section; "
        "the brief never ships finished recommendations",
    )
    partial: bool = Field(
        default=False,
        description="True when the budget stopped research early — rendered "
        "as 'Partial — budget reached' in the report",
    )


# ═══════════════════════════════════════════════════════════════════════
# Eval layer
# ═══════════════════════════════════════════════════════════════════════

class DeterministicCheck(BaseModel):
    name: str       # e.g. "all citation URLs in gathered evidence"
    passed: bool
    detail: str = ""


class EvalReport(BaseModel):
    """Output of the post-draft verification pass: LLM entailment checks
    per claim plus deterministic structural checks."""

    claims_total: int = 0
    claims_supported: int = 0
    claims_unsupported: int = 0
    citation_precision: float | None = Field(
        default=None, description="claims_supported / claims_total"
    )
    deterministic_checks: list[DeterministicCheck] = Field(default_factory=list)
    repair_rounds_used: int = 0  # bounded at 1


# ═══════════════════════════════════════════════════════════════════════
# Budget
# ═══════════════════════════════════════════════════════════════════════

class BudgetState(BaseModel):
    """Running spend vs. caps for one research run. Checked BEFORE every
    LLM call, search, and loop step — if the next action would exceed any
    cap, the loop stops and synthesis proceeds with evidence so far.

    Caps are snapshotted from config at session creation so a session
    replays consistently even if config changes later.
    """

    max_usd: float = config.MAX_USD
    max_llm_calls: int = config.MAX_LLM_CALLS
    max_searches: int = config.MAX_SEARCHES
    max_loop_steps: int = config.MAX_LOOP_STEPS

    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    searches: int = 0
    loop_steps: int = 0

    exhausted_reason: str | None = Field(
        default=None, description="Which cap tripped, set when research stops early"
    )

    @property
    def spent_usd(self) -> float:
        return (
            self.input_tokens / 1e6 * config.PRICE_PER_1M_INPUT
            + self.output_tokens / 1e6 * config.PRICE_PER_1M_OUTPUT
        )

    @property
    def remaining_usd(self) -> float:
        return max(self.max_usd - self.spent_usd, 0.0)

    def allows_llm_call(self) -> bool:
        return self.llm_calls < self.max_llm_calls and self.spent_usd < self.max_usd

    def allows_search(self) -> bool:
        return self.searches < self.max_searches and self.spent_usd < self.max_usd

    def allows_loop_step(self) -> bool:
        """Stricter than the other gates on purpose: the research loop
        stops while there is still budget left for synthesis + eval
        (config.SYNTHESIS_RESERVE_FRACTION / RESERVED_LLM_CALLS), so a
        budget-tripped run can still produce a partial, verified brief."""
        return (
            self.loop_steps < self.max_loop_steps
            and self.llm_calls < self.max_llm_calls - config.RESERVED_LLM_CALLS
            and self.spent_usd < self.max_usd * (1 - config.SYNTHESIS_RESERVE_FRACTION)
        )

    def record_llm_usage(self, input_tokens: int, output_tokens: int) -> None:
        self.llm_calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens


# ═══════════════════════════════════════════════════════════════════════
# Session (the whole run)
# ═══════════════════════════════════════════════════════════════════════

class Phase(str, Enum):
    """Outer workflow phases. AWAITING_APPROVAL is the human-in-the-loop
    gate: the workflow cannot advance past it programmatically — only
    approve_plan() (wired to the Streamlit Approve button) moves it."""

    INPUT = "input"
    PLANNING = "planning"
    AWAITING_APPROVAL = "awaiting_approval"
    RESEARCHING = "researching"
    SYNTHESIZING = "synthesizing"
    EVALUATING = "evaluating"
    REPORTING = "reporting"
    DONE = "done"
    FAILED = "failed"


class SessionState(BaseModel):
    """Single source of truth for one research run. Every workflow node
    reads and mutates this; it persists as history/<id>.json after each
    phase so a session survives Streamlit reruns and restarts."""

    id: str = Field(default_factory=_new_id)
    created_at: datetime = Field(default_factory=_now)
    phase: Phase = Phase.INPUT

    target: ResearchTarget
    plan: ResearchPlan | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    brief: Brief | None = None
    eval_report: EvalReport | None = None
    budget: BudgetState = Field(default_factory=BudgetState)

    report_html: str | None = Field(
        default=None, description="Final standalone HTML report, also exported to a file"
    )
    error: str | None = None

    def evidence_for(self, sub_question_id: str) -> list[Evidence]:
        return [e for e in self.evidence if e.sub_question_id == sub_question_id]
