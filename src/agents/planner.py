"""Planner node: target → a 3–5 sub-question research plan.

This is a single structured LLM call, not an agent — it runs once, has no
tools, and makes no control-flow decisions. Its output is the contract the
human approves before any searching or spending happens, so the questions
must be answerable from public web sources and scoped to the user's goal.
"""

from pydantic import BaseModel, Field

from src import config
from src.schemas import BudgetState, ResearchPlan, ResearchTarget, SubQuestion
from src.utils.llm import generate

_SYSTEM = """You are the planning step of a market/product research agent used by \
a senior product manager preparing for strategy interviews and loop presentations.

Given a research target and the PM's goal, produce {min_q}-{max_q} sub-questions \
that, answered together, give a grounded view of the landscape. Rules:
- Each sub-question must be answerable from public web sources (news, filings, \
docs, analyst posts) — not from speculation.
- Cover distinct angles; no overlapping questions. Default coverage: what the \
product/company is and its model, market size and growth, competitive landscape, \
recent strategic moves, and headwinds/risks — adapted to the stated goal and \
focus areas.
- Phrase questions to seek FACTS (numbers, named competitors, dated events), \
not opinions. The PM brings the strategy; you gather the landscape.
- rationale = one sentence on why this question matters for the PM's goal."""


class _PlannedQuestion(BaseModel):
    """LLM-facing shape — IDs and status are ours to assign, not the model's."""

    question: str
    rationale: str


class _PlannerOutput(BaseModel):
    approach_note: str = Field(
        description="One short paragraph: the chosen research angles and why"
    )
    sub_questions: list[_PlannedQuestion] = Field(
        min_length=config.MIN_SUB_QUESTIONS, max_length=config.MAX_SUB_QUESTIONS
    )


def make_plan(target: ResearchTarget, budget: BudgetState) -> ResearchPlan:
    """One budget-counted Gemini call producing the human-reviewable plan."""
    prompt = (
        f"Research target: {target.name} ({target.kind.value})\n"
        f"PM's goal: {target.goal}\n"
        f"Focus areas: {', '.join(target.focus_areas) or 'none specified'}\n\n"
        f"Produce the research plan."
    )

    output: _PlannerOutput = generate(
        budget,
        prompt,
        system_instruction=_SYSTEM.format(
            min_q=config.MIN_SUB_QUESTIONS, max_q=config.MAX_SUB_QUESTIONS
        ),
        response_schema=_PlannerOutput,
        temperature=0.4,
    )

    return ResearchPlan(
        approach_note=output.approach_note,
        sub_questions=[
            SubQuestion(question=q.question, rationale=q.rationale)
            for q in output.sub_questions
        ],
    )
