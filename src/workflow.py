"""The OUTER layer: a deterministic, plain-Python workflow.

    Plan → [Human Approves] → Research → Synthesize → Eval → HTML Report

Why this is a WORKFLOW and not an agent: the sequence of nodes is fixed
in code, right here in advance(). No model decides what happens next at
this level — Gemini fills in content inside nodes, but control flow is
ours. That determinism is what makes the human-approval gate and the
budget guarantees enforceable.

The ONE genuine agent lives INSIDE the research node (src/agents/
researcher.py): a bounded iterative loop where the model does choose its
next action (which sub-question, what query, search vs. fetch vs. stop)
based on what it has found so far. That loop is the only place control
flow is model-driven — and it is fenced by BudgetState on every step.

The human gate: advance() simply refuses to act on AWAITING_APPROVAL.
Because Streamlit reruns top-to-bottom and the session persists to JSON,
"pause indefinitely for a human" costs nothing — the run sits parked in
history/ until approve_plan() (the Approve button) moves the phase.
This interrupt/resume pattern is what a LangGraph checkpointer would
give us for free; plain Python keeps it legible for v1 (see README).
"""

from src.agents import evaluator, planner, reporter, researcher, synthesizer
from src.schemas import Phase, SessionState
from src.utils.persistence import save_session


def advance(session: SessionState) -> SessionState:
    """Run exactly one workflow node and persist the result.

    One node per call (rather than running to completion) so the
    Streamlit UI can re-render progress — and so the approval gate is
    structural: there is no code path from PLANNING to RESEARCHING that
    doesn't pass through a human clicking Approve.
    """
    node = _NODES.get(session.phase)
    if node is None:
        # INPUT (no target submitted yet), AWAITING_APPROVAL (human gate),
        # DONE, FAILED — nothing for the machine to do.
        return session

    try:
        session = node(session)
    except Exception as exc:  # noqa: BLE001 — any node failure parks the session
        session.phase = Phase.FAILED
        session.error = f"{type(exc).__name__}: {exc}"

    save_session(session)
    return session


def approve_plan(session: SessionState) -> SessionState:
    """The human gate. Only callable from AWAITING_APPROVAL; stamps the
    approval and releases the workflow into the research phase."""
    if session.phase != Phase.AWAITING_APPROVAL or session.plan is None:
        raise ValueError(f"Cannot approve from phase {session.phase}")
    from datetime import datetime, timezone

    session.plan.approved_at = datetime.now(timezone.utc)
    session.phase = Phase.RESEARCHING
    save_session(session)
    return session


# ─── Nodes ───────────────────────────────────────────────────────────────

def _plan(session: SessionState) -> SessionState:
    session.plan = planner.make_plan(session.target, session.budget)
    session.phase = Phase.AWAITING_APPROVAL
    return session


def _research(session: SessionState) -> SessionState:
    # The bounded agent loop. Never raises on budget exhaustion — it
    # returns with whatever evidence exists, so the phase ALWAYS moves to
    # synthesis (which renders a partial brief if research was cut short).
    session = researcher.run_research(session)
    session.phase = Phase.SYNTHESIZING
    return session


def _synthesize(session: SessionState) -> SessionState:
    # Brief composed ONLY from session.evidence; falls back to a no-LLM
    # skeleton brief rather than failing if the budget is starved.
    session = synthesizer.synthesize(session)
    session.phase = Phase.EVALUATING
    return session


def _evaluate(session: SessionState) -> SessionState:
    # Batched entailment verification + ≤1 repair round + deterministic
    # checks; unsupported claims are stripped before rendering.
    session = evaluator.evaluate(session)
    session.phase = Phase.REPORTING
    return session


def _report(session: SessionState) -> SessionState:
    # Deterministic template assembly — no LLM, no spend, nothing new to
    # hallucinate. Writes the standalone .html to reports/ as well.
    session = reporter.render_report(session)
    session.phase = Phase.DONE
    return session


# The workflow graph, stated as data: each phase maps to exactly one node,
# and each node sets the next phase. Linear by construction.
_NODES = {
    Phase.PLANNING: _plan,
    Phase.RESEARCHING: _research,
    Phase.SYNTHESIZING: _synthesize,
    Phase.EVALUATING: _evaluate,
    Phase.REPORTING: _report,
}
