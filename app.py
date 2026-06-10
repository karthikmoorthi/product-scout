"""Product Scout — Streamlit UI.

View states mirror the workflow phases:
  Input form → Plan review (Approve gate) → Results dashboard.

The UI never advances the workflow itself — it calls workflow.advance()
and renders whatever phase the session is in. The Approve button is the
human-in-the-loop gate made visible: it is the only control that calls
workflow.approve_plan().
"""

from dotenv import load_dotenv

load_dotenv()  # keys from .env if present; env vars always win

import streamlit as st
import streamlit.components.v1 as components

from src import workflow
from src.schemas import (
    ClaimVerdict,
    Phase,
    ResearchTarget,
    SessionState,
    SubQuestionStatus,
    TargetKind,
)
from src.utils.persistence import list_sessions, load_session, save_session

st.set_page_config(page_title="Product Scout", page_icon="🔭", layout="wide")

_PHASE_BADGE = {
    Phase.INPUT: "📝 input",
    Phase.PLANNING: "🧭 planning",
    Phase.AWAITING_APPROVAL: "⏸️ awaiting approval",
    Phase.RESEARCHING: "🔍 researching",
    Phase.SYNTHESIZING: "✍️ synthesizing",
    Phase.EVALUATING: "✅ evaluating",
    Phase.REPORTING: "📄 reporting",
    Phase.DONE: "✅ done",
    Phase.FAILED: "❌ failed",
}


def _active_session() -> SessionState | None:
    sid = st.session_state.get("active_session_id")
    if not sid:
        return None
    try:
        return load_session(sid)
    except FileNotFoundError:
        return None


def _set_active(session: SessionState) -> None:
    st.session_state["active_session_id"] = session.id


# ─── Sidebar: budget + past sessions ────────────────────────────────────

def render_sidebar(session: SessionState | None) -> None:
    with st.sidebar:
        st.title("🔭 Product Scout")
        st.caption("Grounded market research for strategy interviews")

        if st.button("➕ New research", use_container_width=True):
            st.session_state.pop("active_session_id", None)
            st.rerun()

        if session is not None:
            st.divider()
            st.subheader("Budget")
            b = session.budget
            col1, col2 = st.columns(2)
            col1.metric("Spent", f"${b.spent_usd:.4f}")
            col2.metric("Remaining", f"${b.remaining_usd:.4f}")
            st.progress(min(b.spent_usd / b.max_usd, 1.0) if b.max_usd else 0.0)
            st.caption(
                f"LLM calls {b.llm_calls}/{b.max_llm_calls} · "
                f"searches {b.searches}/{b.max_searches} · "
                f"loop steps {b.loop_steps}/{b.max_loop_steps}"
            )

        st.divider()
        st.subheader("Past sessions")
        sessions = list_sessions()
        if not sessions:
            st.caption("No sessions yet.")
        for s in sessions:
            label = f"{s.target.name} — {s.created_at:%b %d}"
            if st.button(
                f"{label}\n{_PHASE_BADGE[s.phase]}",
                key=f"hist-{s.id}",
                use_container_width=True,
            ):
                _set_active(s)
                st.rerun()


# ─── Phase views ────────────────────────────────────────────────────────

def render_input_form() -> None:
    st.header("New research")
    st.caption(
        "Scout gathers and structures a grounded landscape — every claim cited "
        "to a fetched source. You bring the strategy."
    )

    with st.form("target_form"):
        name = st.text_input("Target", placeholder="e.g. Perplexity, BNPL in India, Figma")
        kind = st.selectbox(
            "Type", list(TargetKind), format_func=lambda k: k.value.title()
        )
        goal = st.text_area(
            "Goal",
            placeholder="e.g. Prep for a product strategy interview at Perplexity — "
            "need the competitive landscape and monetization picture.",
        )
        focus_raw = st.text_input(
            "Focus areas (optional, comma-separated)",
            placeholder="monetization, competitive moats, regulation",
        )
        submitted = st.form_submit_button("Generate research plan", type="primary")

    if submitted:
        if not name.strip() or not goal.strip():
            st.error("Target and goal are required.")
            return
        target = ResearchTarget(
            name=name.strip(),
            kind=kind,
            goal=goal.strip(),
            focus_areas=[f.strip() for f in focus_raw.split(",") if f.strip()],
        )
        session = SessionState(target=target, phase=Phase.PLANNING)
        save_session(session)
        _set_active(session)
        with st.spinner("Planning research…"):
            workflow.advance(session)  # runs the planner node, persists
        st.rerun()


def render_plan_review(session: SessionState) -> None:
    st.header(f"Research plan — {session.target.name}")
    st.caption(f"Goal: {session.target.goal}")

    plan = session.plan
    if plan is None:  # defensive; phase implies a plan exists
        st.error("No plan found.")
        return

    if plan.approach_note:
        st.info(plan.approach_note)

    for i, sq in enumerate(plan.sub_questions, 1):
        with st.container(border=True):
            st.markdown(f"**{i}. {sq.question}**")
            st.caption(sq.rationale)

    st.warning(
        "Nothing is searched and no further budget is spent until you approve. "
        "Use ✏️ to adjust questions first if needed.",
        icon="⏸️",
    )

    col1, col2, col3 = st.columns([1, 1, 2])
    if col1.button("✅ Approve & start research", type="primary"):
        workflow.approve_plan(session)
        st.rerun()
    if col2.button("🔄 Regenerate plan"):
        session.phase = Phase.PLANNING
        save_session(session)
        with st.spinner("Re-planning…"):
            workflow.advance(session)
        st.rerun()

    with st.expander("✏️ Edit questions before approving"):
        edited = [
            st.text_input(f"Question {i}", value=sq.question, key=f"edit-{sq.id}")
            for i, sq in enumerate(plan.sub_questions, 1)
        ]
        if st.button("Save edits"):
            for sq, text in zip(plan.sub_questions, edited):
                sq.question = text.strip() or sq.question
            save_session(session)
            st.rerun()


_STATUS_TAG = {
    SubQuestionStatus.PENDING: "🟡 pending",
    SubQuestionStatus.SUFFICIENT: "🟢 sufficient",
    SubQuestionStatus.EXHAUSTED: "🔴 exhausted",
}


def render_evidence_dashboard(session: SessionState) -> None:
    """Gathered evidence grouped by sub-question — the grounding audit view."""
    if session.budget.exhausted_reason:
        st.warning(
            f"Research stopped early — budget reached ({session.budget.exhausted_reason}). "
            "The brief will be labeled partial.",
            icon="💸",
        )

    st.subheader(f"Evidence — {len(session.evidence)} snippets")
    for sq in session.plan.sub_questions if session.plan else []:
        items = session.evidence_for(sq.id)
        with st.expander(
            f"{_STATUS_TAG[sq.status]} · {sq.question} ({len(items)})",
            expanded=False,
        ):
            if not items:
                st.caption("No evidence gathered.")
            for ev in items:
                st.markdown(f"> {ev.snippet}")
                meta = f"[{ev.source_title or ev.source_url}]({ev.source_url})"
                if ev.published:
                    meta += f" · published {ev.published}"
                meta += f" · fetched {ev.fetched_at:%Y-%m-%d %H:%M}"
                st.caption(meta)


_RUNNING_MSG = {
    Phase.RESEARCHING: (
        "Researching — bounded agent loop running…",
        "Each step: pick a sub-question → search → fetch → extract evidence → "
        "assess. Budget is checked before every action.",
    ),
    Phase.SYNTHESIZING: (
        "Synthesizing brief from gathered evidence…",
        "Composing claims exclusively from fetched snippets — every claim cites "
        "its evidence.",
    ),
    Phase.EVALUATING: (
        "Verifying claims against their sources…",
        "Entailment check per claim, one bounded repair round, then deterministic "
        "citation/coverage checks. Unsupported claims are stripped.",
    ),
}


def render_pipeline_running(session: SessionState) -> None:
    st.header(f"{session.target.name}")
    st.caption(_PHASE_BADGE[session.phase])
    title, detail = _RUNNING_MSG[session.phase]
    with st.status(title, expanded=True):
        st.write(detail)
        workflow.advance(session)  # runs one node, persists
    st.rerun()


def render_results(session: SessionState) -> None:
    st.header(f"{session.target.name}")
    st.caption(_PHASE_BADGE[session.phase])

    if session.phase == Phase.FAILED:
        st.error(session.error or "Unknown failure")
        # Resume into research if a plan was already approved (evidence and
        # spend persist); otherwise start over from planning.
        resume_to = (
            Phase.RESEARCHING
            if session.plan is not None and session.plan.approved
            else Phase.PLANNING
        )
        if st.button(f"Retry ({resume_to.value})"):
            session.phase = resume_to
            session.error = None
            save_session(session)
            st.rerun()
        return

    if session.phase == Phase.DONE and session.report_html:
        st.download_button(
            "⬇️ Download report (.html)",
            data=session.report_html,
            file_name=f"product-scout-{session.target.name.lower().replace(' ', '-')}.html",
            mime="text/html",
        )
        components.html(session.report_html, height=1200, scrolling=True)
        return

    # REPORTING: brief is drafted and verified — preview it natively.
    # The standalone HTML report is the remaining build step.
    if session.phase == Phase.REPORTING and session.brief is not None:
        render_eval_summary(session)
        render_brief_preview(session)
        with st.expander("🔎 Evidence audit"):
            render_evidence_dashboard(session)
        st.info(
            "The styled standalone HTML report is the next build step — this "
            "session resumes from here.",
            icon="🚧",
        )
        return

    render_evidence_dashboard(session)


def render_eval_summary(session: SessionState) -> None:
    report = session.eval_report
    if report is None:
        return
    st.subheader("Verification")
    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Citation precision",
        "n/a" if report.citation_precision is None else f"{report.citation_precision:.0%}",
    )
    col2.metric("Claims supported", f"{report.claims_supported}/{report.claims_total}")
    col3.metric("Repair rounds", report.repair_rounds_used)
    for check in report.deterministic_checks:
        icon = "✅" if check.passed else "⚠️"
        st.caption(f"{icon} {check.name}" + (f" — {check.detail}" if check.detail else ""))


def render_brief_preview(session: SessionState) -> None:
    brief = session.brief
    if brief is None:
        return
    ev_by_id = {e.id: e for e in session.evidence}

    st.divider()
    st.title(brief.title)
    if brief.partial:
        st.warning("Partial — budget reached before research completed.", icon="💸")
    st.info(brief.summary, icon="🧭")

    for sec in brief.sections:
        st.subheader(sec.title)
        if sec.narrative:
            st.caption(sec.narrative)
        for claim in sec.claims:
            links = []
            for eid in claim.evidence_ids:
                ev = ev_by_id.get(eid)
                if ev:
                    label = ev.source_title or ev.source_url
                    links.append(f"[{label}]({ev.source_url})")
            flag = "" if claim.verdict == ClaimVerdict.SUPPORTED else " ⚠️ *unverified*"
            st.markdown(f"- {claim.text}{flag}  \n  <sub>{' · '.join(links)}</sub>",
                        unsafe_allow_html=True)

    st.subheader("Open Strategic Questions")
    for q in brief.open_questions:
        st.markdown(f"- {q}")


# ─── Router ─────────────────────────────────────────────────────────────

session = _active_session()
render_sidebar(session)

if session is None:
    render_input_form()
elif session.phase in (Phase.INPUT, Phase.PLANNING):
    # PLANNING with no plan yet means the planner call was interrupted —
    # re-run it.
    with st.spinner("Planning research…"):
        workflow.advance(session)
    st.rerun()
elif session.phase == Phase.AWAITING_APPROVAL:
    render_plan_review(session)
elif session.phase in (Phase.RESEARCHING, Phase.SYNTHESIZING, Phase.EVALUATING):
    render_pipeline_running(session)
else:
    render_results(session)
