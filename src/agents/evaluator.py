"""Eval layer: verify the drafted brief before it can be rendered.

Three passes, in order:

1.  LLM entailment verification — every claim, with the fetched text of
    its cited evidence, is judged SUPPORTED only if fully entailed
    (every number, date, name present in or directly derivable from the
    snippets; partial support counts as unsupported). Claims are batched
    into ONE Gemini call (counted against the budget) rather than one
    call per claim — same granularity of verdicts, bounded cost.

2.  Bounded repair — if any claim fails, ONE rewrite round (budget
    permitting): the model rewrites each failed claim to fit its
    evidence or drops it; rewrites are re-verified. Never more than one
    round, so eval cannot loop.

3.  Deterministic checks — no LLM involved: every cited evidence id
    exists; every cited source URL still resolves (HTTP < 400); every
    plan sub-question is covered by at least one claim.

Claims still unsupported after repair are STRIPPED from the brief —
an unverified fact is worse than a gap in an interview. The EvalReport
records citation precision over the pre-strip draft, so the metric is
honest about how much the draft needed correcting.

If the budget cannot afford verification at all, nothing is stripped:
claims stay UNVERIFIED and a failed "verification ran" check is recorded
— the report renders them visibly flagged rather than silently trusted.
"""

from typing import Literal

import requests
from pydantic import BaseModel, Field

from src import config
from src.schemas import (
    Claim,
    ClaimVerdict,
    DeterministicCheck,
    EvalReport,
    SessionState,
)
from src.utils.llm import BudgetExceededError, generate

_VERIFY_SYSTEM = """You are a strict fact-checking verifier. For each numbered claim \
you are given the evidence snippets it cites. Mark supported=true ONLY if the claim is \
fully entailed by those snippets: every number, date, named entity, and comparative or \
causal statement must be present in, or directly derivable from, the snippet text. \
Partial support, plausible inference beyond the text, or outside knowledge = \
supported=false. Return a verdict for EVERY claim index."""

_REPAIR_SYSTEM = """You repair claims that failed fact-checking. For each numbered \
claim and its evidence snippets, either rewrite the claim so it is FULLY entailed by \
the snippets (weaken numbers to what the text says, drop unsupported qualifiers), or \
drop it if no defensible rewrite exists. NEVER add facts that are not in the snippets."""


class _Verdict(BaseModel):
    claim_index: int
    supported: bool
    note: str = ""


class _VerdictList(BaseModel):
    verdicts: list[_Verdict]


class _Repair(BaseModel):
    claim_index: int
    action: Literal["rewrite", "drop"]
    new_text: str = ""


class _RepairList(BaseModel):
    repairs: list[_Repair]


def evaluate(session: SessionState) -> SessionState:
    assert session.brief is not None
    claims = [c for sec in session.brief.sections for c in sec.claims]
    report = EvalReport(claims_total=len(claims))

    if claims:
        verified = _verify_with_repair(session, claims, report)
        if verified:
            _strip_unsupported(session)
        else:
            report.deterministic_checks.append(
                DeterministicCheck(
                    name="LLM verification ran",
                    passed=False,
                    detail="budget exhausted — claims left unverified and flagged, not stripped",
                )
            )

    _run_deterministic_checks(session, report)

    remaining = [c for sec in session.brief.sections for c in sec.claims]
    report.claims_supported = sum(c.verdict == ClaimVerdict.SUPPORTED for c in remaining)
    report.claims_unsupported = report.claims_total - report.claims_supported
    if report.claims_total:
        report.citation_precision = round(
            report.claims_supported / report.claims_total, 3
        )
    session.eval_report = report
    return session


# ─── Pass 1 + 2: entailment verification with one repair round ──────────

def _verify_with_repair(
    session: SessionState, claims: list[Claim], report: EvalReport
) -> bool:
    """Returns True if verification ran; False if budget blocked it."""
    try:
        _verify(session, claims)
        failed = [c for c in claims if c.verdict == ClaimVerdict.UNSUPPORTED]
        if failed:
            _repair(session, failed)
            report.repair_rounds_used = 1
            rewritten = [c for c in failed if c.verdict == ClaimVerdict.UNVERIFIED]
            if rewritten:
                _verify(session, rewritten)
        return True
    except BudgetExceededError:
        return False


def _verify(session: SessionState, claims: list[Claim]) -> None:
    response: _VerdictList = generate(
        session.budget,
        _claims_block(session, claims),
        system_instruction=_VERIFY_SYSTEM,
        response_schema=_VerdictList,
        temperature=0.0,
    )
    by_index = {v.claim_index: v for v in response.verdicts}
    for i, claim in enumerate(claims):
        verdict = by_index.get(i)
        # A claim the verifier failed to rule on is treated as unsupported —
        # conservative by design: nothing unverified may pose as verified.
        claim.verdict = (
            ClaimVerdict.SUPPORTED
            if verdict is not None and verdict.supported
            else ClaimVerdict.UNSUPPORTED
        )


def _repair(session: SessionState, failed: list[Claim]) -> None:
    try:
        response: _RepairList = generate(
            session.budget,
            _claims_block(session, failed),
            system_instruction=_REPAIR_SYSTEM,
            response_schema=_RepairList,
            temperature=0.2,
        )
    except BudgetExceededError:
        return  # repair is best-effort; failed claims stay UNSUPPORTED → stripped
    by_index = {r.claim_index: r for r in response.repairs}
    for i, claim in enumerate(failed):
        repair = by_index.get(i)
        if repair and repair.action == "rewrite" and repair.new_text.strip():
            claim.text = repair.new_text.strip()
            claim.verdict = ClaimVerdict.UNVERIFIED  # must pass re-verification
        # "drop" or no ruling → stays UNSUPPORTED → stripped


def _claims_block(session: SessionState, claims: list[Claim]) -> str:
    ev_by_id = {e.id: e for e in session.evidence}
    blocks = []
    for i, claim in enumerate(claims):
        ev_lines = [
            f"  [{eid}] {ev_by_id[eid].snippet}"
            for eid in claim.evidence_ids
            if eid in ev_by_id
        ]
        blocks.append(f"CLAIM {i}: {claim.text}\nEVIDENCE:\n" + "\n".join(ev_lines))
    return "\n\n".join(blocks)


def _strip_unsupported(session: SessionState) -> None:
    assert session.brief is not None
    for sec in session.brief.sections:
        sec.claims = [c for c in sec.claims if c.verdict == ClaimVerdict.SUPPORTED]


# ─── Pass 3: deterministic checks (no LLM) ──────────────────────────────

def _run_deterministic_checks(session: SessionState, report: EvalReport) -> None:
    assert session.brief is not None and session.plan is not None
    claims = [c for sec in session.brief.sections for c in sec.claims]
    ev_by_id = {e.id: e for e in session.evidence}

    # 1. Every citation points at gathered evidence (synthesizer already
    #    filters; this guards against regressions).
    dangling = [
        eid for c in claims for eid in c.evidence_ids if eid not in ev_by_id
    ]
    report.deterministic_checks.append(
        DeterministicCheck(
            name="all citations reference gathered evidence",
            passed=not dangling,
            detail=f"dangling ids: {dangling}" if dangling else "",
        )
    )

    # 2. Every cited source URL still resolves.
    cited_urls = {
        ev_by_id[eid].source_url
        for c in claims
        for eid in c.evidence_ids
        if eid in ev_by_id
    }
    dead = [u for u in sorted(cited_urls) if not _url_resolves(u)]
    report.deterministic_checks.append(
        DeterministicCheck(
            name="all cited source URLs resolve",
            passed=not dead,
            detail=f"unreachable: {dead}" if dead else f"{len(cited_urls)} URLs checked",
        )
    )

    # 3. Every plan sub-question is covered by at least one claim.
    covered = {
        ev_by_id[eid].sub_question_id
        for c in claims
        for eid in c.evidence_ids
        if eid in ev_by_id
    }
    uncovered = [
        sq.question for sq in session.plan.sub_questions if sq.id not in covered
    ]
    report.deterministic_checks.append(
        DeterministicCheck(
            name="all plan sub-questions covered by claims",
            passed=not uncovered,
            detail=f"uncovered: {uncovered}" if uncovered else "",
        )
    )


def _url_resolves(url: str) -> bool:
    """HEAD first (cheap), GET on 405-style refusals. Transient network
    failure marks the check failed but never strips claims — the text was
    really fetched during research; the check is a freshness signal."""
    try:
        resp = requests.head(url, timeout=config.FETCH_TIMEOUT_S, allow_redirects=True)
        if resp.status_code in (403, 405, 501):
            resp = requests.get(url, timeout=config.FETCH_TIMEOUT_S, stream=True)
        return resp.status_code < 400
    except requests.RequestException:
        return False
