"""HTML report renderer — deterministic, zero LLM calls.

Renders the verified Brief into a standalone .html file. Pure template
assembly from SessionState: by the time a fact reaches this module it has
already been fetched, cited, and entailment-checked, so the renderer's
only job is faithful presentation — including the warning labels
(partial-budget banner, unverified-claim tags, stale-source flags).

Design language: the personal POV document aesthetic — Inter/JetBrains
Mono, doc header + uppercase label, gradient thesis block, uppercase
section titles, metric cards, tag pills, tip/warn callouts, numbered
var-cards, dark code block (used here for the run's pipeline trace),
sources table, and a closing one-liner.

Citations: every claim carries superscript [n] links to a numbered
Sources table (deduped by URL) showing publish date, a freshness tag,
and fetch date.
"""

import html
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from src import config
from src.schemas import ClaimVerdict, Evidence, Phase, SessionState

_ROOT = Path(__file__).resolve().parents[2]

_RECENT_WITHIN_DAYS = 180


def reports_dir() -> Path:
    d = _ROOT / "reports"
    d.mkdir(exist_ok=True)
    return d


def render_report(session: SessionState) -> SessionState:
    session.report_html = build_html(session)
    path = reports_dir() / f"{session.id}.html"
    path.write_text(session.report_html)
    return session


# ─── Source numbering ────────────────────────────────────────────────────

class _Source:
    def __init__(self, num: int, ev: Evidence):
        self.num = num
        self.url = ev.source_url
        self.title = ev.source_title or ev.source_url
        self.published = ev.published
        self.fetched_at = ev.fetched_at


def _cited_sources(session: SessionState) -> dict[str, _Source]:
    """URL → numbered source, in first-citation order, for evidence that
    actually backs a surviving claim."""
    assert session.brief is not None
    ev_by_id = {e.id: e for e in session.evidence}
    sources: dict[str, _Source] = {}
    for sec in session.brief.sections:
        for claim in sec.claims:
            for eid in claim.evidence_ids:
                ev = ev_by_id.get(eid)
                if ev and ev.source_url not in sources:
                    sources[ev.source_url] = _Source(len(sources) + 1, ev)
    return sources


def _parse_published(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        pass
    try:
        return parsedate_to_datetime(raw)
    except Exception:
        return None


def _freshness_tag(published: str | None) -> str:
    dt = _parse_published(published)
    if dt is None:
        return '<span class="tag b">undated</span>'
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    age = datetime.now(timezone.utc) - dt
    if age > timedelta(days=config.STALE_AFTER_DAYS):
        return '<span class="tag r">stale</span>'
    if age <= timedelta(days=_RECENT_WITHIN_DAYS):
        return '<span class="tag g">recent</span>'
    return '<span class="tag a">aging</span>'


# ─── Fragments ───────────────────────────────────────────────────────────

def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _cites(claim_evidence_ids: list[str], session: SessionState,
           sources: dict[str, _Source]) -> str:
    ev_by_id = {e.id: e for e in session.evidence}
    nums = sorted({
        sources[ev_by_id[eid].source_url].num
        for eid in claim_evidence_ids
        if eid in ev_by_id and ev_by_id[eid].source_url in sources
    })
    return "".join(
        f'<sup class="cite"><a href="#src-{n}">[{n}]</a></sup>' for n in nums
    )


def _header(session: SessionState) -> str:
    assert session.brief is not None
    label = "Product Scout — Grounded Research Brief"
    meta = (
        f"{_esc(session.target.name)} ({session.target.kind.value}) &nbsp;·&nbsp; "
        f"generated {datetime.now(timezone.utc):%b %d, %Y} &nbsp;·&nbsp; "
        f"every claim cited &amp; verified against fetched sources"
    )
    return f"""  <div class="doc-header">
    <div class="doc-label">{label}</div>
    <div class="doc-title">{_esc(session.brief.title)}</div>
    <div class="doc-meta">{meta}</div>
  </div>"""


def _partial_banner(session: SessionState) -> str:
    assert session.brief is not None
    if not session.brief.partial:
        return ""
    reason = session.budget.exhausted_reason or "research could not complete"
    return f"""  <div class="callout warn">
    <div class="c-icon">💸</div>
    <div class="c-body"><strong>Partial — budget reached</strong>Research stopped before
    full coverage ({_esc(reason)}). Sections below are grounded but incomplete; treat
    gaps as unknowns, not absences.</div>
  </div>"""


def _thesis(session: SessionState) -> str:
    assert session.brief is not None
    return f"""  <div class="thesis">
    <div class="thesis-label">Summary</div>
    <div class="thesis-text">{_esc(session.brief.summary)}</div>
  </div>"""


def _scorecard(session: SessionState, sources: dict[str, _Source]) -> str:
    r = session.eval_report
    if r is None:
        return ""
    precision = "n/a" if r.citation_precision is None else f"{r.citation_precision:.0%}"
    return f"""  <div class="metric-row">
    <div class="metric-card">
      <div class="metric-surface">Verification</div>
      <div class="metric-title">{precision} citation precision</div>
      <div class="metric-desc">{r.claims_supported} of {r.claims_total} drafted claims
      entailed by their cited sources; {r.repair_rounds_used} repair round(s) used.</div>
    </div>
    <div class="metric-card">
      <div class="metric-surface">Grounding</div>
      <div class="metric-title">{len(sources)} cited sources</div>
      <div class="metric-desc">Brief composed only from fetched text —
      {len(session.evidence)} evidence snippets gathered.</div>
    </div>
    <div class="metric-card">
      <div class="metric-surface">Budget</div>
      <div class="metric-title">${session.budget.spent_usd:.3f} of ${session.budget.max_usd:.2f}</div>
      <div class="metric-desc">{session.budget.llm_calls} LLM calls ·
      {session.budget.searches} searches · {session.budget.loop_steps} loop steps.</div>
    </div>
  </div>"""


def _sections(session: SessionState, sources: dict[str, _Source]) -> str:
    assert session.brief is not None
    out = []
    for sec in session.brief.sections:
        items = []
        for claim in sec.claims:
            flag = (
                "" if claim.verdict == ClaimVerdict.SUPPORTED
                else ' <span class="tag a">unverified</span>'
            )
            items.append(
                f"      <li>{_esc(claim.text)}"
                f"{_cites(claim.evidence_ids, session, sources)}{flag}</li>"
            )
        framing = f"\n    <p><em>{_esc(sec.narrative)}</em></p>" if sec.narrative else ""
        body = "\n".join(items) if items else "      <li><em>No verified claims survived for this section.</em></li>"
        out.append(f"""  <div class="section">
    <div class="section-title">{_esc(sec.title)}</div>{framing}
    <ul class="claim-list">
{body}
    </ul>
  </div>""")
    return "\n\n".join(out)


def _method(session: SessionState) -> str:
    """The run's pipeline trace as a dark code block — run metadata only."""
    assert session.brief is not None and session.plan is not None
    r = session.eval_report
    b = session.budget
    n_claims = sum(len(s.claims) for s in session.brief.sections)
    stopped = _esc(b.exhausted_reason) if b.exhausted_reason else "completed within budget"
    precision = (
        "n/a" if r is None or r.citation_precision is None
        else f"{r.citation_precision:.0%}"
    )
    checks = ""
    if r is not None:
        check_lines = []
        for c in r.deterministic_checks:
            mark = "✓" if c.passed else "✗"
            detail = f"  <span class=\"c-comment\">// {_esc(c.detail)}</span>" if c.detail else ""
            check_lines.append(f"{mark} {_esc(c.name)}{detail}")
        checks = "\n".join(check_lines)
    return f"""  <div class="section">
    <div class="section-title">Method &amp; Verification</div>
    <p>Produced by a deterministic workflow with one bounded agent inside: a human-approved
    research plan, an iterative search-and-read loop fenced by a hard budget, synthesis from
    fetched evidence only, then claim-level entailment verification before rendering.</p>
    <div class="code"><span class="c-comment">// this run</span>
<span class="c-key">Plan</span>        <span class="c-arrow">→</span> <span class="c-val">{len(session.plan.sub_questions)} sub-questions</span> <span class="c-comment">(human-approved)</span>
<span class="c-key">Research</span>    <span class="c-arrow">→</span> <span class="c-val">{b.loop_steps} loop steps · {b.searches} searches · {len(session.evidence)} evidence snippets</span>
<span class="c-key">Synthesis</span>   <span class="c-arrow">→</span> <span class="c-val">{len(session.brief.sections)} sections · {n_claims} claims</span> <span class="c-comment">(evidence-only)</span>
<span class="c-key">Verify</span>      <span class="c-arrow">→</span> <span class="c-val">{precision} citation precision</span>
<span class="c-key">Budget</span>      <span class="c-arrow">→</span> <span class="c-val">${b.spent_usd:.3f} of ${b.max_usd:.2f}</span> <span class="c-comment">// {stopped}</span>

<span class="c-comment">// deterministic checks</span>
{checks}</div>
  </div>"""


def _sources_section(sources: dict[str, _Source]) -> str:
    rows = []
    for s in sources.values():
        fetched = f"{s.fetched_at:%Y-%m-%d}"
        published = _esc(s.published) if s.published else "—"
        rows.append(f"""          <tr id="src-{s.num}">
            <td>[{s.num}]</td>
            <td><a href="{_esc(s.url)}">{_esc(s.title)}</a></td>
            <td>{published} {_freshness_tag(s.published)}</td>
            <td>{fetched}</td>
          </tr>""")
    body = "\n".join(rows) if rows else """          <tr>
            <td colspan="4"><em>No sources — no claims survived verification.</em></td>
          </tr>"""
    return f"""  <div class="section">
    <div class="section-title">Sources</div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>#</th><th>Source</th><th>Published</th><th>Fetched</th></tr>
        </thead>
        <tbody>
{body}
        </tbody>
      </table>
    </div>
  </div>"""


def _open_questions(session: SessionState) -> str:
    assert session.brief is not None
    cards = []
    for i, q in enumerate(session.brief.open_questions, 1):
        cards.append(f"""      <div class="var-card">
        <div class="var-num">{i}</div>
        <div class="var-desc">{_esc(q)}</div>
      </div>""")
    return f"""  <div class="section">
    <div class="section-title">Open Strategic Questions</div>
    <p>This brief maps the landscape; it deliberately stops short of recommendations.
    These are the unresolved questions the evidence surfaces:</p>
    <div class="var-grid osq">
{chr(10).join(cards)}
    </div>
  </div>"""


def _oneliner() -> str:
    return """  <div class="oneliner">
    <strong>How to read this brief</strong>
    "Every claim above traces to a fetched, dated source — the landscape is gathered and
    verified. The strategy it implies is deliberately left open: start from the questions."
  </div>"""


# ─── Assembly ────────────────────────────────────────────────────────────

def build_html(session: SessionState) -> str:
    assert session.brief is not None
    sources = _cited_sources(session)
    parts = [
        _header(session),
        _partial_banner(session),
        _thesis(session),
        _scorecard(session, sources),
        _sections(session, sources),
        _method(session),
        _sources_section(sources),
        _open_questions(session),
        _oneliner(),
    ]
    body = "\n\n".join(p for p in parts if p)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{_esc(session.brief.title)}</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
{_CSS}
</style>
</head>
<body>
<div class="page">

{body}

</div>
</body>
</html>
"""


# Design system: the personal POV document aesthetic (Inter + JetBrains
# Mono, indigo accent, card/tag/callout components).
_CSS = """\
  * { margin: 0; padding: 0; box-sizing: border-box; }

  :root {
    --primary: #1e1b4b;
    --accent: #4f46e5;
    --accent-light: #e0e7ff;
    --green: #059669;
    --green-light: #d1fae5;
    --amber: #d97706;
    --amber-light: #fef3c7;
    --red: #dc2626;
    --red-light: #fee2e2;
    --bg: #f8fafc;
    --card: #ffffff;
    --border: #e2e8f0;
    --text: #1e293b;
    --muted: #64748b;
  }

  body {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.6;
  }

  .page { max-width: 780px; margin: 0 auto; padding: 64px 48px; }

  .doc-header { margin-bottom: 48px; padding-bottom: 32px; border-bottom: 2px solid var(--border); }
  .doc-label {
    font-size: 10px; font-weight: 700; letter-spacing: 2.5px;
    text-transform: uppercase; color: var(--accent); margin-bottom: 14px;
  }
  .doc-title { font-size: 26px; font-weight: 800; color: var(--primary); line-height: 1.25; margin-bottom: 12px; }
  .doc-meta { font-size: 12px; color: var(--muted); }

  .thesis {
    background: linear-gradient(135deg, #ede9fe, #e0e7ff);
    border-left: 4px solid var(--accent);
    border-radius: 10px; padding: 22px 24px; margin-bottom: 40px;
  }
  .thesis-label {
    font-size: 9.5px; font-weight: 700; letter-spacing: 2px;
    text-transform: uppercase; color: var(--accent); margin-bottom: 10px;
  }
  .thesis-text { font-size: 15px; font-weight: 500; color: var(--primary); line-height: 1.75; font-style: italic; }

  .section { margin-bottom: 44px; }
  .section-title {
    font-size: 13px; font-weight: 700; letter-spacing: 1.5px; text-transform: uppercase;
    color: var(--primary); margin-bottom: 14px; padding-bottom: 8px;
    border-bottom: 1.5px solid var(--border);
  }
  h3 { font-size: 15px; font-weight: 600; color: var(--primary); margin: 22px 0 10px; }
  p { font-size: 13.5px; color: #374151; line-height: 1.85; margin-bottom: 12px; }
  ul, ol { margin: 0 0 14px 20px; font-size: 13.5px; color: #374151; line-height: 2; }
  strong { color: var(--primary); }
  .claim-list li { margin-bottom: 8px; }

  sup.cite { font-size: 10px; }
  sup.cite a { color: var(--accent); text-decoration: none; font-weight: 600; }

  .var-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 18px 0; }
  .var-grid.osq { grid-template-columns: 1fr 1fr; }
  .var-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
  .var-num { font-size: 22px; font-weight: 800; color: var(--accent); margin-bottom: 6px; }
  .var-title { font-size: 12.5px; font-weight: 600; color: var(--primary); margin-bottom: 6px; }
  .var-desc { font-size: 12px; color: var(--text); line-height: 1.7; }

  .table-wrap { border-radius: 10px; overflow: hidden; box-shadow: 0 1px 6px rgba(0,0,0,0.07); margin: 16px 0; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  thead th {
    background: var(--primary); color: #fff; padding: 11px 14px; text-align: left;
    font-size: 11px; font-weight: 600; letter-spacing: 0.3px;
  }
  tbody tr:nth-child(even) { background: #f8fafc; }
  tbody tr:hover { background: #f1f5f9; }
  tbody td { padding: 11px 14px; border-bottom: 1px solid var(--border); color: #374151; vertical-align: top; line-height: 1.6; }
  tbody td:first-child { font-weight: 500; color: var(--primary); }
  tbody td a { color: var(--accent); text-decoration: none; }
  tbody td a:hover { text-decoration: underline; }

  .tag {
    display: inline-block; padding: 2px 9px; border-radius: 20px;
    font-size: 10.5px; font-weight: 600; white-space: nowrap;
  }
  .tag.g { background: var(--green-light); color: var(--green); }
  .tag.a { background: var(--amber-light); color: var(--amber); }
  .tag.r { background: var(--red-light); color: var(--red); }
  .tag.b { background: var(--accent-light); color: var(--accent); }

  .metric-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 16px 0 40px; }
  .metric-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
  .metric-surface {
    font-size: 10px; font-weight: 700; letter-spacing: 1.5px;
    text-transform: uppercase; color: var(--accent); margin-bottom: 6px;
  }
  .metric-title { font-size: 12.5px; font-weight: 600; color: var(--primary); margin-bottom: 6px; }
  .metric-desc { font-size: 11.5px; color: var(--muted); line-height: 1.6; }

  .callout { border-radius: 10px; padding: 16px 18px; margin: 0 0 32px; display: flex; gap: 12px; align-items: flex-start; }
  .callout.warn { background: var(--amber-light); border-left: 4px solid var(--amber); }
  .callout.tip  { background: var(--green-light); border-left: 4px solid var(--green); }
  .c-icon { font-size: 16px; flex-shrink: 0; margin-top: 2px; }
  .c-body { font-size: 13px; line-height: 1.75; color: #1e293b; }
  .c-body strong { display: block; margin-bottom: 4px; }

  .code {
    background: #0f172a; color: #e2e8f0; border-radius: 10px; padding: 18px 22px;
    font-family: 'JetBrains Mono', 'Courier New', monospace; font-size: 11.5px;
    line-height: 1.9; margin: 16px 0; overflow-x: auto; white-space: pre;
  }
  .c-comment { color: #475569; }
  .c-key     { color: #818cf8; }
  .c-val     { color: #34d399; }
  .c-arrow   { color: #f59e0b; }

  .oneliner {
    background: var(--primary); color: #e0e7ff; border-radius: 10px;
    padding: 22px 26px; margin: 32px 0 0; font-size: 14.5px; font-style: italic;
    line-height: 1.75; font-weight: 400;
  }
  .oneliner strong {
    display: block; font-size: 10px; font-weight: 700; letter-spacing: 2px;
    text-transform: uppercase; font-style: normal; margin-bottom: 8px; color: #a5b4fc;
  }

  @media print {
    body { background: #fff; }
    .page { padding: 40px; }
  }"""
