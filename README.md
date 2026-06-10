# Product Scout 🔭

A grounded market/product research agent that produces interview-ready HTML
strategy briefs. Point it at a company, product, or domain; approve its research
plan; get back a cited, evidence-only landscape brief that **ends with Open
Strategic Questions** — the agent gathers and structures, the PM brings the
strategy.

Built for two jobs: (1) prepping product strategy interviews, (2) seeding
market research for loop-interview presentations.

→ See [`docs/sample-report.html`](docs/sample-report.html) for what a finished
brief looks like ([screenshot](docs/sample-report.png) — rendered from
synthetic demo data, not a real research run).

## Architecture: a workflow on the outside, one agent on the inside

```
┌────────────────────── deterministic workflow ──────────────────────┐
│                                                                    │
│  Plan ──▶ [HUMAN APPROVES] ──▶ Research ──▶ Synthesize ──▶ Eval ──▶ HTML │
│                ▲                   │                               │
│           hard interrupt     ┌─────┴──────────────────────┐        │
│         (Approve button)     │  the ONE agent: a bounded  │        │
│                              │  iterative research loop   │        │
│                              │                            │        │
│                              │  pick sub-question         │        │
│                              │   → form query             │        │
│                              │   → search (Tavily)        │        │
│                              │   → fetch & read page      │        │
│                              │   → extract Evidence+source│        │
│                              │   → assess sufficiency     │        │
│                              │   → branch or stop         │        │
│                              │  (budget-checked per step) │        │
│                              └────────────────────────────┘        │
└────────────────────────────────────────────────────────────────────┘
```

**The boundary, precisely:** the outer pipeline is a *workflow* — the node
sequence is fixed in code (`src/workflow.py`), and no model ever decides what
happens next at that level. The inner research loop is the *one genuine agent*
in the system: there, the model chooses its next action (which sub-question to
pursue, what to search, whether evidence is sufficient or it should branch)
based on what it has observed so far. That's the definitional line —
**workflow = control flow written by us; agent = control flow chosen by the
model** — and we keep the agentic surface as small as the problem allows,
because determinism is what makes the human gate and the budget cap
enforceable guarantees rather than suggestions.

**The human gate is structural, not cosmetic.** `workflow.advance()` runs one
node per call and simply has no handler for the `AWAITING_APPROVAL` phase —
there is no code path from planning to research that doesn't pass through a
human clicking Approve. Because every session persists to `history/*.json`
after each phase, "pause indefinitely for a human" is free: the run parks on
disk until approved, surviving app restarts.

## Grounding (non-negotiable)

A wrong fact repeated in an interview is catastrophic, so the system is built
so it *can't* present its own memory as research:

- Every `Evidence` = `{snippet, source_url, published, fetched_at}` — verbatim
  fetched text tied to a real URL.
- The synthesizer is only ever shown Evidence objects; it summarizes **fetched
  text, never model memory**. A `Claim` cannot be constructed without at least
  one `evidence_id` (enforced in the Pydantic schema).
- Every claim in the HTML brief carries an inline citation; a Sources section
  lists publish dates and flags stale data. Recent sources are preferred at
  search time.

## The eval layer (the differentiator)

After drafting, the brief is decomposed into atomic claims and each one is
verified as *entailed by the fetched text of its cited source* — every number,
date, and named entity must be present in or directly derivable from the
snippets; partial support counts as unsupported. Verification is a Gemini call
counted against the budget; claims are **batched into one call** (same
per-claim verdicts, bounded cost) rather than one call per claim. If any claim
fails, **one** repair round rewrites it to fit its evidence or drops it, and
rewrites are re-verified. Claims still unsupported are stripped — an
unverified fact is worse than a gap in an interview — and the EvalReport
records citation precision over the *pre-strip* draft, so the metric is honest
about how much the draft needed correcting.

Two deliberate failure-mode policies: a claim the verifier fails to rule on is
treated as unsupported (nothing unverified may pose as verified), but if the
budget can't afford verification at all, nothing is stripped — claims stay
flagged `unverified` and a failed "verification ran" check is recorded, so the
report shows them visibly flagged rather than silently trusted.

Deterministic checks run alongside, no LLM involved: every citation references
gathered evidence, every cited URL still resolves (HTTP < 400), and every plan
sub-question is covered by at least one claim.

## The cost cap (hard requirement)

A `BudgetState` rides along with every session. Gemini token usage is read
from each call's `usage_metadata` and converted to estimated $ via
`PRICE_PER_1M_INPUT` / `PRICE_PER_1M_OUTPUT` (`src/config.py` — set these to
current Gemini Flash pricing). Caps, all configurable:

| Cap | Default | Kind |
|---|---|---|
| `MAX_USD` | $1.00 | primary, estimated |
| `MAX_LLM_CALLS` | 50 | deterministic backstop |
| `MAX_SEARCHES` | 24 | deterministic backstop |
| `MAX_LOOP_STEPS` | 24 | deterministic backstop |

The budget is checked **before** every loop step, LLM call, and search — all
Gemini traffic goes through one chokepoint (`src/utils/llm.py`) so no call
escapes accounting. If the next action would exceed *any* cap, the loop stops
and synthesis proceeds with the evidence gathered so far; the brief is labeled
**"Partial — budget reached."** The cap is never exceeded; the run degrades
gracefully instead. Live spend/remaining shows in the Streamlit sidebar and is
stored in session history.

One subtlety that makes graceful degradation actually work: the research
loop's step gate is *stricter* than the raw caps — it stops at
`(1 − SYNTHESIS_RESERVE_FRACTION)` of the $ cap and reserves
`RESERVED_LLM_CALLS` calls, so a budget-tripped run still has headroom to
synthesize and verify a partial brief. Without the reserve, "stop and
synthesize what you have" would be a promise the system couldn't keep. And if
synthesis is somehow still unaffordable, it degrades again rather than failing:
a no-LLM skeleton brief carrying the plan's questions forward.

## Tech choices (and why)

- **Plain-Python orchestration, no LangGraph (v1).** The whole point of v1 is
  owning the loop — interrupt, resume, budget gates — in ~100 readable lines
  rather than behind a framework. A LangGraph refactor is a sensible v2 once
  checkpointing/threads are worth their abstraction cost; the phase-per-node
  design maps 1:1 onto a LangGraph graph with a checkpointer, so the migration
  path is clean.
- **Pydantic everywhere.** All state (`ResearchPlan`, `SubQuestion`,
  `Evidence`, `Claim`, `Brief`, `BudgetState`, `SessionState`) is typed; no
  raw dicts cross node boundaries. One `SessionState` serializes to one JSON
  file — that's the persistence layer.
- **Gemini** (`google-genai`, `GOOGLE_API_KEY` from env) — model in
  `src/config.py` (`gemini-3.5-flash`).
- **Tavily** for search (`TAVILY_API_KEY` from env). A scraper fallback for
  JS-heavy pages is optional, never required.
- **Streamlit** UI: sidebar lists past sessions from `history/*.json`; main
  view moves Input form → Plan review (Approve) → Results dashboard; reports
  also export as standalone `.html`. Themed after granola.ai's design system
  (warm off-whites, green accents; Hanken Grotesk + Instrument Serif as
  OFL-licensed stand-ins for its commercial fonts) via
  `.streamlit/config.toml` — no CSS hacks.

## Project structure

```
product-scout/
├── app.py                  # Streamlit UI (input → approval gate → results)
├── src/
│   ├── config.py           # model, pricing, budget caps — all tunables
│   ├── schemas.py          # ALL state as Pydantic models
│   ├── workflow.py         # outer deterministic workflow + human gate
│   ├── agents/
│   │   ├── planner.py      # target → 3–5 sub-question plan (1 LLM call)
│   │   ├── researcher.py   # THE agent: bounded research loop
│   │   ├── synthesizer.py  # evidence-only brief composition
│   │   ├── evaluator.py    # claim verification + checks
│   │   └── reporter.py     # standalone HTML report (no LLM)
│   └── utils/
│       ├── llm.py          # single budget-gated Gemini chokepoint
│       ├── search.py       # budget-gated Tavily wrapper
│       ├── fetch.py        # page reader (bs4; Tavily extract fallback)
│       └── persistence.py  # one JSON per session in history/
├── history/                # session files (gitignored)
└── reports/                # exported standalone .html briefs (gitignored)
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add GOOGLE_API_KEY, TAVILY_API_KEY
streamlit run app.py
```

All keys come from the environment only; `.env`, `history/`, and `.claude/`
are gitignored.

## Testing

`pip install -r requirements-dev.txt && pytest` — the loop-mechanics suite
stubs the LLM, search, and fetch layers and proves the properties that
matter without any API key or spend: the loop terminates, every cap
(USD, LLM calls, searches, loop steps, per-question attempts) stops it
gracefully, statuses resolve, evidence URLs can only come from search
results, and the workflow still advances to synthesis when the budget
trips mid-research.

## The report

The final node renders the verified brief into a standalone `.html` —
**deterministic template assembly, zero LLM calls**: by the time a fact
reaches the renderer it has been fetched, cited, and entailment-checked, so
rendering can neither spend nor hallucinate. The document carries its own
honesty markers: a "Partial — budget reached" banner when research was cut
short, amber `unverified` tags on any claim the verifier couldn't rule on,
freshness tags (recent / aging / stale / undated) on every source, a
Method & Verification section showing the run's pipeline trace and
deterministic check results, and superscript citations resolving to a
numbered Sources table. It always closes with Open Strategic Questions —
the brief maps the landscape; the strategy is the reader's.

## Status

v1 complete: the full pipeline runs end-to-end — plan → human approval →
bounded research loop → evidence-only synthesis → entailment verification →
styled standalone HTML report — with 26 mocked tests covering loop bounds,
budget degradation, verification policy, and render fidelity/escaping.
Possible v2: LangGraph refactor for checkpointing/threads, a headless-browser
fetcher for JS-heavy pages, and configurable report templates.
