"""Central configuration for Product Scout.

Everything tunable lives here: model choice, pricing assumptions, and the
hard budget caps that bound the research loop. No secrets — API keys are
read from the environment at the point of use (src/utils/llm.py, search).
"""

# ── LLM ──────────────────────────────────────────────────────────────────
GEMINI_MODEL = "gemini-3.5-flash"

# ── Pricing (USD per 1M tokens) ──────────────────────────────────────────
# PLACEHOLDERS — set these to current Gemini Flash pricing before relying
# on the $ cap (https://ai.google.dev/pricing). Token counts come from each
# call's usage_metadata, so accuracy of the $ estimate depends only on
# these two constants. The deterministic caps below hold regardless.
PRICE_PER_1M_INPUT = 0.30   # TODO: set to current Gemini Flash input price
PRICE_PER_1M_OUTPUT = 2.50  # TODO: set to current Gemini Flash output price

# ── Budget caps (per research run) ───────────────────────────────────────
# MAX_USD is the primary cap; the rest are deterministic backstops so a
# mispriced constant or free-tier key can never let the loop run unbounded.
# Exceeding ANY cap stops the research loop; synthesis proceeds with the
# evidence gathered so far and the brief is labeled "Partial — budget reached."
MAX_USD = 1.00
MAX_LLM_CALLS = 50
MAX_SEARCHES = 24
MAX_LOOP_STEPS = 24

# The research loop must leave headroom for synthesis + eval, otherwise
# "stop researching and degrade gracefully" would be impossible — the
# downstream nodes couldn't afford their calls. The loop-step gate stops
# at (1 - reserve) of the $ cap and reserves a few LLM calls; the absolute
# caps above still bound every individual call.
SYNTHESIS_RESERVE_FRACTION = 0.25
RESERVED_LLM_CALLS = 4  # ~1 synthesis + 1 verify + 2 for one repair round

# ── Research loop ────────────────────────────────────────────────────────
RESULTS_PER_SEARCH = 4       # Tavily results requested per query
PAGES_PER_STEP = 2           # top results actually fetched & read per step
PAGE_CHAR_LIMIT = 6000       # max chars of fetched text shown to the extractor
MIN_PAGE_CHARS = 400         # thinner than this = JS-heavy page → use fallback text
FETCH_TIMEOUT_S = 10
MAX_SEARCHES_PER_SUBQ = 4    # per-sub-question backstop: give up, don't spin

# ── Planner ──────────────────────────────────────────────────────────────
MIN_SUB_QUESTIONS = 3
MAX_SUB_QUESTIONS = 5

# ── Persistence ──────────────────────────────────────────────────────────
HISTORY_DIR = "history"

# ── Grounding ────────────────────────────────────────────────────────────
# Sources older than this (when a publish date is known) get flagged stale
# in the brief. Recency is preferred at search time too.
STALE_AFTER_DAYS = 540
