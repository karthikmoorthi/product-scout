"""Research loop — THE one genuine agent in Product Scout. (Build step 3.)

Planned shape (bounded iterative loop, budget-fenced on every step):

    while plan has PENDING sub-questions:
        budget.allows_loop_step()?           ← deterministic gate, else stop
        pick a sub-question                  ← model decides
        form a search query                  ← model decides
        Tavily search                        ← budget.allows_search() first
        fetch + read the best result(s)      ← raw page text, not memory
        extract Evidence{snippet, source_url, published, fetched_at}
        assess sufficiency                   ← model decides: branch or mark
                                               SUFFICIENT / EXHAUSTED
    on any cap trip: stop, mark brief partial, hand evidence to synthesis.

This module is agentic precisely because the model chooses the next action
from observed results; everything outside it is fixed-sequence workflow.
"""

from src.schemas import SessionState


def run_research(session: SessionState) -> SessionState:
    raise NotImplementedError("Build step 3 — pending plan review")
