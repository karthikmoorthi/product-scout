"""Tavily search — budget-gated like every other paid call.

Tavily bills in API credits rather than $, so searches are bounded by the
deterministic MAX_SEARCHES cap (and the overall $ cap still gates the
loop, since every search is followed by LLM extraction calls).
"""

import os

from pydantic import BaseModel

from src import config
from src.schemas import BudgetState
from src.utils.llm import BudgetExceededError


class SearchResult(BaseModel):
    url: str
    title: str = ""
    content: str = ""  # Tavily's own extracted snippet — fallback reading material
    published: str | None = None


_client = None


def get_client():
    global _client
    if _client is None:
        from tavily import TavilyClient  # deferred so tests never need the key

        api_key = os.environ.get("TAVILY_API_KEY")
        if not api_key:
            raise RuntimeError("TAVILY_API_KEY not set. Export it or put it in .env.")
        _client = TavilyClient(api_key=api_key)
    return _client


def search(
    budget: BudgetState, query: str, max_results: int = config.RESULTS_PER_SEARCH
) -> list[SearchResult]:
    """Budget-gated web search returning typed results, newest-leaning."""
    if not budget.allows_search():
        raise BudgetExceededError(
            f"Search blocked: {budget.searches}/{budget.max_searches} searches used, "
            f"spent ${budget.spent_usd:.4f} of ${budget.max_usd:.2f}."
        )
    budget.searches += 1

    response = get_client().search(
        query=query, max_results=max_results, search_depth="basic"
    )
    return [
        SearchResult(
            url=r["url"],
            title=r.get("title") or "",
            content=r.get("content") or "",
            published=r.get("published_date"),
        )
        for r in response.get("results", [])
        if r.get("url")
    ]
