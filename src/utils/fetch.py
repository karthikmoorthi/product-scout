"""Page reader: fetch a URL and return its visible text.

requests + BeautifulSoup is the primary path. For JS-heavy pages that
render thin HTML, the fallback is Tavily's extracted content for that
result — still *fetched* text from the live page, never model memory, so
the grounding contract holds either way. A real headless-browser scraper
could slot in here later; it is deliberately not required.
"""

import requests
from bs4 import BeautifulSoup

from src import config

_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 ProductScout/0.1"
)

_STRIP_TAGS = ["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]


def fetch_text(url: str, fallback: str = "") -> str:
    """Visible page text, capped at PAGE_CHAR_LIMIT. Empty string if both
    the fetch and the fallback come up dry."""
    try:
        resp = requests.get(url, timeout=config.FETCH_TIMEOUT_S, headers={"User-Agent": _UA})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(_STRIP_TAGS):
            tag.decompose()
        text = " ".join(soup.get_text(" ").split())
        if len(text) >= config.MIN_PAGE_CHARS:
            return text[: config.PAGE_CHAR_LIMIT]
    except Exception:
        pass  # network/parse failures fall through to the fallback text
    return fallback[: config.PAGE_CHAR_LIMIT]
