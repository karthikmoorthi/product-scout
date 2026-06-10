"""Single chokepoint for every Gemini call.

All nodes (planner, research loop, synthesizer, verifier) go through
generate() so that:
  1. the budget gate runs BEFORE the call — over-cap calls never happen;
  2. usage_metadata from every response is recorded into BudgetState —
     no call escapes accounting.

Keys come from the environment only (GOOGLE_API_KEY, same as learn-tracker).
"""

import os
from typing import TypeVar

from google import genai
from google.genai import types as gtypes
from pydantic import BaseModel

from src.config import GEMINI_MODEL
from src.schemas import BudgetState

T = TypeVar("T", bound=BaseModel)


class BudgetExceededError(Exception):
    """Raised when a node requests an LLM call the budget can't afford.

    The research loop catches this and degrades gracefully (proceeds to
    synthesis with evidence so far). Anywhere else it is a hard stop.
    """


_client: genai.Client | None = None


def get_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY not set. Export it (same key as learn-tracker) "
                "or put it in .env."
            )
        _client = genai.Client(api_key=api_key)
    return _client


def generate(
    budget: BudgetState,
    prompt: str,
    *,
    system_instruction: str | None = None,
    response_schema: type[T] | None = None,
    temperature: float = 0.3,
) -> T | str:
    """Budget-gated Gemini call. Returns a parsed Pydantic instance when
    response_schema is given, else the raw text."""
    if not budget.allows_llm_call():
        raise BudgetExceededError(
            f"LLM call blocked: spent ${budget.spent_usd:.4f} of "
            f"${budget.max_usd:.2f}, {budget.llm_calls}/{budget.max_llm_calls} calls used."
        )

    config_kwargs: dict = {"temperature": temperature}
    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction
    if response_schema is not None:
        config_kwargs["response_mime_type"] = "application/json"
        config_kwargs["response_schema"] = response_schema

    response = get_client().models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=gtypes.GenerateContentConfig(**config_kwargs),
    )

    usage = response.usage_metadata
    budget.record_llm_usage(
        input_tokens=usage.prompt_token_count or 0,
        output_tokens=(usage.candidates_token_count or 0)
        + (usage.thoughts_token_count or 0),
    )

    if response_schema is not None:
        parsed = response.parsed
        if parsed is None:
            # Structured-output miss: fall back to validating the raw text
            # so a malformed wrapper doesn't silently return None.
            parsed = response_schema.model_validate_json(response.text)
        return parsed
    return response.text or ""
