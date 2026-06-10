"""Eval layer. (Build step 4.)

Two passes over the drafted Brief:
1. LLM entailment: for each atomic Claim, verify it is entailed by the
   fetched text of its cited Evidence (Gemini verifier call, counted
   against the budget). Unsupported claims are stripped or flagged.
2. Deterministic checks: every cited evidence_id exists in gathered
   evidence; every source URL resolves; all plan sub-questions are
   covered by some section.

Bounded repair: at most 1 rewrite round, budget permitting. Results land
in EvalReport (citation_precision, unsupported count, check details).
"""

from src.schemas import SessionState


def evaluate(session: SessionState) -> SessionState:
    raise NotImplementedError("Pending plan review")
