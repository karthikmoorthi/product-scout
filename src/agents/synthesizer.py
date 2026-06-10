"""Synthesizer node. (Build step 3/4.)

Composes the Brief from gathered Evidence ONLY — the prompt will contain
the evidence snippets and forbid outside knowledge. Every claim must cite
evidence_ids; output always ends with Open Strategic Questions.
"""

from src.schemas import SessionState


def synthesize(session: SessionState) -> SessionState:
    raise NotImplementedError("Pending plan review")
