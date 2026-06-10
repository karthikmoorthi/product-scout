"""HTML report renderer. (Build step 5.)

Renders the verified Brief into a standalone HTML file matching the
llm-recsys-pov.html design language: doc header + label, thesis block,
uppercase section titles, framework var-cards, tables with colored tags,
tip/warn callouts, two-column compare cards, roadmap rows, dark code
blocks for flow diagrams, and a closing one-liner. Inline citations on
every claim + a Sources section with publish dates and stale flags.
Partial briefs get a visible "Partial — budget reached" banner.
"""

from src.schemas import SessionState


def render_report(session: SessionState) -> SessionState:
    raise NotImplementedError("Pending plan review")
