"""Session persistence: one JSON file per research run in history/.

The file IS the session — the Streamlit sidebar lists these, and saving
after every phase means a run survives app restarts and reruns.
"""

from pathlib import Path

from src.config import HISTORY_DIR
from src.schemas import SessionState

_ROOT = Path(__file__).resolve().parents[2]


def history_dir() -> Path:
    d = _ROOT / HISTORY_DIR
    d.mkdir(exist_ok=True)
    return d


def session_path(session_id: str) -> Path:
    return history_dir() / f"{session_id}.json"


def save_session(session: SessionState) -> Path:
    path = session_path(session.id)
    path.write_text(session.model_dump_json(indent=2))
    return path


def load_session(session_id: str) -> SessionState:
    return SessionState.model_validate_json(session_path(session_id).read_text())


def list_sessions() -> list[SessionState]:
    """All saved sessions, newest first. Unreadable files are skipped
    rather than crashing the sidebar."""
    sessions: list[SessionState] = []
    for path in history_dir().glob("*.json"):
        try:
            sessions.append(SessionState.model_validate_json(path.read_text()))
        except Exception:
            continue
    return sorted(sessions, key=lambda s: s.created_at, reverse=True)
