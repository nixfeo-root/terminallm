"""Cross-session memory, scoped per project (working directory).

Stored locally under ~/.ergoterminal/memory. Only a text transcript is kept:
tool results (file contents, command output) are not written to disk.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from .config import ensure_dirs, memory_dir, write_json_atomic

MAX_SESSIONS = 50
MAX_LONG_TERM = 100
_TEXT_LIMIT = 4_000


def _sessions_file() -> Path:
    return memory_dir() / "sessions.json"


def _long_term_file() -> Path:
    return memory_dir() / "long_term.json"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _save(path: Path, entries: list[dict]) -> None:
    ensure_dirs()
    write_json_atomic(path, entries)


def _same_project(entry: dict, workdir: str) -> bool:
    return entry.get("workdir") == workdir


# ── Sessions ─────────────────────────────────────────────────────────────────

def new_session(workdir: str, skill: Optional[str] = None) -> dict:
    return {
        "id": uuid.uuid4().hex[:8],
        "workdir": workdir,
        "started_at": _now(),
        "ended_at": None,
        "skill": skill,
        "messages": [],
        "summary": None,
    }


def transcript(messages: list[dict]) -> list[dict]:
    """Flatten Converse messages to {role, content} text entries.
    Tool calls are noted by name; tool results are left out."""
    out: list[dict] = []
    for m in messages:
        parts: list[str] = []
        for block in m.get("content", []):
            if "text" in block:
                parts.append(block["text"][:_TEXT_LIMIT])
            elif "toolUse" in block:
                tu = block["toolUse"]
                target = (tu.get("input") or {}).get("path") or (tu.get("input") or {}).get("command") or ""
                parts.append(f"[tool: {tu.get('name', '?')} {str(target)[:120]}]".replace(" ]", "]"))
        if parts:
            out.append({"role": m.get("role", ""), "content": "\n".join(parts)})
    return out


def close_session(session: dict, messages: list[dict], summary: Optional[str] = None) -> None:
    session["ended_at"] = _now()
    session["messages"] = transcript(messages)
    if summary:
        session["summary"] = summary
    sessions = [s for s in _load(_sessions_file()) if s.get("id") != session["id"]]
    sessions.append(session)
    _save(_sessions_file(), sessions[-MAX_SESSIONS:])


# ── Long-term memory ─────────────────────────────────────────────────────────

def add_long_term_entry(summary: str, workdir: str, skill: Optional[str] = None) -> None:
    entries = _load(_long_term_file())
    entries.append({"date": _now(), "workdir": workdir, "skill": skill, "summary": summary})
    _save(_long_term_file(), entries[-MAX_LONG_TERM:])


def clear_long_term(workdir: Optional[str] = None) -> int:
    """Clear long-term memory for one project, or everything if workdir is None.
    Returns the number of entries removed."""
    entries = _load(_long_term_file())
    kept = [e for e in entries if workdir is not None and not _same_project(e, workdir)]
    _save(_long_term_file(), kept)
    return len(entries) - len(kept)


# ── Context for the system prompt ────────────────────────────────────────────

def build_memory_context(workdir: str, max_sessions: int = 3, max_lt_entries: int = 5) -> str:
    """Memory block for the system prompt. Only this project's memory is used."""
    parts = []

    lt = [e for e in _load(_long_term_file()) if _same_project(e, workdir)][-max_lt_entries:]
    if lt:
        lines = [f"- [{e.get('date', '')[:10]}] {e.get('summary', '')}" for e in lt]
        parts.append("## Earlier work in this project\n" + "\n".join(lines))

    recent = [s for s in _load(_sessions_file()) if _same_project(s, workdir)][-max_sessions:]
    lines = []
    for s in recent:
        if s.get("summary"):
            continue  # already covered by the long-term entry
        first = _first_user_text(s.get("messages", []))
        if first:
            lines.append(f"- [{s.get('started_at', '')[:10]}] {first}")
    if lines:
        parts.append("## Recent sessions without a summary (first request)\n" + "\n".join(lines))

    if not parts:
        return ""
    return (
        "Notes from previous sessions in this working directory. They may be outdated: "
        "check the files before relying on them.\n\n" + "\n\n".join(parts)
    )


def _first_user_text(messages: list[dict]) -> str:
    for m in messages:
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            text = m["content"].strip().replace("\n", " ")
            return text[:120] + ("..." if len(text) > 120 else "")
    return ""


def build_summary_prompt(messages: list[dict]) -> str:
    lines = [f"{m['role'].upper()}: {m['content'][:300]}" for m in transcript(messages)[-20:]]
    return (
        "Summarize this conversation in 2-3 concise sentences, in the language the user wrote in. "
        "Include the main topic, decisions or solutions reached, and the files or "
        "technologies involved. Reply with the summary only.\n\n" + "\n".join(lines)
    )


def format_history_display(workdir: str, max_sessions: int = 10) -> list[dict]:
    sessions = [s for s in _load(_sessions_file()) if _same_project(s, workdir)][-max_sessions:]
    return [
        {
            "id": s.get("id", "?"),
            "date": s.get("started_at", "")[:16].replace("T", " "),
            "skill": s.get("skill") or "-",
            "messages": len(s.get("messages", [])),
            "summary": s.get("summary") or _first_user_text(s.get("messages", [])) or "(empty)",
        }
        for s in reversed(sessions)
    ]


# ── Resume (full conversation of the last session, per project) ──────────────
#
# Unlike saved sessions, this keeps tool results, because the model needs them
# to pick the work up again. One file per working directory, replaced each turn.

def _resume_file(workdir: str) -> Path:
    digest = hashlib.sha256(workdir.encode("utf-8")).hexdigest()[:16]
    return memory_dir() / "resume" / f"{digest}.json"


def _encode(obj):
    if isinstance(obj, (bytes, bytearray)):
        return {"__bytes__": base64.b64encode(bytes(obj)).decode("ascii")}
    raise TypeError(f"not serialisable: {type(obj).__name__}")


def _decode(obj: dict):
    if set(obj) == {"__bytes__"}:
        return base64.b64decode(obj["__bytes__"])
    return obj


def save_resume(workdir: str, messages: list[dict]) -> None:
    path = _resume_file(workdir)
    if not messages:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"workdir": workdir, "saved_at": _now(), "messages": messages}, f,
                  ensure_ascii=False, default=_encode)
    os.replace(tmp, path)


def load_resume(workdir: str) -> list[dict]:
    """Messages of the last session in this project, or [] if none is usable."""
    try:
        data = json.loads(_resume_file(workdir).read_text(encoding="utf-8"), object_hook=_decode)
    except (OSError, json.JSONDecodeError, ValueError):
        return []
    messages = data.get("messages") if isinstance(data, dict) else None
    if not isinstance(messages, list) or data.get("workdir") != workdir:
        return []
    ok = all(
        isinstance(m, dict) and m.get("role") in ("user", "assistant")
        and isinstance(m.get("content"), list) and m["content"]
        for m in messages
    )
    return messages if ok and messages else []
