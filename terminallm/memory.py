"""Cross-session memory, scoped per project (working directory).

Stored locally under ~/.terminallm/memory. Sessions and summaries keep a text
transcript only: tool results (file contents, command output) are not written
there. The conversations kept for --continue and /resume are complete, tool
results included, each in a file of its own that only the owner can read (on
macOS and Linux; on Windows the files rely on the protection of the user folder).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from .agent import COMPACT_PREFIX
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


# ── Conversations kept for --continue and /resume ────────────────────────────
#
# Unlike saved sessions, these keep tool results, because the model needs them
# to pick the work up again. One file per conversation, in one folder per
# working directory: resume/<digest of the folder>/<conversation id>.json,
# owner-only. The file is replaced at each turn, and the MAX_CONVERSATIONS
# most recent conversations of a folder are kept. A save writes a temporary
# file of its own, <conversation id>.<random>.tmp, then puts it in place.
#
# Before version 0.17 there was a single file per working directory,
# resume/<digest>.json. It is taken over as a conversation of its own the first
# time the conversations of its folder are looked at.

MAX_CONVERSATIONS = 10
TITLE_LENGTH = 80
STALE_AFTER = 600  # seconds: no save takes that long, so a temporary file that old was left by one that was interrupted
_UNCHECKED = object()  # save_conversation: the caller does not say what copy it expects to find
_ID = re.compile(r"[0-9a-f]{8}")
_TEMPORARY = re.compile(r"([0-9a-f]{8})\.(?:.*\.)?tmp")  # group 1: the conversation it was written for


class SavedElsewhere(Exception):
    """The copy on disk is not the one the caller expected: another session saved the conversation meanwhile."""


def new_conversation_id() -> str:
    return uuid.uuid4().hex[:8]


def _digest(workdir: str) -> str:
    # surrogatepass: a folder whose name is not valid text still has its conversations.
    return hashlib.sha256(workdir.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def _conversations_dir(workdir: str) -> Path:
    return memory_dir() / "resume" / _digest(workdir)


def _conversation_file(workdir: str, conversation_id: str) -> Path:
    if not _ID.fullmatch(conversation_id):  # it becomes a file name: nothing but what new_conversation_id makes
        raise ValueError(f"not a conversation id: {conversation_id!r}")
    return _conversations_dir(workdir) / f"{conversation_id}.json"


def _legacy_file(workdir: str) -> Path:
    return memory_dir() / "resume" / f"{_digest(workdir)}.json"


def _stamp() -> str:
    """Now: local time with its offset, precise enough to tell two saves of the same second apart."""
    return datetime.now().astimezone().isoformat(timespec="microseconds")


def _instant(saved_at: str) -> float:
    """When a save was made, as a number to sort on. A time without an offset
    (the file of an older version) is local time; one that cannot be read is the oldest."""
    try:
        return datetime.fromisoformat(saved_at).timestamp()
    except (ValueError, OverflowError, OSError):
        return 0.0


def _local_time(saved_at: str) -> str:
    """The same moment on this machine's clock, to the minute, for a list."""
    try:
        return datetime.fromisoformat(saved_at).astimezone().strftime("%Y-%m-%d %H:%M")
    except (ValueError, OverflowError, OSError):
        return "unknown"


def _encode(obj):
    if isinstance(obj, (bytes, bytearray)):
        return {"__bytes__": base64.b64encode(bytes(obj)).decode("ascii")}
    raise TypeError(f"not serialisable: {type(obj).__name__}")


def _restore(obj, key: str = ""):
    """Give back the bytes that _encode wrote as {"__bytes__": ...}. The input of
    a tool call is left as it is: it is the model's own JSON and may hold an
    object of that very shape. Anything that does not decode is left as it is too."""
    if key == "input":
        return obj
    if isinstance(obj, list):
        return [_restore(item) for item in obj]
    if isinstance(obj, dict):
        if set(obj) == {"__bytes__"} and isinstance(obj["__bytes__"], str):
            try:
                return base64.b64decode(obj["__bytes__"], validate=True)
            except ValueError:
                return obj
        return {name: _restore(value, name) for name, value in obj.items()}
    return obj


def conversation_title(messages: list[dict]) -> str:
    """The first thing the user wrote, on one line: what a conversation is known by in a list."""
    for message in messages:
        if message.get("role") != "user":
            continue
        for block in message.get("content") or []:
            text = block.get("text") if isinstance(block, dict) else None
            if not isinstance(text, str) or not text.strip():
                continue
            if text.startswith(COMPACT_PREFIX):
                return "(a conversation already compacted into a summary)"
            return _one_line(text)
    return "(no message from the user)"


def _one_line(text: str) -> str:
    """The first line of a text, in plain characters and of limited length. It is
    printed in a list, and what was pasted into a message, or written in a file,
    may hold codes that move the cursor or change colours."""
    lines = text.strip().splitlines()
    line = " ".join("".join(ch if ch.isprintable() else " " for ch in lines[0]).split()) if lines else ""
    return line[:TITLE_LENGTH] + ("..." if len(line) > TITLE_LENGTH else "")


def _title(data: dict) -> str:
    """The title a conversation file gives, or the one its messages give."""
    return _one_line(str(data.get("title") or "")) or conversation_title(data["messages"])


def _read(path: Path, workdir: str) -> Optional[dict]:
    """What a conversation file holds, or None when it is not a usable conversation of this folder.
    Whatever the file holds, this never raises: one bad file must not stop the others being read."""
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    return _parse(raw, workdir)


def _parse(raw: bytes, workdir: str) -> Optional[dict]:
    """The conversation that the bytes of a file hold, or None, as for _read."""
    try:
        data = _restore(json.loads(raw.decode("utf-8")))
    except (ValueError, TypeError, RecursionError):
        return None
    messages = data.get("messages") if isinstance(data, dict) else None
    if not isinstance(messages, list) or not messages or data.get("workdir") != workdir:
        return None
    usable = all(
        isinstance(m, dict) and m.get("role") in ("user", "assistant")
        and isinstance(m.get("content"), list) and m["content"]
        for m in messages
    )
    return data if usable else None


def _write(
    workdir: str, conversation_id: str, messages: list[dict], title: str, saved_at: str, expect=_UNCHECKED,
) -> None:
    path = _conversation_file(workdir, conversation_id)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # A temporary file of its own for each save (created owner-only): two sessions
    # that save the same conversation at the same moment do not write into each other.
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f"{conversation_id}.", suffix=".tmp")
    tmp = Path(name)
    try:
        # ensure_ascii: plain ASCII on disk, so that no character can fail to be
        # written (a lone surrogate from a tool call, for instance) and stop the save.
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"workdir": workdir, "title": title, "saved_at": saved_at, "messages": messages}, f,
                      ensure_ascii=True, default=_encode)
        # Writing took time: the copy on disk is looked at again at the last moment, so
        # that what another session saved meanwhile is not replaced without a word.
        if expect is not _UNCHECKED and conversation_mark(workdir, conversation_id) != expect:
            raise SavedElsewhere(conversation_id)
        os.replace(tmp, path)
    except BaseException:
        _remove(tmp)  # the copy saved before is intact, and no half-written one is left
        raise


def conversation_mark(workdir: str, conversation_id: str) -> Optional[tuple]:
    """What tells one written copy of a conversation from the next, without
    reading it; None when there is no file. A session that finds another mark
    than the one it left knows that another session has saved in between."""
    try:
        found = _conversation_file(workdir, conversation_id).stat()
    except OSError:
        return None
    return found.st_ino, found.st_mtime_ns, found.st_size


def save_conversation(
    workdir: str, conversation_id: str, messages: list[dict], title: str = "", expect=_UNCHECKED,
) -> None:
    """Write one conversation, in place of what was saved under the same id.
    With no message left (after /clear), its file is removed.
    `expect` is the mark of the copy the caller believes is on disk (None for no
    file): if another one is found when the new copy is ready, SavedElsewhere
    is raised and nothing is replaced."""
    path = _conversation_file(workdir, conversation_id)
    if not messages:
        path.unlink(missing_ok=True)
        _sweep(workdir, {conversation_id})
        return
    is_new = not path.exists()
    _write(workdir, conversation_id, messages, title or conversation_title(messages), _stamp(), expect)
    gone = set()
    if is_new:  # the only moment their number grows
        for old in list_conversations(workdir)[MAX_CONVERSATIONS:]:
            if old["id"] != conversation_id and _remove(_conversation_file(workdir, old["id"])):
                gone.add(old["id"])  # one that stays goes the next time
    _sweep(workdir, gone)


def _sweep(workdir: str, gone: set) -> None:
    """Remove what interrupted saves left behind: for the conversations named,
    and whatever is old enough that no save can still be writing it."""
    left_by_an_older_version = _legacy_file(workdir).with_suffix(".tmp")
    for owner, leftover in [*_temporary_files(workdir), ("", left_by_an_older_version)]:
        if owner in gone or _age(leftover) > STALE_AFTER:
            _remove(leftover)


def list_conversations(workdir: str) -> list[dict]:
    """The conversations saved for this folder, most recent first. Each one:
    id, saved_at, when (the same moment on this machine's clock, for display),
    title, and messages (how many there are)."""
    _adopt_legacy(workdir)
    found = []
    try:
        paths = list(_conversations_dir(workdir).glob("*.json"))
    except OSError:
        paths = []
    for path in paths:
        data = _read(path, workdir) if _ID.fullmatch(path.stem) else None
        if data is not None:
            saved_at = str(data.get("saved_at") or "")
            found.append({
                "id": path.stem,
                "saved_at": saved_at,
                "when": _local_time(saved_at),
                "title": _title(data),
                "messages": len(data["messages"]),
            })
    return sorted(found, key=lambda c: (_instant(c["saved_at"]), c["saved_at"], c["id"]), reverse=True)


def load_conversation(workdir: str, conversation_id: str) -> tuple[list[dict], str]:
    """The messages and the title of one conversation; ([], "") when it is not there or not usable."""
    data = _read(_conversation_file(workdir, conversation_id), workdir)
    if data is None:
        return [], ""
    return data["messages"], _title(data)


def _remove(path: Path) -> bool:
    """Remove a file. False when it could not be done (on Windows, a file another
    program has open at that moment): the caller goes on with the others."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return False
    return True


def _temporary_files(workdir: str) -> list[tuple[str, Path]]:
    """The temporary files of the folder, each with the id of the conversation it was written for."""
    try:
        paths = list(_conversations_dir(workdir).iterdir())
    except OSError:
        return []
    named = ((_TEMPORARY.fullmatch(path.name), path) for path in paths)
    return [(match.group(1), path) for match, path in named if match]


def _age(path: Path) -> float:
    """Seconds since a file was last written; 0 when that cannot be known."""
    try:
        return time.time() - path.stat().st_mtime
    except OSError:
        return 0.0


def delete_conversations(workdir: str, keep: str = "") -> tuple[int, int]:
    """Forget the conversations saved for this folder, except the one named.
    Returns two numbers about those that list_conversations gives: how many
    were removed, and how many could not be."""
    listed = {conversation["id"] for conversation in list_conversations(workdir)}
    try:
        paths = list(_conversations_dir(workdir).iterdir())
    except OSError:
        paths = []
    removed = stayed = 0
    for path in paths:
        # A file that is not listed holds a conversation too: one that was damaged,
        # or what an interrupted save left behind. Forgetting takes it as well.
        if path.suffix != ".json" or not _ID.fullmatch(path.stem) or path.stem == keep:
            continue
        gone = _remove(path)
        if path.stem in listed:
            removed, stayed = removed + gone, stayed + (not gone)
    for owner, leftover in _temporary_files(workdir):
        if owner != keep:
            _remove(leftover)
    _remove(_legacy_file(workdir))  # still there only when it could not be taken over
    _remove(_legacy_file(workdir).with_suffix(".tmp"))  # what a save of that version may have left
    return removed, stayed


def _adopt_legacy(workdir: str) -> None:
    """Turn the single file an older version kept for this folder into a conversation.
    Its id depends only on what the file holds, so doing it twice gives the same file."""
    legacy = _legacy_file(workdir)
    try:
        raw = legacy.read_bytes()
    except OSError:
        return  # none
    data = _parse(raw, workdir)
    if data is None:
        return  # damaged: left as it is, as before
    try:
        conversation_id = hashlib.sha256(raw).hexdigest()[:8]
        # Already taken over (the old file came back, from a backup for instance): what was
        # said since then in that conversation is not replaced by the old content.
        if not _conversation_file(workdir, conversation_id).exists():
            saved_at = str(data.get("saved_at") or "")
            _write(workdir, conversation_id, data["messages"], conversation_title(data["messages"]), saved_at)
        # Saved again meanwhile by an older version still at work: that copy is for the next time.
        if legacy.read_bytes() == raw:
            legacy.unlink(missing_ok=True)
    except (OSError, ValueError, TypeError, RecursionError):
        pass  # tried again the next time
