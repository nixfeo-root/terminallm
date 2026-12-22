"""`/export`: the conversation written as a Markdown document, for people to read.

It holds what the user wrote, what the model answered, the tools it called and
a shortened view of what they returned. Hidden reasoning is left out. Nothing
is changed in the conversation, and an existing file is never replaced.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from markdown_it import MarkdownIt

from .agent import COMPACT_PREFIX, COMPACT_RESUME
from .bedrock import visible_text
from .tools import ToolBox, ToolError

CLIP = 2_000  # characters kept of one tool call, tool result or attached file
MAX_NUMBERED = 99  # terminallm-conversation-<date>-<time>-2.md, -3.md, ...

# Files attached to a message. `@path` adds <file path="...">, with the header
# written by read_file on the next line; `/file` adds <file name="...">, with a
# code fence on the next line. Anything else that looks like these tags was
# typed by the user or belongs to the content of a file.
_ATTACHED = re.compile(
    r'^<file (?:path="(?P<at>.*)">\n(?=# (?P=at) \()|name="(?P<file>.*)">\n(?=```))', re.MULTILINE
)
_CLOSING = "</file>"

# The preset stops reading a text at a list ten levels deep (maxNesting 20), and
# what follows would be taken for an open block: the limit is raised.
_MARKDOWN = MarkdownIt("commonmark", options_update={"maxNesting": 100})
_PROBE = "terminallm-end-of-part"  # a paragraph written after a text, to see how it is read


class ExportError(Exception):
    """Why the conversation could not be exported, in words for the user."""


# ── The document ─────────────────────────────────────────────────────────────

def to_markdown(messages: list[dict], model: str = "", folder: str = "", when: Optional[datetime] = None) -> str:
    """The conversation as Markdown. One section per speaker; the tools the
    model called and what they returned stay inside the model's section."""
    when = when or datetime.now()
    facts = [f"- Exported: {when:%Y-%m-%d %H:%M}"]
    if model:
        facts.append(f"- Model when exported: {model}")
    if folder:
        facts.append(f"- Folder: {folder}")
    parts = ["# TerminaLLM conversation", "\n".join(facts)]
    section = ""

    def under(title: str) -> None:
        nonlocal section
        if section != title:
            parts.append(f"## {title}")
            section = title

    for message in messages:
        from_model = message.get("role") == "assistant"
        written = len(parts)
        for block in message.get("content") or []:
            if not isinstance(block, dict):
                continue
            if "toolUse" in block:
                call = block["toolUse"] if isinstance(block["toolUse"], dict) else {}
                under("Assistant")
                parts.append(f"**Tool call:** `{call.get('name', '?')}`")
                parts.append(_fenced(_clip(_arguments(call.get("input"))), "json"))
            elif "toolResult" in block:
                returned = block["toolResult"] if isinstance(block["toolResult"], dict) else {}
                items = returned.get("content") if isinstance(returned.get("content"), list) else []
                text = "\n".join(str(c["text"]) for c in items if isinstance(c, dict) and "text" in c)
                parts.append("**Result:**")
                parts.append(_fenced(_clip(text.strip("\n"))))
            elif "image" in block:
                under("Assistant" if from_model else "User")
                image = block["image"] if isinstance(block["image"], dict) else {}
                parts.append(f"*[image: {image.get('format', 'unknown format')}]*")
            elif "text" not in block:
                continue  # hidden reasoning and anything else that was never shown
            elif from_model:
                text = visible_text(str(block["text"])).strip()
                if text:
                    under("Assistant")
                    parts.append(_contained(text))
            elif str(block["text"]).startswith(COMPACT_PREFIX):
                summary = str(block["text"])[len(COMPACT_PREFIX):].removesuffix(COMPACT_RESUME).strip()
                under("Summary of the earlier conversation")
                parts.append("*The conversation before this point was replaced by this summary to save context.*")
                parts.append(_contained(summary))
            else:
                typed, files = _attachments(str(block["text"]))
                under("User")
                if typed.strip():
                    parts.append(_contained(typed.strip()))
                for path, content in files:
                    parts.append(f"**Attached file:** `{path}`")
                    parts.append(_fenced(_clip(content)))
        if from_model and len(parts) == written:
            # Only notes the user never saw: the turn is still shown, or the
            # messages before and after it would read as one.
            under("Assistant")
            parts.append("*(no visible answer)*")
    return "\n\n".join(parts) + "\n"


def _ends_clean(text: str) -> bool:
    """True when a paragraph written after `text` is read as a paragraph of its
    own: no code block or HTML block of the text is still open at its end."""
    tokens = _MARKDOWN.parse(f"{text}\n\n{_PROBE}")
    return (
        len(tokens) >= 3 and tokens[-3].type == "paragraph_open" and tokens[-3].level == 0
        and tokens[-2].content == _PROBE
    )


def _contained(text: str) -> str:
    """Free text (an answer, a message, a summary), kept as it is when it ends
    cleanly. An answer cut inside a code block gets the closing fence it lacks;
    anything else left open (an HTML comment, for instance) is shown as a
    literal block. Otherwise the sections written after it would be displayed
    as part of it."""
    if _ends_clean(text):
        return text
    tokens = _MARKDOWN.parse(text)
    if tokens and tokens[-1].type == "fence" and tokens[-1].level == 0:
        closed = f"{text}\n{tokens[-1].markup}"
        if _ends_clean(closed):
            return closed
    return _fenced(text)


def _arguments(tool_input) -> str:
    try:
        short = json.dumps(tool_input, ensure_ascii=False, default=str)
        return short if len(short) <= 100 else json.dumps(tool_input, indent=2, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(tool_input)


def _clip(text: str) -> str:
    if len(text) <= CLIP:
        return text
    return text[:CLIP] + f"\n... [{len(text) - CLIP:,} more characters not shown]"


def _fenced(text: str, language: str = "") -> str:
    """A code block whose fence is longer than any run of backticks inside it."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{language}\n{text}\n{fence}"


def _attachments(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Split a user message into what was typed and the files attached to it."""
    whole = text.rstrip()
    starts = list(_ATTACHED.finditer(whole))
    if not starts or not whole.endswith(_CLOSING):
        return text, []  # typed by the user: kept as it is
    # A file may hold lines that look like the start of an attachment: a later
    # start counts only right after the closing tag of the attachment before it.
    starts = [starts[0]] + [s for s in starts[1:] if whole.endswith(_CLOSING + "\n\n", 0, s.start())]
    files: list[tuple[str, str]] = []
    for start, following in zip(starts, [*starts[1:], None], strict=True):
        body = whole[start.end():following.start() if following else len(whole)].rstrip()
        name = start["at"] if start["at"] is not None else start["file"]
        files.append((name, _unfenced(body[:-len(_CLOSING)].strip("\n")).rstrip("\n")))
    return text[:starts[0].start()], files


def _unfenced(text: str) -> str:
    """`/file` wraps the content in a code fence: take it off, it gets a new one."""
    lines = text.split("\n")
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1])
    return text


# ── The file ─────────────────────────────────────────────────────────────────

def default_name(when: datetime) -> str:
    return f"terminallm-conversation-{when:%Y%m%d-%H%M}.md"


def _has_extension(path: Path) -> bool:
    """A last dot starts an extension when a short word beginning with a letter
    follows it: "talk.txt" has one; "review-0.15.0", "review-0.15.0rc1",
    "notes 22.12" and "talk with Dr. Martin" have none."""
    extension = path.suffix[1:]
    return extension.isalnum() and extension[:1].isalpha() and len(extension) <= 8


def save(
    messages: list[dict], toolbox: ToolBox, raw: str = "", model: str = "", when: Optional[datetime] = None,
) -> Path:
    """Write the conversation to a new Markdown file inside the working
    directory and return its path. `raw` is what the user typed after
    /export: nothing, a file name, or a folder."""
    when = when or datetime.now()
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
        raw = raw[1:-1].strip()  # a name with spaces, written the way a shell wants it
    separators = tuple(s for s in (os.sep, os.altsep) if s)
    try:
        typed = Path(raw)
        # "~", "~/x" and "~user/" are expanded: left alone, they would become a folder named "~"
        # here. A single name that only starts with "~" ("~draft.md") is an ordinary file name.
        if len(typed.parts) != 1 or typed.parts[0] == "~" or raw.endswith(separators):
            typed = typed.expanduser()
        target = toolbox.safe_path(str(typed))  # no name is ".": the working directory itself
    except ToolError:
        raise ExportError(
            f"Not exported: {raw or '.'} is outside the working directory. Give a name inside {toolbox.workdir}."
        ) from None
    except (RuntimeError, ValueError, OSError) as e:  # no such user, a link to itself, a character no name can hold
        reason = str(e).rstrip(".")
        raise ExportError(f"Not exported: {raw or '.'} cannot be used as a file name here ({reason}).") from None
    text = to_markdown(messages, model=model, folder=toolbox.workdir.name, when=when)
    made: list[Path] = []
    try:
        # The working directory counts as a folder even when it has been removed since the start.
        chosen_for_the_user = (
            not raw or raw.endswith(separators) or target == toolbox.workdir or target.is_dir()
        )
        if chosen_for_the_user:
            target = target / default_name(when)
        elif not _has_extension(target):
            target = target.with_name(target.name + ".md")
        candidates = [target]
        if chosen_for_the_user:
            candidates += [
                target.with_name(f"{target.stem}-{n}{target.suffix}") for n in range(2, MAX_NUMBERED + 1)
            ]
        made = [p for p in (target.parent, *target.parent.parents) if not p.exists()]  # deepest first
        target.parent.mkdir(parents=True, exist_ok=True)
        for candidate in candidates:
            if os.path.lexists(candidate):
                continue  # a file, a folder or a link, even a link that leads nowhere
            try:
                # "x": the file must not exist. newline="": written exactly as built.
                # errors="replace": a character that cannot be encoded (a lone surrogate
                # from a tool call) becomes "?" where it would otherwise stop the export.
                f = open(candidate, "x", encoding="utf-8", errors="replace", newline="")
            except FileExistsError:
                continue
            try:
                with f:
                    f.write(text)
            except BaseException:
                candidate.unlink(missing_ok=True)  # nothing half-written is left behind
                raise
            return candidate
    except (OSError, ValueError) as e:
        for folder in made:  # nor the folders made for it
            try:
                folder.rmdir()
            except OSError:
                continue  # never made, or no longer empty: the ones above are still tried
        raise ExportError(f"Not exported: {e}") from None
    shown = target.relative_to(toolbox.workdir)
    raise ExportError(f"Not exported: {shown} already exists, and it is never replaced. Give another name.")
