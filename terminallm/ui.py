"""Terminal interface (Rich + prompt_toolkit)."""

from __future__ import annotations

import os
import re
import sys
import unicodedata
import webbrowser
from pathlib import Path
from typing import Callable, NamedTuple, Optional

from prompt_toolkit import PromptSession
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory, InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style
from rich.console import Console, ConsoleOptions, RenderResult
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import InvalidResponse, Prompt
from rich.rule import Rule
from rich.segment import Segment
from rich.spinner import Spinner
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from .agent import AgentEvents
from .bedrock import visible_text
from .config import config_dir, ensure_dirs
from .pricing import format_cost
from .tools import ApprovalRequest

console = Console()


def set_console(new_console: Console) -> None:
    global console
    console = new_console


PT_STYLE = Style.from_dict({"prompt": "ansicyan bold", "bottom-toolbar": "noreverse ansibrightblack"})

BANNER = """
[bold cyan]  ▌ Termina[/bold cyan][bold white]LLM[/bold white]
[dim]  ▌ agent CLI for Amazon Bedrock · terminallm.com[/dim]
"""

HELP_TEXT = """
[bold cyan]Commands[/bold cyan]

[bold white]General[/bold white]
  /help               Show this help
  /exit, /quit        Quit (Ctrl+D also works)
  /clear              Clear the screen and the conversation
  /compact \\[focus]    Summarise the conversation to free context
  /export \\[file]      Save the conversation as Markdown in this folder
  /resume \\[number]    Continue another saved conversation of this folder
  /resume clear       Forget the other saved conversations of this folder
  /usage              Token usage and current context size

[bold white]Skills[/bold white] (the model loads them by itself when a task matches)
  /skill              List available skills
  /skill <name>       Pin a skill for the session (e.g. /skill code)
  /skill off          Unpin the current skill
  /skill custom <prompt>   Use a one-off custom skill

[bold white]Tools[/bold white]
  /tools              Show tool status and working directory
  /tools on|off       Enable or disable file and shell tools
  /plan, /plan off    Plan mode: the model explores and proposes, files stay untouched
  /todos              Show the model's task list
  /undo               Put back the files changed in the last turn (again to go further back)
  /permissions        Show "always allow" rules; /permissions clear removes them
  /mcp                Show connected MCP servers and their tools
  /mcp logout <name>  Forget the sign-in of an OAuth MCP server
  /hooks              Show your hooks (commands run before and after tool calls)

[bold white]Prompt[/bold white]
  /system <prompt>    Set a system prompt for this session
  /system off         Remove it
  /file <path>        Send a file's content to the model
  /paste              Multi-line input (finish with @@ on its own line)

[bold white]Memory[/bold white] (per working directory)
  /memory             Show the memory injected for this project
  /memory clear       Clear this project's long-term memory
  /memory clear all   Clear long-term memory for every project
  /history            Recent sessions in this project

[bold white]Configuration[/bold white]
  /config             Show the current configuration
  /setup              Set AWS profile, region and model
  /doctor             Check AWS access, the model and your settings
  /model <id>         Change the Bedrock model
  /models \\[filter]    List models and inference profiles in this region
  /tokens <n>         Change max output tokens

[bold white]Input[/bold white]
  @path               Attach a file to your message (Tab completes paths)
  Tab                 Complete commands, skill names and @files
  Alt+Enter           New line (or Esc then Enter); pasted text keeps its lines
  Typing ahead        One line typed while the model works is sent when its answer ends;
                      anything else typed then waits in the input line for Enter
                      (macOS, Linux; not in a dumb terminal)
  /<name> \\[args]      Your own command from .terminallm/commands/<name>.md

[dim]Ctrl+C interrupts a response. Use ↑↓ for input history.
`terminallm --continue` picks up the last conversation of this folder;
`terminallm --resume` lets you choose among the saved ones.[/dim]
"""


# ── Simple output helpers ────────────────────────────────────────────────────

def print_banner() -> None:
    console.print(BANNER)


def print_help() -> None:
    console.print(Panel(HELP_TEXT, border_style="cyan", padding=(0, 1)))


def print_rule(title: str = "", style: str = "dim") -> None:
    console.print(Rule(title, style=style))


# emoji=False in the four helpers: a message is shown as it is. A path, a title or
# a model name holding ":name:" is not a request for an emoji.

def print_error(msg: str) -> None:
    console.print(f"[bold red]✗[/bold red] {escape(str(msg))}", emoji=False)


def print_success(msg: str) -> None:
    console.print(f"[bold green]✓[/bold green] {escape(str(msg))}", emoji=False)


def print_warning(msg: str) -> None:
    console.print(f"[bold yellow]![/bold yellow] {escape(str(msg))}", emoji=False)


def print_info(msg: str) -> None:
    console.print(f"[bold cyan]·[/bold cyan] {escape(str(msg))}", emoji=False)


def print_usage(usage: dict, prefix: str = "", cost: Optional[float] = None) -> None:
    """`cost` is an estimate in US dollars from the user's own prices; None = no price known."""
    cached = usage.get("cacheReadInputTokens", 0)
    total_in = usage.get("inputTokens", 0) + cached + usage.get("cacheWriteInputTokens", 0)
    cache_note = f" ({cached:,} cached)" if cached else ""
    cost_note = f" · about {format_cost(cost)}" if cost is not None else ""
    console.print(
        f"[dim]{prefix}{total_in:,} tokens in{cache_note} · {usage.get('outputTokens', 0):,} out{cost_note}[/dim]"
    )


def print_cost_notes(unpriced: list[str], problems: list[str], has_cost: bool, path: str) -> None:
    for problem in problems:
        print_warning(f"{problem} (in {path}): not used.")
    if unpriced and has_cost:
        print_info(f"The cost leaves out {', '.join(unpriced)}: no price set for it.")
    elif unpriced:
        console.print(
            f"[dim]To see costs, add your prices for {escape(', '.join(unpriced))} to {escape(path)}, "
            "in US dollars per million tokens:\n"
            f'  "prices": {{"{escape(unpriced[0])}": {{"input": 0.00, "output": 0.00}}}}[/dim]',
            soft_wrap=True,
        )


def print_panel(text: str, title: str) -> None:
    console.print(Panel(escape(text), title=f"[bold cyan]{title}[/bold cyan]", border_style="cyan", padding=(0, 1)))


def print_skills_table(skills: list, active: Optional[str] = None) -> None:
    table = Table(show_header=True, header_style="bold cyan", border_style="dim")
    table.add_column("Command", style="bold white")
    table.add_column("", width=3)
    table.add_column("Description", style="dim")
    table.add_column("From", style="dim")
    for skill in skills:
        mark = " [green](pinned)[/green]" if skill.name == active else ""
        table.add_row(f"/skill {skill.name}", skill.icon, escape(skill.description) + mark, skill.source)
    table.add_row("/skill custom <prompt>", "⚡", "Use a one-off custom skill", "")
    console.print(table)
    console.print(
        "[dim]The model loads a skill by itself when a task matches. /skill <name> pins one for "
        "the whole session.\nAdd your own: ~/.terminallm/skills/<name>/SKILL.md or "
        ".terminallm/skills/<name>/SKILL.md in a project.[/dim]"
    )


def print_models_table(models: list[dict], current: str) -> None:
    if not models:
        print_info("No model matches.")
        return
    table = Table(show_header=True, header_style="bold cyan", border_style="dim")
    table.add_column("Model ID", style="bold white")
    table.add_column("Name", style="dim")
    table.add_column("Provider", style="dim")
    table.add_column("Kind", style="dim")
    for m in models:
        mark = " [green](current)[/green]" if m["id"] == current else ""
        table.add_row(escape(m["id"]) + mark, escape(m["name"]), escape(m["provider"]), m["kind"])
    console.print(table)
    console.print("[dim]Switch with /model <id>. Tools need a model that supports tool use.[/dim]")


def status(message: str):
    """Context manager showing a spinner on a terminal, nothing otherwise."""
    return console.status(f"[dim]{escape(message)}[/dim]", spinner="dots")


def print_history_table(sessions: list[dict]) -> None:
    if not sessions:
        print_info("No saved session for this project.")
        return
    table = Table(show_header=True, header_style="bold cyan", border_style="dim")
    table.add_column("ID", style="dim", width=10)
    table.add_column("Date", width=16)
    table.add_column("Skill", width=10)
    table.add_column("Msgs", width=5, justify="right")
    table.add_column("Summary", style="dim")
    for s in sessions:
        summary = s["summary"]
        table.add_row(
            s["id"], s["date"], s["skill"], str(s["messages"]),
            escape(summary[:80] + ("..." if len(summary) > 80 else "")),
        )
    console.print(table)


def print_conversations(conversations: list[dict], current: str = "", elsewhere: str = "") -> None:
    """The conversations saved for this folder, numbered from the most recent.
    `current` is the id of the one in progress; `elsewhere`, the id of the one on
    screen when another session has saved it since: its row is then that other copy."""
    table = Table(show_header=True, header_style="bold cyan", border_style="dim")
    table.add_column("#", justify="right", style="bold white")
    table.add_column("Last used", width=16)
    table.add_column("Msgs", justify="right")
    table.add_column("Started with", style="dim")
    for number, conversation in enumerate(conversations, 1):
        # Text, not markup: a title is shown as it was typed, brackets and colons included.
        title = Text(conversation["title"])
        if conversation["id"] == current:
            title.append("  (in progress)", style="green")
        elif conversation["id"] == elsewhere:
            title.append("  (continued in another session)", style="yellow")
        table.add_row(str(number), Text(conversation["when"]), str(conversation["messages"]), title)
    console.print(table)


def count_messages(number: int) -> str:
    """"1 message", "2 messages": a conversation compacted into a summary holds one."""
    return f"{number} message" if number == 1 else f"{number} messages"


def conversation_number(typed: str) -> int:
    """The number a user typed for a conversation; 0, which no conversation has,
    for anything that is not a plain number of reasonable length."""
    typed = typed.strip()
    return int(typed) if typed.isascii() and typed.isdigit() and len(typed) <= 6 else 0


def ask_conversation() -> Optional[int]:
    """The number typed by the user, or None for Enter, Ctrl+C or the end of input."""
    try:
        before_question()
        answer = Prompt.ask(
            "[bold cyan]Continue which one?[/bold cyan] Its number, or Enter to leave things as they are",
            default="", show_default=False, console=console,
        ).strip()
    except (KeyboardInterrupt, EOFError):
        console.print()
        return None
    return conversation_number(answer) if answer else None


def print_config_table(cfg: dict) -> None:
    table = Table(show_header=False, border_style="dim", padding=(0, 1))
    table.add_column("Key", style="bold cyan")
    table.add_column("Value", style="white")
    labels = {
        "model_id": "Model",
        "region": "AWS region",
        "profile": "AWS profile",
        "max_tokens": "Max output tokens",
        "max_turns": "Max model calls per message",
        "shell_timeout": "Shell timeout (s)",
        "compact_threshold": "Auto-compact above (tokens)",
        "prompt_caching": "Explicit prompt caching",
        "tools_enabled": "Tools",
        "memory_enabled": "Memory",
        "streaming": "Streaming",
        "current_skill": "Active skill",
        "prices": "Prices set for",
    }
    for key, label in labels.items():
        val = cfg.get(key)
        if key == "prices":
            val = ", ".join(val) if isinstance(val, dict) and val else None
        if val is None:
            shown = "[dim]default[/dim]" if key in ("profile", "region") else "[dim]none[/dim]"
        elif isinstance(val, bool):
            shown = "[green]on[/green]" if val else "[red]off[/red]"
        else:
            shown = Text(str(val))  # as it is: a profile named "a:key:b" is not a request for an emoji
        table.add_row(label, shown)
    console.print(Panel(table, title="[bold cyan]Configuration[/bold cyan]", border_style="cyan"))


# ── Streaming display ────────────────────────────────────────────────────────

class _Tail:
    """Renders only the last lines of a Markdown document, so a live region
    never grows taller than the terminal."""

    def __init__(self, text: str):
        self.text = text

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        lines = console.render_lines(Markdown(self.text), options, pad=False)
        keep = max(3, console.size.height - 4)
        for line in lines[-keep:]:
            yield from line
            yield Segment.line()


class StreamRenderer:
    """Shows a response while it streams, then prints it once as Markdown.

    On a terminal: a transient live region (spinner, then the tail of the
    text) replaced at the end by the final rendering. Otherwise: plain text.
    """

    def __init__(self) -> None:
        self.text = ""
        self._live: Optional[Live] = None

    def start(self) -> None:
        self.text = ""
        if console.is_terminal:
            self._live = Live(
                Spinner("dots", text=" [dim]Thinking...[/dim]"),
                console=console, transient=True, refresh_per_second=8,
            )
            self._live.start()

    def feed(self, chunk: str) -> None:
        self.text += chunk
        if self._live is not None:
            shown = visible_text(self.text, streaming=True)
            if shown.strip():
                self._live.update(_Tail(shown))

    def stop(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None
        shown = visible_text(self.text)
        if shown.strip():
            if console.is_terminal:
                console.print(Markdown(shown))
            else:
                console.print(shown, markup=False, highlight=False)
        self.text = ""


_TOOL_ICONS = {
    "read_file": "📖", "edit_file": "✏️ ", "write_file": "📝",
    "list_dir": "📁", "search_files": "🔍", "run_shell": "⚡", "load_skill": "🎓",
    "web_fetch": "🌐", "run_subagent": "🤖",
}


def compact_note(tokens_before: int, done: bool, reason: str = "") -> str:
    if done:
        return f"Context was large ({tokens_before:,} tokens): conversation compacted into a summary, work continues."
    note = f"Context is large ({tokens_before:,} tokens) but compaction failed; continuing with the full conversation."
    return f"{note} {reason}" if reason else note


class TerminalEvents(AgentEvents):
    """Agent events rendered in the terminal."""

    def __init__(self) -> None:
        self.renderer = StreamRenderer()

    def on_stream_start(self) -> None:
        self.renderer.start()

    def on_text(self, chunk: str) -> None:
        self.renderer.feed(chunk)

    def on_stream_end(self) -> None:
        self.renderer.stop()

    def on_tool_call(self, name: str, tool_input: dict) -> None:
        if name == "update_todos":
            return  # the list itself is shown instead
        summary = _tool_summary(tool_input)
        console.print(f"[dim]{_TOOL_ICONS.get(name, '🔧')} {escape(name)}[/dim] [cyan]{escape(summary)}[/cyan]")

    def on_compact(self, tokens_before: int, done: bool, reason: str = "") -> None:
        (print_info if done else print_warning)(compact_note(tokens_before, done, reason))

    def on_tool_result(self, name: str, result: str, is_error: bool) -> None:
        if name == "update_todos" and not is_error:
            return
        lines = result.splitlines() or [""]
        first = lines[0][:120]
        more = f" (+{len(lines) - 1} lines)" if len(lines) > 1 else ""
        style = "red" if is_error else "dim"
        console.print(f"  [{style}]↳ {escape(first)}{more}[/{style}]")


# ── Permission prompt ────────────────────────────────────────────────────────

ON_WINDOWS = os.name == "nt"


def discard_typed_ahead() -> None:
    """Forget the keys typed before a question is shown. An answer has to come
    after its question: a key pressed while the model was working must not
    answer what the model then asks for. This empties the terminal without
    looking at what it holds: it is for where those keys cannot be taken instead
    (take_typed_ahead), a Windows console or a terminal that cannot be read."""
    try:
        if not sys.stdin.isatty():
            return  # a pipe or a file: what it holds was written to be the answer
        if ON_WINDOWS:
            import msvcrt

            while msvcrt.kbhit():
                msvcrt.getwch()
        else:
            import termios

            termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    except Exception:  # noqa: BLE001 - whatever the terminal answers, the question is still asked
        pass


TAKE_QUIET = 0.1  # seconds without a key for the keyboard to be quiet: a long paste arrives in pieces
TAKE_BYTES = 1_000_000  # how much of what was typed a take keeps: the rest is read and dropped
TAKE_LOOKS = 50  # how many times a take looks at most: a terminal that is gone always says it can be read


def take_typed_ahead(wait: float = 0) -> str:
    """Take out of the terminal what was typed and not read yet: whole lines and
    the line not ended yet. It waits `wait` seconds for a first key: with 0 and
    nothing typed it returns at once. Once something has come it goes on until
    the keyboard has been quiet for TAKE_QUIET, however long that takes: a
    terminal holds only so much (about 1,000 characters on macOS), and a paste
    larger than that arrives in pieces, the next one when room is made. What
    arrives just as the take ends is taken too when the terminal reports it; a
    line not ended yet may stay there, in front of what is typed next. When
    more came than TAKE_BYTES, the text ends with "…". Returns "" on Windows,
    when the input is not a terminal, and when the terminal cannot be read this
    way."""
    text, _, cut = _take(wait)
    return text + ("…" if cut else "")


def _take(wait: float = 0) -> tuple[str, bool, bool]:
    """What take_typed_ahead takes, whether the terminal was read that way and
    left with nothing waiting, and whether more came than is kept. Where the
    terminal was not read, on Windows or with a terminal that cannot be read or
    that goes on saying it can be, there is nothing else to do before a question
    than to empty it."""
    typed, more, taken = b"", False, False
    try:
        if ON_WINDOWS or not sys.stdin.isatty():
            return "", False, False
        import select
        import termios

        fd = sys.stdin.fileno()
        before = termios.tcgetattr(fd)
        reading = termios.tcgetattr(fd)
        # Without line mode a line not ended yet can be read too; without echo the
        # rest of a paste is not printed over what is on screen.
        reading[3] &= ~(termios.ICANON | termios.ECHO)
        reading[6][termios.VMIN], reading[6][termios.VTIME] = 0, 0  # a read never waits
        some = False  # something has come: from then on the wait is for the keyboard to be quiet
        for _ in range(TAKE_LOOKS):
            try:
                termios.tcsetattr(fd, termios.TCSANOW, reading)  # not TCSAFLUSH: that throws the text away
                while select.select([fd], [], [], TAKE_QUIET if some else wait)[0]:
                    piece = os.read(fd, 65536)
                    if not piece:
                        break  # the terminal is gone
                    some = True
                    room = max(0, TAKE_BYTES - len(typed))
                    typed, more = typed + piece[:room], more or len(piece) > room
            finally:
                termios.tcsetattr(fd, termios.TCSANOW, before)
            # Line mode is back, and what arrived since the last look above is in the terminal.
            # Linux would give it to the next reader in one piece, and a reader keeps for itself
            # what it was given beyond its first line, where no take sees it. So one more look:
            # what the terminal reports then is taken as well, and nothing is emptied without
            # being seen. A line not ended yet is not reported in line mode (seen on macOS): it
            # stays, is echoed, and is read in front of what is typed next, so that the whole line
            # is judged, like a key pressed just before the question.
            if not select.select([fd], [], [], 0)[0]:
                taken = True
                break
    except Exception:  # noqa: BLE001 - a terminal that cannot be read this way is emptied as before
        pass
    try:
        text = typed.decode(sys.stdin.encoding or "utf-8", "replace")
    except Exception:  # noqa: BLE001 - an input that does not say how it is written
        text = typed.decode("utf-8", "replace")
    return text, taken, more


# ── What is typed while the tool is busy ─────────────────────────────────────
#
# During a turn nothing reads the keyboard: the terminal itself keeps what is
# typed. It is taken out at two moments only, each time once the keyboard is
# quiet: before a question, so that it is neither its answer nor lost, and
# before the input line is shown.

TYPED_AHEAD_IS_A_LOT = 1000  # a terminal in its ordinary mode keeps about that much of one line (1,024 on macOS)
# Arrow keys, function keys, and what a terminal answers to a question of the input line: not text.
# A string of the terminal's own (a title, a colour) is left out only when it is ended and stays
# on one line. Esc takes with it what follows, as Alt does: a whole key such as an arrow, or one
# character (after "[" or "O", the characters that would make a key of them), never a line break
# nor one of the four characters that begin a string. Esc pressed twice does so only in front of
# a key of the keyboard (an arrow, a function key, the mark of a paste): a sentence typed behind
# it stays whole, unless it begins as such a key does ("[A] first", "OAuth").
_KEY_SEQUENCE = re.compile(
    r"\x1b(?:\x1b(?:\[[0-9;]*[A-HP-SZ~]|O[A-HP-S])|\[[0-?]*[ -/]*[@-~]"
    r"|[\]P_^][^\x07\x1b\r\n]*(?:\x07|\x1b\\)|O[ -~]|[^\[\]P_^O\r\n])?",
)
# Bytes that were no text, as Python and the input line pass them on: no terminal can print them so.
_NOT_UNICODE = re.compile(r"[\ud800-\udfff]")
# Any control key but Tab and Enter, and bytes that were no text, under either of their marks.
_NOT_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff\ufffd]")


def _input_line_takes_text() -> bool:
    """Whether the input line can be shown with a text already in it. Not in a
    terminal that says it is "dumb" (the console of some editors): the input
    line is then a plain prompt, which neither shows such a text nor sends it."""
    try:
        from prompt_toolkit.utils import is_dumb_terminal

        return not is_dumb_terminal()
    except Exception:  # noqa: BLE001 - then as on any other terminal
        return True


def _read_too_early() -> str:
    """Keys the input line had read behind the Enter that ended it, when they came
    in one go with it. It keeps them for the next input line, where each of their
    lines would be sent as if typed there: they are taken out, to wait like the rest."""
    try:
        if ON_WINDOWS or not sys.stdin.isatty():
            return ""
        from prompt_toolkit.application.current import get_app_session
        from prompt_toolkit.input.typeahead import get_typeahead
        from prompt_toolkit.keys import Keys

        return "".join(
            press.data for press in get_typeahead(get_app_session().input)
            # Two marks of the input line's own are no keys: the end of a wait, and an interruption.
            if press.key != Keys.SIGINT and not (press.key == "?" and press.data == "_Flush")
        )
    except Exception:  # noqa: BLE001 - then the input line gives them itself, as before
        return ""


def typed_text(typed: str) -> str:
    """The text in what a keyboard sent: every Enter is a line break, the keys that
    are not text are left out, and bytes that were no text become the mark a
    terminal's own text has for them."""
    typed = _KEY_SEQUENCE.sub("", _NOT_UNICODE.sub("\ufffd", typed)).replace("\r\n", "\n").replace("\r", "\n")
    kept: list[str] = []
    for char in typed:
        if char in "\x7f\x08":  # Backspace, where the terminal did not apply it itself
            if kept and kept[-1] != "\n":
                kept.pop()
        elif char in "\n\t" or unicodedata.category(char) != "Cc":
            kept.append(char)
    return "".join(kept)


class _Taken(NamedTuple):
    """One look at what was typed: as the keyboard sent it, the text in it, whether
    the terminal was read and left with nothing waiting, whether it may not be what
    was meant (it was long, or had keys that are not text), and whether more came
    than a take keeps."""

    raw: str
    text: str
    quiet: bool
    check: bool
    cut: bool


class TypedAhead:
    """What the user typed while the tool was busy, and what becomes of it.

    One line of plain text, ended with Enter, is sent by itself, unless the turn
    before it failed, was interrupted or stopped short. Anything else waits in the
    input line for the user to read it and press Enter: several lines (a paste), a
    command, a line not ended, what was typed before a question."""

    def __init__(self) -> None:
        self.forget()

    def forget(self) -> None:
        self.kept = ""  # waiting for the input line, as it was typed: never sent by itself
        self.why = ""  # why it waits: "question" or "rest"
        self.cut = False  # it is only the start of what was typed: a take keeps so much (TAKE_BYTES)
        self.command_ahead = False  # the input line is shown with a command and a line being typed behind it

    def _take(self, wait: float = 0) -> _Taken:
        """What was typed and not read yet. The keys the input line had read too
        early come first, where the input line is one that can be given a text."""
        early = _read_too_early() if _input_line_takes_text() else ""
        typed, quiet, cut = _take(wait)
        raw = early + typed
        check = len(raw) >= TYPED_AHEAD_IS_A_LOT or bool(_NOT_TEXT.search(raw))
        return _Taken(raw, typed_text(raw), quiet, check, cut)

    def _add(self, text: str, taken: _Taken) -> None:
        """Keep this text for the input line. What is kept always waits there for Enter."""
        self.kept, self.cut = self.kept + text, self.cut or taken.cut
        if text.strip():  # blanks alone are only added to what is kept already, and leave it its reason
            self.why = "question"

    def keep(self, answers: tuple[str, ...] = ()) -> bool:
        """Before a question: what was typed until now is not its answer. Its text is
        kept for the input line and the user is told; blanks alone behind something
        kept already, and an Enter that ends a line begun earlier, are kept without
        a word. One of the question's own answers typed too early is no message
        either: it is dropped, and that is said.
        Where the input line cannot be given a text, what was typed is dropped
        without a word, as it always was there.
        Returns whether the terminal was read and left with nothing waiting: where
        it was not, what it still holds can only be emptied."""
        taken = self._take()
        said = taken.text.strip()
        if not _input_line_takes_text():
            return taken.quiet
        line_begun = bool(self.kept.rpartition("\n")[2].strip())  # what is kept stops in the middle of a line
        if said.lower() in answers and not line_begun:
            console.print("[dim]What you typed before this question was discarded.[/dim]")
        elif said or (line_begun and "\n" in taken.text) or (self.kept and taken.text.strip("\n")):
            # Text; or an Enter alone, which still ends the line begun; or blanks alone, which
            # belong to what is kept already: the space between two words, the start of a line.
            self._add(taken.text, taken)
        if said and (line_begun or said.lower() not in answers):
            first, more = said.splitlines()[0], said.count("\n")
            shown = first[:60] + ("…" if len(first) > 60 else "")
            lines = f" (+{more} line{'s' if more > 1 else ''})" if more else ""
            cut = ", only its start: it was very long" if taken.cut else ""
            console.print(Text(  # as it was typed: what looks like markup or a name for a picture is text
                f"Typed before this question: not its answer, kept for the input line{cut}: {shown}{lines}",
                style="dim",
            ))
        return taken.quiet

    def keep_behind(self, line: Optional[str] = None) -> str:
        """Right behind a line read at a question: what followed it within TAKE_QUIET.
        "" for nothing, Enter pressed again, or blanks alone, which go where what is
        kept already stops and nowhere when nothing is kept: a person typed that
        line. Anything else means the line belongs to a paste, or to text that some
        program types, and is no answer.
        "kept": the line and the text behind it are kept for the input line (`line`
        is the line read, when it was none of the question's answers; an empty one
        is kept as the line break it was). "behind": only what came behind it is
        kept, the line read being one of the answers, which is dropped: called
        without a line. "keys": nothing but keys that are not text followed, and nothing
        is kept. "discarded": the input line cannot be given a text, and what
        followed is dropped. "kept, cut" and "behind, cut": the same, when more
        followed than a take keeps."""
        taken = self._take(TAKE_QUIET)
        if not taken.raw.strip() and not taken.cut:
            if self.kept and taken.text.strip("\n"):
                self._add(taken.text.replace("\n", ""), taken)  # a space typed where what is kept stops
            return ""
        if not _input_line_takes_text():
            return "discarded"
        if not taken.text.strip():
            return "keys"
        self._add(("" if line is None else typed_text(line) + "\n") + taken.text, taken)
        return ("behind" if line is None else "kept") + (", cut" if taken.cut else "")

    def collect(self, may_send: bool) -> tuple[str, bool, str]:
        """Before the input line is shown: the text to put in it, whether it is sent
        without waiting for Enter, and why ("" when there is nothing to say).
        `may_send`: the turn just before, if any, came to its end normally."""
        if not _input_line_takes_text():
            self.forget()
            return "", False, ""  # nothing is taken: the plain prompt reads what was typed itself
        taken = self._take()
        text, why, cut = self.kept + taken.text, self.why, self.cut or taken.cut
        self.forget()
        # The lines ended with Enter, and the line being typed. No line is changed: only the blank
        # lines at both ends go, and a line begun with nothing but blanks is not a line yet.
        *whole, typing = text.split("\n")
        typing = typing if typing.strip() else ""
        ended = not typing
        while whole and not whole[0].strip():
            del whole[0]
        while ended and whole and not whole[-1].strip():
            del whole[-1]
        text = "\n".join(whole + [typing] if typing else whole)
        if not text.strip():
            return "", False, ""
        if cut:
            return text, False, "cut"
        first, _, rest = text.partition("\n")
        command = first.lstrip().startswith("/")
        if command and rest and not ended:
            # A line is being typed behind the command: all of it is shown, so that the typing
            # goes on where it was. Enter then runs the command alone (first_line).
            self.command_ahead = True
            return text, False, "command, more"
        if command and rest.strip():
            # A command takes one line: what was typed after it waits for the input line that follows.
            self.kept, self.why = rest + "\n", "rest"
            return first, False, "command, more"
        if why:
            return text, False, why
        if rest:
            return text, False, "lines"
        if taken.check:
            return text, False, "check"
        if not ended:
            return text, False, ""  # a line being typed: it goes on in the input line
        if command:
            return text, False, "command"
        if not may_send:
            return text, False, "not answered"
        return text, True, "sent"

    def first_line(self, entered: str) -> str:
        """What the input line returned. When it was shown with a command typed ahead
        and a line being typed behind it, the command alone, as it is now (the user
        may have corrected it there): what is behind it waits for the next input
        line, as what follows a command always does."""
        ahead, self.command_ahead = self.command_ahead, False
        # Blanks in front, a line of them too, are skipped as the caller skips them: the command
        # is the first line it would run.
        command, line_break, rest = entered.lstrip().partition("\n")
        if ahead and line_break and command.startswith("/"):
            if rest.strip():
                self.kept, self.why = rest.rstrip("\n") + "\n", "rest"
            return command
        return entered


typed_ahead = TypedAhead()

_WHY_IT_WAITS = {
    "question": "it was typed before or at a question",
    "rest": "it follows a command",
    "lines": "several lines make one message",
    "command": "a command is not run by itself",
    "check": "it was long or had keys that are not text, check it",
    "not answered": "the answer before it did not end normally",
    "cut": "it was very long and only its start was kept, check it",
}


def print_typed_ahead(why: str) -> None:
    """Said above the input line when it holds what was typed ahead."""
    if why == "sent":
        print_info("Typed ahead, sent now:")
    elif why == "command, more":
        print_info(
            "Typed ahead and not sent: a command is not run by itself. It is in the input line: "
            "Enter runs it, and what you typed after it comes next; Ctrl+C drops both."
        )
    elif why in _WHY_IT_WAITS:
        print_info(
            f"Typed ahead and not sent: {_WHY_IT_WAITS[why]}. "
            "It is in the input line: Enter uses it, Ctrl+C drops it."
        )


def before_question(answers: tuple[str, ...] = ()) -> None:
    """An answer has to come after its question. What was typed before is kept for
    the input line where the terminal can give it back. Where it cannot, a Windows
    console or a terminal that cannot be read, the terminal is emptied instead."""
    if not typed_ahead.keep(answers):
        discard_typed_ahead()


# On a line of their own: the terminal may have printed part of the paste, up to anywhere.
_NOT_AN_ANSWER = {
    "kept": (
        "\n[dim]That line came with more text right behind it, as in a paste: it is not an answer. "
        "The text is kept for the input line.[/dim]"
    ),
    "behind": (
        "\n[dim]That line came with more text right behind it, as in a paste: it is not an answer. "
        "What came behind it is kept for the input line.[/dim]"
    ),
    "keys": "\n[dim]That line came with other keys right behind it, as in a paste: it is not an answer.[/dim]",
    "discarded": (
        "\n[dim]That line came with more text right behind it, as in a paste: "
        "it is not an answer, and that text was discarded.[/dim]"
    ),
}
_ONLY_ITS_START = "\n[dim]Only its start is kept: it was very long.[/dim]"
_NOT_AN_ANSWER.update({verdict + ", cut": _NOT_AN_ANSWER[verdict] + _ONLY_ITS_START for verdict in ("kept", "behind")})


def _enter_alone(choices: list[str]) -> str:
    """Said when a line with nothing on it was read at a question: Enter pressed by itself.
    In the style rich gives its own line for a wrong key."""
    letters = ", ".join(choices[:-1]) + " or " + choices[-1]
    return f"[prompt.invalid.choice]Enter alone is not an answer: type {letters}.[/prompt.invalid.choice]"


class _NotAChoice(Exception):
    """The line read is none of the question's choices: a wrong key, a line of a
    paste, or nothing but Enter. It holds what rich says of such a line, and the line."""


class _Question(Prompt):
    """A question that is read once, and is asked without an answer by default: an
    empty line is none of its choices. When the line read is none of them, what that
    line was, a wrong key, a line of a paste or Enter alone, is for the caller to say."""

    def on_validate_error(self, value: str, error: InvalidResponse) -> None:
        raise _NotAChoice(error, value)


def ask_permission(req: ApprovalRequest) -> str:
    """Show what a tool wants to do and ask. Returns "yes", "no", "always" or
    "project". No approval question has an answer by default: Enter alone is
    not one, for any kind of request. What was typed before the question does
    not answer it. Where the terminal can be read without line mode, so not on
    Windows, neither does a line with anything right behind it, as in a paste:
    only a line typed by itself is an answer. An input that is not a terminal
    answers as it is written, and when it has ended the answer is no."""
    console.print()
    console.print(Panel(
        Syntax(req.preview or " ", req.lexer, theme="ansi_dark", word_wrap=True),
        title=f"[bold yellow]{escape(req.title)}[/bold yellow]",
        border_style="yellow",
    ))
    if req.reason:
        console.print(f"[dim]{escape(req.reason)}[/dim]")
    choices = ["y", "n"]
    label = "[bold yellow]Allow?[/bold yellow] y = yes, n = no"
    if req.always_key:
        choices += ["a", "p"]
        label += (
            f"\n  a = always allow {escape(req.always_label)} this session, "
            "p = always in this project (saved)"
        )
    try:
        while True:
            # The question is asked once the keyboard is quiet: what was typed before it, a paste
            # still arriving included, is taken, and kept for the input line where that line can
            # be given a text. What comes after that is read with the answer and judged with it:
            # nothing is thrown away unseen. Where nothing can be taken, as on Windows, the
            # terminal is emptied before each asking, which is all that is done there.
            before_question(tuple(choices))
            try:
                answer = _Question.ask(label, choices=choices, console=console)
            except _NotAChoice as wrong:
                # A line of a paste when anything is right behind it. Otherwise a wrong key, or
                # Enter alone, which answers nothing: the letter has to be typed.
                followed = typed_ahead.keep_behind(wrong.args[1])
                if followed:
                    console.print(_NOT_AN_ANSWER[followed])
                else:
                    console.print(wrong.args[0] if wrong.args[1].strip() else _enter_alone(choices))
                continue
            followed = typed_ahead.keep_behind()
            if not followed:
                break  # nothing right behind the answer: a person typed it
            console.print(_NOT_AN_ANSWER[followed])
    except EOFError:
        return "no"
    return {"y": "yes", "a": "always", "p": "project"}.get(answer, "no")


def print_todos(todos: list[dict]) -> None:
    marks = {"completed": "[green]☑[/green]", "in_progress": "[yellow]◐[/yellow]", "pending": "[dim]☐[/dim]"}
    for todo in todos:
        text = escape(todo["content"])
        if todo["status"] == "completed":
            text = f"[dim strike]{text}[/dim strike]"
        elif todo["status"] == "in_progress":
            text = f"[bold]{text}[/bold]"
        console.print(f"  {marks.get(todo['status'], '☐')} {text}")


def print_permission_rules(session_only: list[str], saved: list[str]) -> None:
    if not session_only and not saved:
        print_info("No \"always allow\" rule. They are created from the approval prompt (a or p).")
        return
    for rule in saved:
        console.print(f"  [green]saved for this project[/green]  {escape(describe_rule(rule))}")
    for rule in session_only:
        console.print(f"  [yellow]this session only[/yellow]      {escape(describe_rule(rule))}")
    console.print("[dim]/permissions clear removes them all.[/dim]")


def print_mcp_status(status: list[tuple[str, str, str, list[str]]]) -> None:
    if not status:
        print_info(
            "No MCP server running. Declare yours in ~/.terminallm/mcp.json, or a project's "
            "in .mcp.json at its root, then restart."
        )
        return
    for name, source, error, tools in status:
        if error:
            console.print(f"  [red]✗ {escape(name)}[/red] [dim]({source})[/dim]  {escape(error)}")
        else:
            console.print(f"  [green]✓ {escape(name)}[/green] [dim]({source}, {len(tools)} tools)[/dim]")
            if tools:
                console.print(f"    [dim]{escape(', '.join(tools))}[/dim]")


def print_mcp_login(name: str, address: str) -> None:
    """Called from the MCP thread while start-up waits: where to sign in."""
    console.print(f"[yellow]MCP server '{escape(name)}' needs you to sign in.[/yellow] Open this address:")
    # Printed bare and unwrapped so it can be copied whole.
    console.print(address, markup=False, highlight=False, soft_wrap=True)
    try:
        opened = webbrowser.open(address)
    except Exception:  # noqa: BLE001 - no browser is not a failure
        opened = False
    console.print(
        f"[dim]{'It was opened in your browser. ' if opened else ''}"
        "Waiting for you to finish there (Ctrl+C to skip this server)...[/dim]"
    )


def print_check(check) -> None:
    marks = {
        "ok": "[bold green]✓[/bold green]", "warn": "[bold yellow]![/bold yellow]",
        "fail": "[bold red]✗[/bold red]", "skip": "[dim]-[/dim]",
    }
    detail = f"  [dim]{escape(check.detail)}[/dim]" if check.detail else ""
    # emoji=False as in the four helpers above: a profile or a model named "a:key:b" is shown as it is.
    console.print(f"{marks.get(check.status, '?')} {escape(check.label)}{detail}", soft_wrap=True, emoji=False)
    for line in check.advice.splitlines():
        console.print(f"    {escape(line)}", soft_wrap=True, emoji=False)


def print_doctor_summary(checks: list) -> None:
    failed = sum(c.status == "fail" for c in checks)
    warned = sum(c.status == "warn" for c in checks)
    console.print()
    if failed:
        print_error(f"{failed} problem{'s' if failed > 1 else ''} to fix before TerminaLLM can work.")
    elif warned:
        print_warning(f"Ready to work, with {warned} point{'s' if warned > 1 else ''} to look at above.")
    else:
        print_success("Everything is ready.")


def print_update(report) -> None:
    """What `terminallm update` found: see update.Report."""
    if report.state == "same":
        print_success(f"TerminaLLM {report.current} is the latest version.")
        return
    if report.state == "ahead":
        print_success(f"TerminaLLM {report.current} is newer than the latest version on PyPI ({report.latest}).")
        return
    if report.state == "newer":
        print_warning(f"TerminaLLM {report.latest} is available; you have {report.current}.")
    else:  # one of the two is not a plain version number: both are shown, the user decides
        print_info(f"PyPI has TerminaLLM {report.latest}; you have {report.current}.")
    if report.installer == "source":
        hint = f"This copy comes from {report.origin}, not from PyPI: update it there."
    elif report.in_an_environment:
        hint = f"To update: {report.command}  (in the environment where it is installed)"
    else:
        hint = f"To update: {report.command}"
    # soft_wrap: a command or a path is left in one piece, for the terminal to wrap, so it can be copied.
    console.print(f"[bold cyan]·[/bold cyan] {escape(hint)}", soft_wrap=True)


def print_undo(outcomes: list[tuple[str, str]]) -> None:
    if not outcomes:
        print_info("Nothing to undo: no file change made by the model in this session is left to put back.")
        return
    styles = {"restored": "green", "removed": "green", "skipped": "yellow"}
    labels = {
        "restored": "restored",
        "removed": "removed (it was created in that turn)",
        "skipped": "left alone: it changed again since",
    }
    for name, outcome in outcomes:
        console.print(
            f"  [{styles.get(outcome, 'red')}]{escape(labels.get(outcome, outcome))}[/]  {escape(name)}"
        )
    console.print("[dim]Shell commands and MCP tools are not undone. /undo again goes one turn further back.[/dim]")


def print_hooks(hooks: list, path: str) -> None:
    if not hooks:
        print_info(f"No hook. Declare yours in {path}, then restart.")
        return
    labels = {"before_tool": "before", "after_tool": "after "}
    for hook in hooks:
        console.print(
            f"  [cyan]{labels.get(hook.event, hook.event)}[/cyan]  "
            f"{escape(', '.join(hook.tools))}  [dim]→[/dim]  {escape(hook.command)}"
        )
    console.print(f"[dim]From {escape(path)}, read at start-up.[/dim]")


def describe_rule(rule: str) -> str:
    if rule.startswith("mcpserver:"):
        return f"start the project's MCP server '{rule.split(':')[1]}'"
    kind, _, target = rule.partition(":")
    if kind == "write":
        return "create and change files"
    if kind == "shell":
        return f"shell commands starting with: {target}"
    if kind == "fetch":
        return f"fetch web pages from {target}"
    if kind == "mcp":
        return f"MCP tool {target}"
    return rule


class SubagentEvents(AgentEvents):
    """Shows a sub-agent's tool calls, indented; its text goes back to the main agent."""

    def on_compact(self, tokens_before: int, done: bool, reason: str = "") -> None:
        console.print(f"  [dim]│ {escape(compact_note(tokens_before, done, reason))}[/dim]")

    def on_tool_call(self, name: str, tool_input: dict) -> None:
        console.print(f"  [dim]│ {escape(name)} {escape(_tool_summary(tool_input))}[/dim]")

    def on_tool_result(self, name: str, result: str, is_error: bool) -> None:
        if is_error:
            first = (result.splitlines() or [""])[0][:120]
            console.print(f"  [red]│ ↳ {escape(first)}[/red]")


def _tool_summary(tool_input: dict) -> str:
    for key in ("path", "command", "pattern", "url", "name", "description", "task"):
        if tool_input.get(key):
            summary = str(tool_input[key]).replace("\n", " ")
            return summary[:100] + ("..." if len(summary) > 100 else "")
    return ""


# ── Input ────────────────────────────────────────────────────────────────────

BUILTIN_COMMANDS = {
    "/help": "Show help",
    "/exit": "Quit",
    "/quit": "Quit",
    "/clear": "Clear the screen and the conversation",
    "/compact": "Replace the conversation with a summary",
    "/export": "Write the conversation to a Markdown file",
    "/resume": "Continue another saved conversation of this folder",
    "/usage": "Token usage and context size",
    "/skill": "List, pin or unpin a skill",
    "/tools": "Enable or disable tools",
    "/system": "Set a session system prompt",
    "/file": "Send a file's content",
    "/paste": "Multi-line input",
    "/memory": "Show or clear project memory",
    "/history": "Recent sessions in this project",
    "/config": "Show the configuration",
    "/setup": "Set AWS profile, region and model",
    "/model": "Change the model",
    "/models": "List available models",
    "/tokens": "Change max output tokens",
    "/plan": "Plan mode: look and plan, change nothing",
    "/todos": "Show the task list",
    "/undo": "Put back the files changed in the last turn",
    "/permissions": "Show or clear \"always allow\" rules",
    "/mcp": "Show MCP servers and their tools",
    "/hooks": "Show your hooks",
    "/doctor": "Check AWS access, the model and your settings",
}


class InputCompleter(Completer):
    """Completes slash commands, skill names after /skill, and @file mentions."""

    def __init__(
        self,
        commands: Callable[[], dict[str, str]],
        skills: Callable[[], list[str]],
        files: Callable[[], list[str]],
    ):
        self.commands, self.skills, self.files = commands, skills, files

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if text.startswith("/") and " " not in text:
            for name, meta in sorted(self.commands().items()):
                if name.startswith(text.lower()):
                    yield Completion(name, start_position=-len(text), display_meta=meta)
            return
        if text.lower().startswith("/skill ") and text.count(" ") == 1:
            fragment = text[7:].lower()
            for name in [*self.skills(), "off", "custom"]:
                if name.startswith(fragment):
                    yield Completion(name, start_position=-len(fragment))
            return
        mention = re.search(r"(?:^|\s)@([^\s@]*)$", text)
        if mention:
            fragment = mention.group(1).lower()
            paths = self.files()
            ranked = [p for p in paths if p.lower().startswith(fragment)]
            ranked += [p for p in paths if fragment in p.lower() and not p.lower().startswith(fragment)]
            for path in ranked[:30]:
                yield Completion(path, start_position=-len(fragment))


def _owner_only(path: str, create: bool = True) -> None:
    """Take away what the group and the others may do with this file. Whether
    its owner may read and write it stays as it is: a file made read-only stays
    read-only. A file that is missing is made, for its owner only, unless told
    not to.
    On macOS and Linux. On Windows a mode only says whether a file is read-only,
    and nothing changes: the file relies on the protection of the user's folder,
    like the others kept there.
    Nothing is raised: what cannot be made or changed is left as it is."""
    try:
        if os.path.isfile(path):
            modes = os.stat(path).st_mode & 0o7777
            if modes & ~0o600 and not ON_WINDOWS:  # only where there is something to take away
                os.chmod(path, modes & 0o600)
        elif create:
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600))
    except OSError:
        pass


class _PrivateHistory(FileHistory):
    """What was typed at the prompt, for the up-arrow key and the suggestions, in
    a file that only its owner can read. The file is looked at before each line
    is added, which makes it when it is missing, and once more after: the line
    is written by prompt_toolkit, which opens the file by its name, and the file
    may have been removed and made anew in between."""

    def store_string(self, string: str) -> None:
        _owner_only(str(self.filename))
        super().store_string(string)
        _owner_only(str(self.filename), create=False)


def get_prompt_session(completer: Optional[Completer] = None, remember: bool = True) -> PromptSession:
    """The input line. `remember`: what is typed there is added to
    `input_history` in the settings folder, and what that file holds is offered
    by the up-arrow key and the suggestions. Without it (memory is disabled) the
    file is neither read nor written: the up-arrow only knows the lines of the
    session, and no folder is made for it. A file that is there already, left
    by an older version, is made its owner's only in both cases."""
    kept = str(config_dir() / "input_history")
    if remember:
        ensure_dirs()
    _owner_only(kept, create=False)
    bindings = KeyBindings()

    @bindings.add("escape", "enter")
    def _(event) -> None:  # Esc then Enter (Alt+Enter): new line instead of sending
        event.current_buffer.insert_text("\n")

    return PromptSession(
        history=_PrivateHistory(kept) if remember else InMemoryHistory(),
        auto_suggest=AutoSuggestFromHistory(),
        completer=completer,
        complete_while_typing=True,
        key_bindings=bindings,
        style=PT_STYLE,
        mouse_support=False,
    )


def get_prompt_text(skill_name: Optional[str] = None, plan_mode: bool = False) -> HTML:
    tags = ""
    if plan_mode:
        tags += " <ansiyellow>[plan]</ansiyellow>"
    if skill_name:
        tags += f" [{skill_name}]"
    return HTML(f"<prompt>terminallm</prompt>{tags} <ansiyellow>›</ansiyellow> ")


def status_bar_text(
    model: str,
    context_tokens: int,
    compact_threshold: int = 0,
    cost: Optional[float] = None,
    plan_mode: bool = False,
    tools_enabled: bool = True,
    messages: int = 0,
) -> str:
    """The line under the prompt: where you are, at a glance. `messages` is how
    many a conversation that was just continued holds: its size is not known
    before the next answer. Zero for any other conversation."""
    parts = [model]
    if context_tokens and compact_threshold:
        share = min(999, round(100 * context_tokens / compact_threshold))
        parts.append(f"context {context_tokens:,} tokens ({share}% of auto-compact)")
    elif context_tokens:
        parts.append(f"context {context_tokens:,} tokens")
    elif messages:
        parts.append(f"conversation continued ({count_messages(messages)})")
    else:
        parts.append("new conversation")
    if cost is not None:
        parts.append(f"about {format_cost(cost)}")
    if plan_mode:
        parts.append("plan mode")
    if not tools_enabled:
        parts.append("tools off")
    return " " + " · ".join(parts)


def read_multiline_input(session: PromptSession) -> str:
    print_info("Multi-line mode. Finish with @@ on its own line (Ctrl+C cancels).")
    lines = []
    while True:
        try:
            line = session.prompt("  ... ")
        except (KeyboardInterrupt, EOFError):
            print_warning("Multi-line input cancelled.")
            return ""
        if line.strip() == "@@":
            break
        lines.append(line)
    return "\n".join(lines)


def load_file_content(path_str: str) -> Optional[tuple[str, str, str]]:
    """Read a file for /file. Returns (content, extension, resolved path)."""
    path = Path(path_str.strip()).expanduser().resolve()
    if not path.exists():
        print_error(f"File not found: {path}")
        return None
    if not path.is_file():
        print_error(f"Not a file: {path}")
        return None
    if path.stat().st_size > 500_000:
        print_error("File too large (max 500 KB).")
        return None
    try:
        return path.read_text(encoding="utf-8"), path.suffix.lstrip(".") or "text", str(path)
    except (OSError, UnicodeDecodeError) as e:
        print_error(f"Cannot read file: {e}")
        return None


def format_file_message(path_str: str, content: str, ext: str) -> str:
    return (
        f"Here is the content of the file `{path_str}`:\n\n"
        f"<file name=\"{path_str}\">\n```{ext}\n{content}\n```\n</file>"
    )
