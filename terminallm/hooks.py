"""Hooks: the user's own commands, run before and after tool calls.

Declared in ~/.terminallm/hooks.json, never in a project:

    {
      "before_tool": [{"tools": ["run_shell"], "command": "python3 ~/bin/guard.py"}],
      "after_tool":  [{"tools": ["edit_file", "write_file"], "command": "ruff check ."}]
    }

Each command runs through the shell in the working directory and receives a
JSON description of the call on standard input. A `before_tool` hook that
does not exit with 0 (or times out, or cannot start) blocks the call. An
`after_tool` hook cannot undo anything; when it does not exit with 0, its
output is added to what the model reads.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Optional

from .config import config_dir

EVENTS = ("before_tool", "after_tool")
DEFAULT_TIMEOUT = 30
MAX_TIMEOUT = 600
MAX_OUTPUT_CHARS = 4_000


class HookConfigError(Exception):
    """hooks.json exists but cannot be used. Never ignored: a guard the user
    wrote must not vanish silently."""


@dataclass(frozen=True)
class Hook:
    event: str
    command: str
    tools: tuple[str, ...] = ("*",)
    timeout: int = DEFAULT_TIMEOUT

    def matches(self, tool: str) -> bool:
        return any(fnmatchcase(tool, pattern) for pattern in self.tools)


def hooks_file() -> Path:
    return config_dir() / "hooks.json"


def load_hooks() -> list[Hook]:
    """Hooks from the user's settings folder. Raises HookConfigError when the
    file is there but wrong."""
    path = hooks_file()
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except (OSError, UnicodeDecodeError) as e:
        raise HookConfigError(f"{path} cannot be read: {e}") from None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise HookConfigError(f"{path} is not valid JSON: {e}") from None
    if not isinstance(data, dict):
        raise HookConfigError(f"{path} must hold an object with {' and/or '.join(EVENTS)}.")
    unknown = sorted(set(data) - set(EVENTS))
    if unknown:
        raise HookConfigError(
            f"{path}: unknown key {', '.join(repr(k) for k in unknown)}. Use {' or '.join(EVENTS)}."
        )
    hooks: list[Hook] = []
    for event in EVENTS:
        entries = data.get(event, [])
        if not isinstance(entries, list):
            raise HookConfigError(f"{path}: {event} must be a list.")
        for i, entry in enumerate(entries, start=1):
            try:
                hooks.append(_parse(event, entry))
            except ValueError as e:
                raise HookConfigError(f"{path}: {event} entry {i}: {e}") from None
    return hooks


def _parse(event: str, entry) -> Hook:
    if not isinstance(entry, dict):
        raise ValueError("must be an object.")
    unknown = sorted(set(entry) - {"command", "tools", "timeout"})
    if unknown:
        raise ValueError(f"unknown key {', '.join(repr(k) for k in unknown)}.")
    command = entry.get("command")
    if not isinstance(command, str) or not command.strip():
        raise ValueError("'command' must be a non-empty string.")
    tools = entry.get("tools", ["*"])
    if isinstance(tools, str):
        tools = [tools]
    if not isinstance(tools, list) or not tools or not all(isinstance(t, str) and t for t in tools):
        raise ValueError("'tools' must be a tool name or a list of tool names (* is allowed).")
    timeout = entry.get("timeout", DEFAULT_TIMEOUT)
    if isinstance(timeout, bool) or not isinstance(timeout, int) or not 1 <= timeout <= MAX_TIMEOUT:
        raise ValueError(f"'timeout' must be a number of seconds from 1 to {MAX_TIMEOUT}.")
    return Hook(event=event, command=command, tools=tuple(tools), timeout=timeout)


class HookRunner:
    def __init__(self, hooks: list[Hook], workdir: Path):
        self.hooks = list(hooks)
        self.workdir = Path(workdir)

    def before(self, tool: str, tool_input: dict) -> Optional[str]:
        """None to let the call go on, or the reason it is blocked."""
        payload = {"event": "before_tool", "tool": tool, "input": tool_input, "workdir": str(self.workdir)}
        for hook in self._matching("before_tool", tool):
            ok, output = self._run(hook, payload)
            if not ok:
                return output or "(the hook gave no reason)"
        return None

    def after(self, tool: str, tool_input: dict, result: str, is_error: bool) -> str:
        """Text to add to the tool result; empty when every hook exited with 0."""
        payload = {
            "event": "after_tool", "tool": tool, "input": tool_input, "workdir": str(self.workdir),
            "result": result, "is_error": is_error,
        }
        notes = []
        for hook in self._matching("after_tool", tool):
            ok, output = self._run(hook, payload)
            if not ok:
                notes.append(output or "(the hook failed without output)")
        return "\n".join(notes)

    def _matching(self, event: str, tool: str) -> list[Hook]:
        return [h for h in self.hooks if h.event == event and h.matches(tool)]

    def _run(self, hook: Hook, payload: dict) -> tuple[bool, str]:
        env = {**os.environ, "TERMINALLM_HOOK_EVENT": hook.event, "TERMINALLM_TOOL": payload["tool"]}
        try:
            r = subprocess.run(
                hook.command, shell=True, cwd=str(self.workdir), env=env,
                # Plain ASCII JSON: the hook reads it right whatever its platform's encoding.
                input=json.dumps(payload), capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=hook.timeout,
            )
        except subprocess.TimeoutExpired:
            return False, f"the hook timed out after {hook.timeout}s."
        except OSError as e:
            return False, f"the hook could not start: {e}"
        output = "\n".join(part.strip() for part in (r.stdout, r.stderr) if part and part.strip())
        if len(output) > MAX_OUTPUT_CHARS:
            output = output[:MAX_OUTPUT_CHARS] + "\n[hook output truncated]"
        return r.returncode == 0, output
