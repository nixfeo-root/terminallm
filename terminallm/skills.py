"""Skills: instructions kept in SKILL.md files and loaded when needed.

A skill is a folder containing a SKILL.md file:

    ---
    name: release-notes
    description: Write release notes from the git history
    ---
    Instructions for the model...

Skills are looked up in three places; a later one overrides an earlier one
with the same name:

    1. built-in     terminallm/builtin_skills/<name>/SKILL.md
    2. user         ~/.terminallm/skills/<name>/SKILL.md
    3. project      <working directory>/.terminallm/skills/<name>/SKILL.md

Only names and descriptions go into the system prompt. The model reads a
skill's full text with the load_skill tool when a task calls for it; the user
can also pin one with /skill <name>.
"""

from __future__ import annotations

import os
import platform
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional

from .config import config_dir

BUILTIN_DIR = Path(__file__).parent / "builtin_skills"
MAX_SKILL_CHARS = 30_000
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


@dataclass
class Skill:
    name: str
    description: str
    system_prompt: str
    icon: str = "🔧"
    source: str = "builtin"      # builtin | user | project | custom
    path: Optional[Path] = None


def parse_skill_text(text: str, default_name: str) -> Optional[Skill]:
    """Parse SKILL.md content. Returns None if it is not a usable skill."""
    meta: dict[str, str] = {}
    body = text
    if text.startswith("---"):
        head, sep, rest = text[3:].partition("\n---")
        if sep:
            body = rest.split("\n", 1)[1] if "\n" in rest else ""
            for line in head.splitlines():
                key, colon, value = line.partition(":")
                if colon and key.strip() and not key.startswith((" ", "\t", "#")):
                    meta[key.strip().lower()] = value.strip().strip("\"'")
    name = (meta.get("name") or default_name).strip().lower()
    body = body.strip()
    if not _NAME_RE.match(name) or not body:
        return None
    description = meta.get("description") or body.splitlines()[0].lstrip("# ").strip()
    return Skill(
        name=name,
        description=description[:300],
        system_prompt=body[:MAX_SKILL_CHARS],
        icon=meta.get("icon") or "🔧",
    )


def load_skills_from(directory: Path, source: str) -> dict[str, Skill]:
    found: dict[str, Skill] = {}
    if not directory.is_dir():
        return found
    for skill_file in sorted(directory.glob("*/SKILL.md")):
        try:
            text = skill_file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        skill = parse_skill_text(text, skill_file.parent.name)
        if skill:
            skill.source, skill.path = source, skill_file
            found[skill.name] = skill
    return found


class SkillRegistry:
    def __init__(self, workdir: Optional[Path] = None):
        self.workdir = Path(workdir) if workdir else None
        self._skills: dict[str, Skill] = {}
        self.reload()

    def reload(self) -> None:
        skills = load_skills_from(BUILTIN_DIR, "builtin")
        skills.update(load_skills_from(config_dir() / "skills", "user"))
        if self.workdir:
            skills.update(load_skills_from(self.workdir / ".terminallm" / "skills", "project"))
        self._skills = skills

    def get(self, name: str) -> Optional[Skill]:
        return self._skills.get(name.strip().lower())

    def all(self) -> list[Skill]:
        return list(self._skills.values())

    def names(self) -> list[str]:
        return list(self._skills)

    def index(self) -> str:
        """Names and descriptions, for the system prompt."""
        return "\n".join(f"- {s.name}: {s.description}" for s in self._skills.values())


def make_custom_skill(prompt: str) -> Skill:
    return Skill(name="custom", icon="⚡", description="Custom skill", system_prompt=prompt, source="custom")


# ── Custom slash commands ────────────────────────────────────────────────────
#
# A command is a prompt kept in a file and run by typing /<name> [arguments]:
#
#     ~/.terminallm/commands/<name>.md          (all projects)
#     <working directory>/.terminallm/commands/<name>.md   (overrides the above)
#
# The file may start with the same front matter as a skill (description).
# "$ARGUMENTS" in the body is replaced by what follows the command; without
# that placeholder, the arguments are appended.

def load_commands(workdir: Optional[Path]) -> dict[str, Skill]:
    commands: dict[str, Skill] = {}
    sources = [(config_dir() / "commands", "user")]
    if workdir:
        sources.append((Path(workdir) / ".terminallm" / "commands", "project"))
    for directory, source in sources:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.md")):
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            command = parse_skill_text(text, path.stem.lower())
            if command:
                command.name = path.stem.lower()  # the file name is what the user types
                if _NAME_RE.match(command.name):
                    command.source, command.path = source, path
                    commands[command.name] = command
    return commands


def render_command(command: Skill, arguments: str) -> str:
    body = command.system_prompt
    if "$ARGUMENTS" in body:
        return body.replace("$ARGUMENTS", arguments)
    return f"{body}\n\n{arguments}" if arguments else body


# ── Project instructions ─────────────────────────────────────────────────────

INSTRUCTION_FILES = ("TERMINALLM.md", "AGENTS.md")
MAX_INSTRUCTION_CHARS = 20_000


def load_instructions(workdir: Optional[Path]) -> list[tuple[str, str]]:
    """Standing instructions as (label, text): the user's own file first
    (~/.terminallm/TERMINALLM.md), then the project's (TERMINALLM.md, else AGENTS.md)."""
    found: list[tuple[str, str]] = []
    candidates = [("your instructions", [config_dir() / "TERMINALLM.md"])]
    if workdir:
        candidates.append(("project instructions", [Path(workdir) / n for n in INSTRUCTION_FILES]))
    for label, paths in candidates:
        for path in paths:
            try:
                text = path.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeDecodeError):
                continue
            if text:
                if len(text) > MAX_INSTRUCTION_CHARS:
                    text = text[:MAX_INSTRUCTION_CHARS] + "\n... (truncated)"
                found.append((f"{label} ({path.name})", text))
                break
    return found


# ── System prompt ────────────────────────────────────────────────────────────

BASE_PROMPT = (
    "You are an AI assistant running inside TerminaLLM, a terminal agent for "
    "Amazon Bedrock. You help with software and technical work in the user's project. "
    "Be direct and precise, and prefer concrete answers."
)

TOOLS_PROMPT = (
    "You have tools to explore and change files under the working directory and to run "
    "shell commands. Use them proactively instead of asking the user to paste files. "
    "Read a file before changing it, and prefer edit_file to write_file for existing files. "
    "Paths are relative to the working directory. Changes and commands need the user's "
    "approval: if one is denied, do not retry it; adapt or ask. For work with several "
    "steps, keep a task list with update_todos so the user can follow progress."
)

PLAN_PROMPT = (
    "Plan mode is ON. Explore with the read-only tools as much as you need, then present a "
    "concrete plan: what you will change, in which files, in what order, and how you will "
    "check it. Do not create or change files in this mode. Stop after the plan and wait: the "
    "user turns plan mode off when they want you to carry it out."
)

SUBAGENT_PROMPT = (
    "You are a sub-agent working for another AI assistant inside TerminaLLM. You received one "
    "task and nothing else of the conversation. Work autonomously with your tools; you cannot "
    "ask questions. Finish with a single complete report: what you found, with file paths and "
    "exact values, what you verified, and what you could not determine."
)

SKILLS_PROMPT = (
    "Skills are sets of instructions for particular kinds of task. When a task matches "
    "one, call load_skill with its name first and follow what it says.\nAvailable skills:\n"
)

GLOBAL_PROMPT = (
    "General rules:\n"
    "- Reply in the language the user writes in\n"
    "- Be concise but complete; use Markdown when it helps\n"
    "- If you are not sure, say so; do not invent file contents or command output"
)


def shell_name() -> str:
    """The shell that run_shell commands go through (what subprocess uses with shell=True)."""
    if os.name == "nt":
        return "cmd.exe (Windows syntax: dir, type, && to chain; no POSIX utilities)"
    return "/bin/sh"


def build_system_prompt(
    skill: Optional[Skill] = None,
    memory_context: str = "",
    custom_system: str = "",
    workdir: Optional[Path] = None,
    tools_enabled: bool = False,
    skills_index: str = "",
    instructions: Optional[list[tuple[str, str]]] = None,
    plan_mode: bool = False,
    subagent: bool = False,
) -> str:
    parts = [SUBAGENT_PROMPT if subagent else BASE_PROMPT]

    env = [
        f"- Date: {date.today().isoformat()}",
        f"- OS: {platform.system()} {platform.release()}",
        f"- Shell commands run through: {shell_name()}",
    ]
    if workdir is not None:
        env.insert(0, f"- Working directory: {workdir}")
        if (Path(workdir) / ".git").exists():
            env.append("- The working directory is a git repository")
    parts.append("Environment:\n" + "\n".join(env))

    if tools_enabled:
        parts.append(TOOLS_PROMPT)
        if skills_index:
            parts.append(SKILLS_PROMPT + skills_index)
    for label, text in instructions or []:
        parts.append(f"<instructions source=\"{label}\">\n{text}\n</instructions>")
    if custom_system:
        parts.append(custom_system)
    elif skill:
        parts.append(f"Active skill: {skill.name}\n\n{skill.system_prompt}")
    if memory_context:
        parts.append(memory_context)
    if plan_mode:
        parts.append(PLAN_PROMPT)
    parts.append(GLOBAL_PROMPT)
    return "\n\n".join(parts)
