"""ErgoTerminal command line: arguments, REPL and slash commands."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from botocore.exceptions import BotoCoreError, ClientError
from rich.console import Console
from rich.prompt import Prompt

from . import __version__, memory, ui
from .agent import Agent, AgentEvents, TurnResult
from .bedrock import BedrockClient, describe_error
from .config import DEFAULT_CONFIG, load_config, save_config
from .skills import (
    Skill, build_system_prompt, get_skill, get_skill_names, list_skills, make_custom_skill,
)
from .tools import TOOL_SPECS, Permissions, ToolBox


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="ergo",
        description="Agent CLI for Amazon Bedrock. Run it from the folder you want to work in.",
    )
    p.add_argument("-p", "--print", dest="prompt", metavar="PROMPT",
                   help="run one prompt non-interactively, print the answer and exit")
    p.add_argument("--yes", action="store_true",
                   help="with --print: allow file changes and shell commands without asking")
    p.add_argument("--model", help="Bedrock model or inference profile ID (this run only)")
    p.add_argument("--profile", help="AWS profile name (this run only)")
    p.add_argument("--region", help="AWS region (this run only)")
    p.add_argument("--no-tools", action="store_true", help="disable file and shell tools")
    p.add_argument("--version", action="version", version=f"ergoterminal {__version__}")
    return p.parse_args(argv)


# ── Session state ────────────────────────────────────────────────────────────

class AppState:
    def __init__(self, saved_cfg: dict, overrides: dict, workdir: Path, permissions: Permissions):
        self.saved_cfg = saved_cfg            # what is persisted
        self.cfg = {**saved_cfg, **overrides}  # what is in effect for this run
        self.workdir = workdir.resolve()
        self.tools_enabled: bool = bool(self.cfg.get("tools_enabled", True))
        self.current_skill: Optional[Skill] = None
        self.custom_system = ""
        self.toolbox = ToolBox(self.workdir, permissions, int(self.cfg.get("shell_timeout") or 120))
        self.client = BedrockClient(self.cfg)
        self.agent = Agent(
            self.client, TOOL_SPECS, self.toolbox.dispatch,
            max_turns=int(self.cfg.get("max_turns") or 50),
            streaming=bool(self.cfg.get("streaming", True)),
        )
        self.session = memory.new_session(str(self.workdir))
        self.memory_context = ""
        if self.cfg.get("memory_enabled", True):
            self.memory_context = memory.build_memory_context(str(self.workdir))

    def set_option(self, key: str, value) -> None:
        """Change a setting for this run and persist it."""
        self.cfg[key] = value
        self.saved_cfg[key] = value
        save_config(self.saved_cfg)

    def rebuild_client(self) -> None:
        self.client = BedrockClient(self.cfg)
        self.agent.client = self.client

    def set_skill(self, skill: Optional[Skill], persist: bool = True) -> None:
        self.current_skill = skill
        self.session["skill"] = skill.name if skill else None
        if persist and (skill is None or skill.name != "custom"):
            self.set_option("current_skill", skill.name if skill else None)

    @property
    def skill_name(self) -> Optional[str]:
        return self.current_skill.name if self.current_skill else None

    def build_system(self) -> str:
        return build_system_prompt(
            self.current_skill, self.memory_context, self.custom_system,
            workdir=self.workdir, tools_enabled=self.tools_enabled,
        )

    def save_session(self, summarize: bool) -> Optional[str]:
        """Persist the session. Returns a warning message if the summary failed."""
        if not self.agent.messages:
            return None
        summary, warning = None, None
        if summarize and self.cfg.get("memory_enabled", True):
            try:
                summary = self.client.complete_text(memory.build_summary_prompt(self.agent.messages))
            except KeyboardInterrupt:
                warning = "Summary skipped."
            except Exception as e:  # noqa: BLE001 - saving must not fail because of the summary
                warning = f"Session saved without a summary: {describe_error(e, self.client.model_id)}"
        if summary:
            memory.add_long_term_entry(summary, str(self.workdir), self.skill_name)
        memory.close_session(self.session, self.agent.messages, summary or None)
        return warning


# ── Sending a message ────────────────────────────────────────────────────────

def send(text: str, state: AppState, events: AgentEvents) -> Optional[TurnResult]:
    """Run one user message through the agent. Returns None on failure."""
    try:
        result = state.agent.send(
            text, system=state.build_system(), events=events, use_tools=state.tools_enabled
        )
    except KeyboardInterrupt:
        ui.print_warning("Interrupted.")
        return None
    except (ClientError, BotoCoreError) as e:
        ui.print_error(describe_error(e, state.client.model_id, str(state.cfg.get("region"))))
        return None

    if not result.text.strip():
        ui.print_warning("The model returned no text.")
    if result.stop_reason == "max_tokens":
        ui.print_warning("Response cut off at the output limit. Raise it with /tokens <n>.")
    if result.hit_turn_limit:
        ui.print_warning(
            f"Stopped after {state.agent.max_turns} model calls (max_turns). "
            "Send another message to let it continue."
        )
    return result


# ── Slash commands ───────────────────────────────────────────────────────────

def handle_command(cmd: str, state: AppState, events: AgentEvents) -> bool:
    """Run a slash command. Returns False when the user asked to quit."""
    parts = cmd.strip().split(maxsplit=2)
    verb = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""
    rest = cmd.strip()[len(parts[0]):].strip()

    if verb in ("/exit", "/quit"):
        return False

    elif verb == "/help":
        ui.print_help()

    elif verb == "/clear":
        ui.console.clear()
        state.agent.clear()
        ui.print_info("Conversation cleared.")

    elif verb == "/usage":
        ui.print_usage(state.agent.total_usage, prefix="Session: ")

    elif verb == "/skill":
        if not arg:
            ui.print_skills_table(list_skills(), state.skill_name)
        elif arg.lower() == "off":
            state.set_skill(None)
            ui.print_info("Skill deactivated.")
        elif arg.lower() == "custom":
            if len(parts) < 3:
                ui.print_error("Usage: /skill custom <system prompt>")
            else:
                state.set_skill(make_custom_skill(parts[2]))
                ui.print_success("Custom skill active for this session.")
        else:
            skill = get_skill(arg.lower())
            if skill:
                state.set_skill(skill)
                ui.print_success(f"Skill active: {skill.icon} {skill.name}")
            else:
                ui.print_error(f"Unknown skill. Available: {', '.join(get_skill_names())}")

    elif verb == "/system":
        if not rest:
            if state.custom_system:
                ui.print_panel(state.custom_system, "System prompt")
            else:
                ui.print_info("No custom system prompt.")
        elif rest.lower() == "off":
            state.custom_system = ""
            ui.print_info("System prompt removed.")
        else:
            state.custom_system = rest
            ui.print_success("System prompt set for this session.")

    elif verb == "/tools":
        if arg.lower() in ("on", "off"):
            state.tools_enabled = arg.lower() == "on"
        status = "on" if state.tools_enabled else "off"
        ui.print_info(f"Tools: {status} · working directory: {state.workdir}")

    elif verb == "/memory":
        if arg.lower() == "clear":
            everything = len(parts) > 2 and parts[2].lower() == "all"
            n = memory.clear_long_term(None if everything else str(state.workdir))
            state.memory_context = ""
            scope = "all projects" if everything else "this project"
            ui.print_success(f"Long-term memory cleared ({n} entries, {scope}).")
        elif state.memory_context:
            ui.print_panel(state.memory_context, "Memory for this project")
        else:
            ui.print_info("No memory for this project yet.")

    elif verb == "/history":
        ui.print_history_table(memory.format_history_display(str(state.workdir)))

    elif verb == "/file":
        if not rest:
            ui.print_error("Usage: /file <path>")
        else:
            loaded = ui.load_file_content(rest)
            if loaded:
                content, ext, resolved = loaded
                ui.print_info(f"Sending {resolved} ({len(content):,} characters)")
                run_turn(ui.format_file_message(resolved, content, ext), state, events)

    elif verb == "/setup":
        run_setup(state)

    elif verb == "/config":
        ui.print_config_table(state.cfg)

    elif verb == "/model":
        if not arg:
            ui.print_info(f"Model: {state.cfg['model_id']}")
        else:
            state.set_option("model_id", arg)
            state.rebuild_client()
            ui.print_success(f"Model: {arg}")

    elif verb == "/tokens":
        if not arg:
            ui.print_info(f"Max output tokens: {state.cfg['max_tokens']}")
        else:
            try:
                n = int(arg)
                if n < 1:
                    raise ValueError
            except ValueError:
                ui.print_error("A positive number is required.")
            else:
                state.set_option("max_tokens", n)
                state.rebuild_client()
                ui.print_success(f"Max output tokens: {n}")

    else:
        ui.print_error(f"Unknown command: {verb}. Type /help for the list.")

    return True


def run_setup(state: AppState) -> None:
    """Pick AWS profile, region and model. Credentials themselves stay with AWS tooling."""
    ui.print_info(
        "ErgoTerminal never stores credentials. It uses the AWS credential chain "
        "(SSO, profiles, environment variables, roles)."
    )
    current = state.cfg
    profile = Prompt.ask(
        "AWS profile (empty = default credential chain)",
        default=current.get("profile") or "", console=ui.console,
    ).strip()
    region = Prompt.ask(
        "AWS region", default=current.get("region") or DEFAULT_CONFIG["region"], console=ui.console,
    ).strip()
    model = Prompt.ask(
        "Bedrock model or inference profile ID",
        default=current.get("model_id") or DEFAULT_CONFIG["model_id"], console=ui.console,
    ).strip()
    state.set_option("profile", profile or None)
    state.set_option("region", region or DEFAULT_CONFIG["region"])
    state.set_option("model_id", model or DEFAULT_CONFIG["model_id"])
    state.rebuild_client()
    report_credentials(state)


def report_credentials(state: AppState) -> bool:
    ok, msg = state.client.check_credentials()
    if ok:
        ui.print_success(f"AWS credentials: {msg} · model: {state.cfg['model_id']}")
    else:
        ui.print_warning(msg)
    return ok


# ── Interactive mode ─────────────────────────────────────────────────────────

def run_turn(text: str, state: AppState, events: AgentEvents) -> None:
    ui.console.print()
    ui.console.print(f"[bold cyan]● {state.cfg['model_id']}[/bold cyan]")
    result = send(text, state, events)
    if result is not None:
        ui.print_usage(result.usage)
    ui.console.print()


def run_interactive(saved_cfg: dict, overrides: dict) -> int:
    state = AppState(saved_cfg, overrides, Path.cwd(), Permissions(prompt=ui.ask_permission))
    events = ui.TerminalEvents()

    ui.print_banner()
    ui.print_info(f"Working directory: {state.workdir}")
    if state.cfg.get("current_skill"):
        skill = get_skill(state.cfg["current_skill"])
        if skill:
            state.set_skill(skill, persist=False)
            ui.print_info(f"Skill: {skill.icon} {skill.name}")
    report_credentials(state)
    ui.print_info("Type /help for commands, or start writing.")
    ui.print_rule()

    prompt_session = ui.get_prompt_session()
    try:
        while True:
            try:
                user_input = prompt_session.prompt(ui.get_prompt_text(state.skill_name))
            except KeyboardInterrupt:
                ui.print_warning("Ctrl+C: type /exit (or Ctrl+D) to quit.")
                continue
            except EOFError:
                break

            user_input = user_input.strip()
            if not user_input:
                continue
            if user_input == "/paste":
                pasted = ui.read_multiline_input(prompt_session)
                if pasted.strip():
                    run_turn(pasted, state, events)
            elif user_input.startswith("/"):
                if not handle_command(user_input, state, events):
                    break
            else:
                run_turn(user_input, state, events)
    finally:
        if state.agent.messages:
            ui.print_rule()
            ui.print_info("Saving session...")
            try:
                warning = state.save_session(summarize=True)
            except KeyboardInterrupt:
                warning = state.save_session(summarize=False) or "Summary skipped."
            if warning:
                ui.print_warning(warning)
            ui.print_success("Session saved.")
    return 0


# ── Non-interactive mode ─────────────────────────────────────────────────────

class PrintEvents(AgentEvents):
    """Answer text on stdout, tool activity on stderr."""

    def __init__(self) -> None:
        self._text = ""

    def on_stream_start(self) -> None:
        self._text = ""

    def on_text(self, chunk: str) -> None:
        self._text += chunk

    def on_stream_end(self) -> None:
        if self._text.strip():
            print(self._text.strip(), flush=True)
        self._text = ""

    def on_tool_call(self, name: str, tool_input: dict) -> None:
        summary = tool_input.get("path") or tool_input.get("command") or tool_input.get("pattern") or ""
        print(f"[tool] {name} {summary}".rstrip(), file=sys.stderr, flush=True)

    def on_tool_result(self, name: str, result: str, is_error: bool) -> None:
        if is_error:
            print(f"[tool] {result.splitlines()[0] if result else 'error'}", file=sys.stderr, flush=True)


def run_print(prompt: str, saved_cfg: dict, overrides: dict, auto_approve: bool) -> int:
    ui.set_console(Console(stderr=True))
    if not prompt.strip():
        ui.print_error("Empty prompt.")
        return 2
    state = AppState(saved_cfg, overrides, Path.cwd(), Permissions(mode="auto" if auto_approve else "deny"))
    if state.cfg.get("current_skill"):
        skill = get_skill(state.cfg["current_skill"])
        if skill:
            state.set_skill(skill, persist=False)
    result = send(prompt, state, PrintEvents())
    return 0 if result is not None and not result.hit_turn_limit else 1


# ── Entry point ──────────────────────────────────────────────────────────────

def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    saved_cfg = load_config()
    overrides: dict = {}
    if args.model:
        overrides["model_id"] = args.model
    if args.profile:
        overrides["profile"] = args.profile
    if args.region:
        overrides["region"] = args.region
    if args.no_tools:
        overrides["tools_enabled"] = False

    if args.prompt is not None:
        return run_print(args.prompt, saved_cfg, overrides, args.yes)
    return run_interactive(saved_cfg, overrides)


if __name__ == "__main__":
    sys.exit(main())
