"""@file mentions, custom slash commands and input completion."""

from prompt_toolkit.document import Document

from terminallm import cli, ui
from terminallm.cli import AppState
from terminallm.config import DEFAULT_CONFIG, config_dir
from terminallm.skills import load_commands, render_command
from terminallm.tools import Permissions, ToolBox


def complete(completer, text):
    return [c.text for c in completer.get_completions(Document(text, len(text)), None)]


# ── @mentions ────────────────────────────────────────────────────────────────

def test_mentions_attach_existing_files_only(tmp_path, tmp_path_factory):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('hi')\n")
    (tmp_path / "notes.txt").write_text("note\n")
    outside = tmp_path_factory.mktemp("out") / "secret.txt"
    outside.write_text("top secret")
    box = ToolBox(tmp_path, Permissions(mode="deny"))

    text, attached, images = box.expand_mentions(
        f"Look at @src/app.py and @notes.txt. Mail me@example.com, use @property, not @{outside} or @../x"
    )
    assert attached == ["src/app.py", "notes.txt"]
    assert images == []
    assert '<file path="src/app.py">' in text and "print('hi')" in text and "note" in text
    assert "top secret" not in text
    assert text.startswith("Look at @src/app.py")

    same, none, _ = box.expand_mentions("no mention here, and @missing.py stays text")
    assert none == [] and same == "no mention here, and @missing.py stays text"

    twice, attached, _ = box.expand_mentions("@notes.txt and again @notes.txt")
    assert attached == ["notes.txt"] and twice.count("<file path=") == 1


# ── Custom commands ──────────────────────────────────────────────────────────

def test_commands_project_overrides_user_and_arguments(tmp_path):
    user_dir = config_dir() / "commands"
    user_dir.mkdir(parents=True)
    (user_dir / "ship.md").write_text("User ship")
    (user_dir / "standup.md").write_text("---\ndescription: Daily summary\n---\nSummarise yesterday's commits.")
    project_dir = tmp_path / ".terminallm" / "commands"
    project_dir.mkdir(parents=True)
    (project_dir / "ship.md").write_text("Run the tests, then describe the release of $ARGUMENTS.")
    (project_dir / "Bad Name.md").write_text("ignored")

    commands = load_commands(tmp_path)
    assert sorted(commands) == ["ship", "standup"]
    assert commands["ship"].source == "project" and commands["standup"].description == "Daily summary"
    assert render_command(commands["ship"], "v2") == "Run the tests, then describe the release of v2."
    assert render_command(commands["standup"], "") == "Summarise yesterday's commits."
    assert render_command(commands["standup"], "in French").endswith("commits.\n\nin French")


def test_custom_command_runs_as_a_prompt_and_unknown_is_reported(make_client, tmp_path, capsys):
    project_dir = tmp_path / ".terminallm" / "commands"
    project_dir.mkdir(parents=True)
    (project_dir / "ship.md").write_text("Describe the release of $ARGUMENTS.")
    client, runtime = make_client([([{"text": "ok"}], "end_turn")])
    state = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(mode="deny"))
    state.agent.client = client

    assert cli.handle_command("/ship v2 today", state, cli.PrintEvents()) is True
    assert runtime.requests[0]["messages"][0]["content"] == [{"text": "Describe the release of v2 today."}]

    assert cli.handle_command("/nope", state, cli.PrintEvents()) is True
    assert len(runtime.requests) == 1


# ── Completion ───────────────────────────────────────────────────────────────

def test_completion_of_commands_skills_and_files():
    completer = ui.InputCompleter(
        lambda: {**ui.BUILTIN_COMMANDS, "/ship": "Ship it"},
        lambda: ["code", "changelog", "review"],
        lambda: ["src/app.py", "src/api/routes.py", "README.md", "tests/test_app.py"],
    )
    assert complete(completer, "/mo") == ["/model", "/models"]
    assert "/ship" in complete(completer, "/s") and "/skill" in complete(completer, "/s")
    assert complete(completer, "/model x") == []
    assert complete(completer, "/skill c") == ["code", "changelog", "custom"]
    assert complete(completer, "open @src/a") == ["src/app.py", "src/api/routes.py"]
    assert complete(completer, "open @app") == ["src/app.py", "tests/test_app.py"]
    assert complete(completer, "mail a@b") == []
    assert complete(completer, "plain text") == []


def test_help_shows_the_arguments_written_in_brackets(capsys):
    """Rich reads [word] as a style tag and prints nothing for it, unless the bracket is escaped."""
    ui.print_help()
    captured = capsys.readouterr()
    printed = captured.out + captured.err  # print mode, used by other tests, moves the console to stderr
    for hint in ("/compact [focus]", "/export [file]", "/models [filter]", "/<name> [args]"):
        assert hint in printed


def test_file_list_for_completion_skips_ignored_dirs(tmp_path):
    (tmp_path / "a.py").write_text("")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "x.js").write_text("")
    assert ToolBox(tmp_path, Permissions(mode="deny")).list_files() == ["a.py"]


def test_status_bar_text_says_where_you_are():
    assert ui.status_bar_text("m.id", 0) == " m.id · new conversation"
    assert ui.status_bar_text("m.id", 25_000, 100_000) == " m.id · context 25,000 tokens (25% of auto-compact)"
    assert ui.status_bar_text("m.id", 1_234, 0) == " m.id · context 1,234 tokens"
    full = ui.status_bar_text("m.id", 50_000, 100_000, cost=0.5, plan_mode=True, tools_enabled=False)
    assert full == " m.id · context 50,000 tokens (50% of auto-compact) · about $0.50 · plan mode · tools off"


def test_status_bar_follows_the_session_state(make_client, tmp_path):
    usage = {"inputTokens": 1_000_000, "outputTokens": 0}
    client, _ = make_client([([{"text": "hi"}], "end_turn", usage)])
    cfg = dict(DEFAULT_CONFIG, model_id="test.model", memory_enabled=False, compact_threshold=0,
               prices={"test.model": {"input": 2, "output": 2}})
    state = AppState(cfg, {}, tmp_path, Permissions(mode="deny"))
    state.client = state.agent.client = client

    assert cli.status_bar(state) == " test.model · new conversation"
    cli.send("hello", state, cli.PrintEvents())
    cli.handle_command("/plan", state, cli.PrintEvents())
    assert cli.status_bar(state) == " test.model · context 1,000,000 tokens · about $2.00 · plan mode"
