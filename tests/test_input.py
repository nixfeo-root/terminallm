"""@file mentions, custom slash commands, input completion, and what is kept of what is typed."""

import os

import pytest
from prompt_toolkit.document import Document
from prompt_toolkit.history import FileHistory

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


# ── What is typed at the prompt ──────────────────────────────────────────────

TYPED_BEFORE = "\n# 2026-01-01 10:00:00\n+typed before\n"  # as the input line writes a line


def its_owners_only(path) -> bool:
    """Windows has no owner-only mode bits: the user profile's protection applies there."""
    return os.name != "posix" or oct(path.stat().st_mode & 0o777) == "0o600"


def an_older_history_file() -> "os.PathLike":
    """One written by an earlier version: with the modes any new file gets."""
    kept = config_dir() / "input_history"
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_bytes(TYPED_BEFORE.encode("utf-8"))  # as the input line writes it: no line ending of the system
    kept.chmod(0o644)
    return kept


def test_what_is_typed_at_the_prompt_is_kept_in_a_file_only_its_owner_can_read():
    kept = config_dir() / "input_history"
    history = ui.get_prompt_session().history
    assert not kept.exists()  # made when the first line is added: a session where nothing is typed leaves none
    history.append_string("first line")
    assert "+first line" in kept.read_text(encoding="utf-8") and its_owners_only(kept)
    # A later session finds the line there, for the up-arrow key and the suggestions.
    assert list(ui.get_prompt_session().history.load_history_strings()) == ["first line"]


def test_an_older_history_file_is_made_its_owners_only_when_a_session_starts():
    kept = an_older_history_file()
    history = ui.get_prompt_session().history
    assert its_owners_only(kept)  # before anything is typed
    assert list(history.load_history_strings()) == ["typed before"] and kept.read_text(encoding="utf-8") == TYPED_BEFORE


def test_an_older_history_file_is_closed_to_the_others_and_its_owner_may_read_and_write_it_as_before(monkeypatch):
    """Memory enabled or not, whatever its modes were: a file made read-only stays read-only, and
    what its owner may read and write is neither taken away nor given back. Its modes are set only
    where there is something to take away."""
    change, set_by_the_look = os.chmod, []

    def watched(path, mode, **how):
        set_by_the_look.append(mode)
        change(path, mode, **how)

    # Ordinary ones; each bit of the group and of the others alone; private already; read-only; write-only;
    # and one its owner can do nothing with.
    modes = (0o644, 0o664, 0o666, 0o677, 0o640, 0o620, 0o610, 0o604, 0o602, 0o601, 0o600, 0o400, 0o200,
             0o444, 0o440, 0o244, 0o044)
    for remember in (True, False):
        for before in modes:
            kept = an_older_history_file()
            kept.chmod(before)
            set_by_the_look.clear()
            try:
                with monkeypatch.context() as during:
                    during.setattr(os, "chmod", watched)
                    ui.get_prompt_session(remember=remember)
                after = kept.stat().st_mode & 0o777
            finally:
                kept.chmod(0o644)  # so that the next round, and the clean-up, can replace it
            if os.name == "posix":
                assert oct(after) == oct(before & 0o600), oct(before)
                # a file that is already private is not touched: a change its owner makes just then is not undone
                assert bool(set_by_the_look) == bool(before & ~0o600), oct(before)
            else:  # on Windows a mode only says whether a file is read-only
                assert bool(after & 0o222) == bool(before & 0o200), oct(before)


def test_a_history_file_made_anew_during_a_session_is_its_owners_only_too(monkeypatch):
    kept = config_dir() / "input_history"
    history = ui.get_prompt_session().history
    history.append_string("first line")
    private_when_written = []  # the file as it is at the moment the input line writes each line to it
    write = FileHistory.store_string

    def watched(self, line):
        private_when_written.append(kept.exists() and its_owners_only(kept))
        write(self, line)

    monkeypatch.setattr(FileHistory, "store_string", watched)
    kept.unlink()  # removed to forget it, as the README says
    history.append_string("second line")
    assert its_owners_only(kept) and "+second line" in kept.read_text(encoding="utf-8")
    kept.chmod(0o644)  # or opened up by another program
    history.append_string("third line")
    assert its_owners_only(kept) and "+third line" in kept.read_text(encoding="utf-8")
    assert private_when_written == [True, True]  # made so before each line is added, not after


def test_a_history_file_removed_as_a_line_is_added_is_not_left_open_to_others(monkeypatch):
    """The line is written by prompt_toolkit, which opens the file by its name: a file removed just
    before that is made anew with the modes any file gets. It is looked at once more afterwards."""
    kept = config_dir() / "input_history"
    history = ui.get_prompt_session().history
    write = FileHistory.store_string

    def removed_first(self, line):
        kept.unlink()
        write(self, line)

    monkeypatch.setattr(FileHistory, "store_string", removed_first)
    history.append_string("first line")
    assert its_owners_only(kept) and "+first line" in kept.read_text(encoding="utf-8")


def test_with_memory_disabled_the_history_file_is_neither_read_nor_written():
    kept = an_older_history_file()
    history = ui.get_prompt_session(remember=False).history
    assert list(history.load_history_strings()) == []
    history.append_string("typed now")
    assert history.get_strings() == ["typed now"]  # the up-arrow knows the lines of the session
    assert kept.read_text(encoding="utf-8") == TYPED_BEFORE
    assert its_owners_only(kept)  # the older file is made its owner's only all the same


def test_with_memory_disabled_no_history_file_is_made_and_no_folder_for_it():
    history = ui.get_prompt_session(remember=False).history
    history.append_string("typed now")
    assert not (config_dir() / "input_history").exists() and not config_dir().exists()


def test_with_memory_disabled_nothing_is_added_to_a_settings_folder_that_exists():
    """The usual case: the folder is there, with the settings file that turns memory off."""
    config_dir().mkdir(parents=True)
    (config_dir() / "config.json").write_text('{"memory_enabled": false}', encoding="utf-8")
    ui.get_prompt_session(remember=False).history.append_string("typed now")
    assert sorted(path.name for path in config_dir().iterdir()) == ["config.json"]


def test_a_history_path_that_is_a_folder_is_left_as_it_is_and_does_not_stop_a_session_from_starting():
    kept = config_dir() / "input_history"
    kept.mkdir(parents=True)
    modes = kept.stat().st_mode
    for remember in (True, False):
        ui.get_prompt_session(remember=remember)  # it is not a file: nothing is raised
    ui._owner_only(str(kept))  # nor by the look that comes before a line is added
    assert kept.is_dir() and kept.stat().st_mode == modes


def test_a_history_file_that_cannot_be_made_private_does_not_stop_the_input_line(monkeypatch):
    def refuses(*args, **kwargs):
        raise OSError("the modes cannot be changed")

    kept = an_older_history_file()
    monkeypatch.setattr(os, "chmod", refuses)
    for remember in (True, False):
        history = ui.get_prompt_session(remember=remember).history
        history.append_string("typed now")
    assert kept.read_text(encoding="utf-8").count("+typed now") == 1  # written once, by the session that remembers


def test_a_new_history_file_is_its_owners_only_from_the_start(monkeypatch):
    """Made so, not changed afterwards: there is no moment when it holds a line and others can read it."""
    changed = []
    monkeypatch.setattr(os, "chmod", lambda path, mode, **how: changed.append(mode))
    history = ui.get_prompt_session().history
    history.append_string("first line")
    history.append_string("second line")  # the look before this one finds the file there, already private
    kept = config_dir() / "input_history"
    assert "+first line" in kept.read_text(encoding="utf-8") and its_owners_only(kept)
    assert os.name != "posix" or not changed  # nothing had to be changed afterwards


def test_on_windows_the_modes_of_the_history_file_are_never_set(monkeypatch):
    """A mode only says whether a file is read-only there, and every file reads as open to all:
    setting it again at each look could only undo what its owner sets at that instant."""
    changed = []
    kept = an_older_history_file()
    monkeypatch.setattr(ui, "ON_WINDOWS", True)
    monkeypatch.setattr(os, "chmod", lambda path, mode, **how: changed.append(mode))
    history = ui.get_prompt_session().history
    history.append_string("typed now")
    assert "+typed now" in kept.read_text(encoding="utf-8") and not changed


@pytest.mark.parametrize("enabled", [True, False])
def test_a_session_keeps_what_is_typed_only_where_memory_is_enabled(monkeypatch, make_client, tmp_path, enabled):
    asked = []

    class NothingTyped:
        def prompt(self, *args, **kwargs):
            raise EOFError  # Ctrl+D at the first input line

    client, _ = make_client([])
    client.check_credentials = lambda: (True, "test credentials")
    monkeypatch.setattr(cli, "BedrockClient", lambda cfg: client)
    monkeypatch.setattr(ui, "get_prompt_session", lambda completer, **how: asked.append(how) or NothingTyped())
    monkeypatch.chdir(tmp_path)
    assert cli.run_interactive(dict(DEFAULT_CONFIG, memory_enabled=enabled), {}, resume=False) == 0
    assert asked == [{"remember": enabled}]
