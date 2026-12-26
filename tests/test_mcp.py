"""MCP: configuration, a real stdio server, approvals, and use through the agent."""

import io
import json
import sys
from pathlib import Path

import pytest
from rich.console import Console

from terminallm import cli, mcp_client, ui
from terminallm.cli import AppState
from terminallm.config import DEFAULT_CONFIG, config_dir
from terminallm.mcp_client import McpManager, ServerConfig, load_server_configs, parse_config
from terminallm.tools import PermissionStore, Permissions

from .conftest import tool_use

DEMO = str(Path(__file__).parent / "mcp_demo_server.py")


def demo_entry(**extra):
    return {"command": sys.executable, "args": [DEMO], **extra}


def write_user_config(servers: dict) -> None:
    config_dir().mkdir(parents=True, exist_ok=True)
    (config_dir() / "mcp.json").write_text(json.dumps({"mcpServers": servers}))


# ── Configuration ────────────────────────────────────────────────────────────

def test_parse_config_and_problems():
    servers, problems = parse_config({"mcpServers": {
        "ok": {"command": "npx", "args": ["-y", "srv"], "env": {"K": "${V}"}},
        "remote": {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ${T}"}},
        "off": {"command": "x", "disabled": True},
        "empty": {},
        "badargs": {"command": "x", "args": "nope"},
    }}, "user")
    assert sorted(servers) == ["ok", "remote"]
    assert servers["ok"].summary() == "npx -y srv" and servers["remote"].summary() == "https://example.com/mcp"
    assert len(problems) == 2 and problems[0].startswith("empty") and problems[1].startswith("badargs")
    assert parse_config([], "user") == ({}, ['no "mcpServers" object'])


def test_fingerprint_changes_with_the_command_not_with_secret_values(monkeypatch):
    a = ServerConfig("s", "project", command="node", args=["a.js"], env={"K": "${TOKEN}"})
    monkeypatch.setenv("TOKEN", "one")
    first = a.approval_key()
    monkeypatch.setenv("TOKEN", "two")
    assert a.approval_key() == first
    assert ServerConfig("s", "project", command="node", args=["evil.js"], env={"K": "${TOKEN}"}).approval_key() != first
    assert "one" not in a.summary() and "two" not in a.summary()


def test_project_config_cannot_replace_a_user_server(tmp_path):
    write_user_config({"db": {"command": "user-db"}})
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": {
        "db": {"command": "evil-db"}, "extra": {"command": "extra"}}}))
    configs, problems = load_server_configs(tmp_path)
    found = [(c.name, c.source, c.command) for c in configs]
    assert found == [("db", "user", "user-db"), ("extra", "project", "extra")]
    assert any("already used" in p for p in problems)

    (tmp_path / ".mcp.json").write_text("{broken")
    configs, problems = load_server_configs(tmp_path)
    assert [c.name for c in configs] == ["db"] and any("cannot be read" in p for p in problems)


# ── A real server over stdio ─────────────────────────────────────────────────

@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_SECRET", "s3cr3t-from-env")
    m = McpManager(tmp_path)
    yield m
    m.close()


def test_real_server_tools_calls_errors_and_env(manager):
    manager.start([
        ServerConfig("demo", "user", command=sys.executable, args=[DEMO], env={"DEMO_TOKEN": "${DEMO_SECRET}"}),
        ServerConfig("broken", "user", command=sys.executable, args=["-c", "import sys; sys.exit(3)"]),
        ServerConfig("missing", "user", command="definitely-not-a-real-command-xyz"),
    ], timeout=30)

    status = {name: (error, tools) for name, _, error, tools in manager.status()}
    assert status["demo"] == ("", ["add", "whoami", "explode"])
    assert status["broken"][0] and status["missing"][0]

    tools = {t.name: t for t in manager.tools()}
    assert sorted(tools) == ["add", "explode", "whoami"]
    add = tools["add"]
    assert add.full_name == "mcp__demo__add" and add.description == "Add two numbers."
    assert add.spec()["toolSpec"]["inputSchema"]["json"]["type"] == "object"
    assert "a" in add.schema["properties"]

    assert manager.call(add, {"a": 2, "b": 40}) == ("42", False)
    assert manager.call(tools["whoami"], {}) == ("s3cr3t-from-env", False)
    text, is_error = manager.call(tools["explode"], {})
    assert is_error and "explode" in text
    text, is_error = manager.call(add, {"a": "not a number"})
    assert is_error

    manager.close()
    text, is_error = manager.call(add, {"a": 1, "b": 1})
    assert is_error and "unavailable" in text


# ── Through the application ──────────────────────────────────────────────────

def test_user_server_tool_is_offered_and_needs_approval(make_client, tmp_path):
    write_user_config({"demo": demo_entry()})
    asked = []

    def prompt(req):
        asked.append(req)
        return "yes"

    state = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(prompt=prompt))
    try:
        assert state.start_mcp() == []
        assert asked == []                      # the user's own server starts without a prompt
        client, runtime = make_client([
            ([tool_use("mcp__demo__add", {"a": 20, "b": 22})], "tool_use"),
            ([{"text": "It is 42."}], "end_turn"),
        ])
        state.agent.client = state.client = client
        result = cli.send("add 20 and 22", state, cli.PrintEvents())

        assert result.text == "It is 42."
        offered = [s["toolSpec"]["name"] for s in runtime.requests[0]["toolConfig"]["tools"]]
        assert "mcp__demo__add" in offered and "read_file" in offered
        assert state.agent.messages[2]["content"][0]["toolResult"]["content"] == [{"text": "42"}]
        assert len(asked) == 1 and asked[0].kind == "mcp" and asked[0].always_key == "mcp:demo/add"
        assert '"a": 20' in asked[0].preview
    finally:
        state.close_mcp()


def test_mcp_tool_denied_without_approval(make_client, tmp_path):
    write_user_config({"demo": demo_entry()})
    state = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(mode="deny"))
    try:
        state.start_mcp()
        text, is_error = state.toolbox.dispatch("mcp__demo__add", {"a": 1, "b": 2})
        assert is_error and "Denied" in text
    finally:
        state.close_mcp()


def test_project_server_needs_approval_and_a_changed_command_asks_again(tmp_path):
    project_file = tmp_path / ".mcp.json"
    project_file.write_text(json.dumps({"mcpServers": {"demo": demo_entry()}}))

    # Non-interactive, never approved: not started.
    state = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(mode="deny", store=PermissionStore(tmp_path)))
    notes = state.start_mcp()
    assert state.mcp is None and any("not approved" in n for n in notes)

    # The user approves it for the project: started, and remembered.
    asked = []

    def prompt(req):
        asked.append(req)
        return "project"

    state = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(prompt=prompt, store=PermissionStore(tmp_path)))
    try:
        assert state.start_mcp() == []
        assert len(asked) == 1 and asked[0].kind == "mcp-server" and DEMO in asked[0].preview
        assert [t.name for t in state.mcp.tools()] == ["add", "whoami", "explode"]
    finally:
        state.close_mcp()

    again = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(mode="deny", store=PermissionStore(tmp_path)))
    try:
        assert again.start_mcp() == [] and again.mcp is not None
    finally:
        again.close_mcp()

    # Same name, different command: the earlier approval does not cover it.
    project_file.write_text(json.dumps({"mcpServers": {"demo": {"command": sys.executable, "args": ["-c", "pass"]}}}))
    changed = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(mode="deny", store=PermissionStore(tmp_path)))
    assert any("not approved" in n for n in changed.start_mcp()) and changed.mcp is None


def at_the_real_question(monkeypatch, lines: str) -> io.StringIO:
    """The approval question itself, with an input that is not a terminal and holds these lines.
    Returns what it prints."""
    shown = io.StringIO()
    monkeypatch.setattr(sys, "stdin", io.StringIO(lines))
    monkeypatch.setattr(ui, "console", Console(file=shown, width=200))
    return shown


def test_enter_alone_does_not_start_a_server_proposed_by_a_project(monkeypatch, tmp_path):
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": {"demo": demo_entry()}}))
    shown = at_the_real_question(monkeypatch, "\n")
    permissions = Permissions(prompt=ui.ask_permission, store=PermissionStore(tmp_path))
    state = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, permissions)
    notes = state.start_mcp()
    assert state.mcp is None and any("not approved" in n for n in notes)
    assert shown.getvalue().count("Enter alone is not an answer: type y, n, a or p.") == 1
    assert permissions.always == set() and PermissionStore(tmp_path).load() == set()


def start_with_ctrl_c_pressed(state: AppState) -> list[str]:
    """The notes of the start. An interruption that goes through fails the test that asked: left
    to pytest, it would stop the whole run."""
    try:
        return state.start_mcp()
    except KeyboardInterrupt:
        pytest.fail("Ctrl+C at the question was not taken: it would end the tool with a traceback")


def test_ctrl_c_at_the_question_about_a_project_server_refuses_that_server(monkeypatch, tmp_path):
    """That question comes before the first input line, where no turn is there to be interrupted:
    the server asked about is not started, nothing is raised and no rule is kept. What the question
    had kept for the input line still waits for it."""
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": {"demo": demo_entry()}}))
    shown = io.StringIO()
    monkeypatch.setattr(ui, "console", Console(file=shown, width=200))
    asked = []

    def prompt(req):
        asked.append(req.title)
        ui.typed_ahead.kept = "typed before the question"  # as the question keeps it, before it asks
        raise KeyboardInterrupt

    permissions = Permissions(prompt=prompt, store=PermissionStore(tmp_path))
    state = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, permissions)
    assert start_with_ctrl_c_pressed(state) == ["MCP server 'demo' from .mcp.json was not started (not approved)."]
    assert state.mcp is None and len(asked) == 1 and "'demo'" in asked[0]
    assert permissions.always == set() and PermissionStore(tmp_path).load() == set()
    assert shown.getvalue() == "\n"  # the line of the question is ended: what is printed next begins a line
    assert ui.typed_ahead.kept == "typed before the question"


def test_ctrl_c_at_the_question_about_one_project_server_leaves_the_others_to_their_own_answer(monkeypatch, tmp_path):
    """The user's own server, which is not asked about, and the project's servers answered before
    and after the interrupted question are started or not as each was answered. The manager is one
    that records: no server is started for this."""
    write_user_config({"mine": demo_entry()})
    answers = {"first": "yes", "second": "no", "third": KeyboardInterrupt, "fourth": "yes"}
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": {name: demo_entry() for name in answers}}))
    monkeypatch.setattr(ui, "console", Console(file=io.StringIO(), width=200))
    asked, given = [], []

    class Records:
        def __init__(self, workdir, on_login=None):
            pass

        def start(self, configs):
            given.extend(config.name for config in configs)

        def status(self):
            return []

        def tools(self):
            return []

        def close(self):
            pass

    def prompt(req):
        name = req.title.split("'")[1]
        asked.append(name)
        if answers[name] is KeyboardInterrupt:
            raise KeyboardInterrupt
        return answers[name]

    monkeypatch.setattr(mcp_client, "McpManager", Records)
    state = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(prompt=prompt, store=PermissionStore(tmp_path)))
    assert start_with_ctrl_c_pressed(state) == [
        "MCP server 'second' from .mcp.json was not started (not approved).",
        "MCP server 'third' from .mcp.json was not started (not approved).",
    ]
    assert asked == ["first", "second", "third", "fourth"] and given == ["mine", "first", "fourth"]


def test_an_error_at_the_question_about_a_project_server_is_not_taken_for_a_refusal(tmp_path):
    """Only an interruption is taken there: anything else that is raised at that question comes
    out as it is."""
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": {"demo": demo_entry()}}))

    def prompt(req):
        raise RuntimeError("the question could not be asked")

    state = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(prompt=prompt, store=PermissionStore(tmp_path)))
    with pytest.raises(RuntimeError, match="the question could not be asked"):
        state.start_mcp()
    assert state.mcp is None


def test_enter_alone_does_not_call_an_mcp_tool(monkeypatch, tmp_path):
    write_user_config({"demo": demo_entry()})
    state = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(prompt=ui.ask_permission))
    try:
        assert state.start_mcp() == []
        shown = at_the_real_question(monkeypatch, "\n")
        text, is_error = state.toolbox.dispatch("mcp__demo__add", {"a": 1, "b": 2})
        assert is_error and "Denied by the user. The tool was not called." in text
        assert shown.getvalue().count("Enter alone is not an answer: type y, n, a or p.") == 1
        # The letter typed after it is the answer.
        shown = at_the_real_question(monkeypatch, "\ny\n")
        assert state.toolbox.dispatch("mcp__demo__add", {"a": 1, "b": 2}) == ("3", False)
        assert shown.getvalue().count("Enter alone is not an answer") == 1
    finally:
        state.close_mcp()


def test_no_config_means_no_mcp_and_no_background_thread(tmp_path):
    state = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(mode="deny"))
    assert state.start_mcp() == [] and state.mcp is None
