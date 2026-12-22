"""Saved permissions, plan mode, task list, images, web fetch and sub-agents."""

import os
import http.server
import threading

import pytest

from terminallm import cli, memory, web
from terminallm.agent import Agent
from terminallm.cli import AppState
from terminallm.config import DEFAULT_CONFIG, config_dir
from terminallm.skills import build_system_prompt
from terminallm.tools import PermissionStore, Permissions, ToolBox

from .conftest import tool_use
from .test_agent import SPECS, assert_valid_history, echo

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def names(specs):
    return [s["toolSpec"]["name"] for s in specs]


# ── Saved permissions ────────────────────────────────────────────────────────

def test_project_answer_is_saved_and_reloaded_for_that_project_only(tmp_path):
    project, other = tmp_path / "a", tmp_path / "b"
    project.mkdir()
    other.mkdir()
    answers = iter(["project", "always"])
    perms = Permissions(prompt=lambda req: next(answers), store=PermissionStore(project))
    box = ToolBox(project, perms)
    assert box.dispatch("write_file", {"path": "x.txt", "content": "1"})[1] is False
    assert box.dispatch("run_shell", {"command": "echo hi"})[0] == "hi"
    assert perms.saved == {"write"} and perms.always == {"write", "shell:echo hi"}

    # A later session, even non-interactive, keeps the saved rule and only that one.
    later = ToolBox(project, Permissions(mode="deny", store=PermissionStore(project)))
    assert later.dispatch("write_file", {"path": "y.txt", "content": "2"})[1] is False
    assert later.dispatch("run_shell", {"command": "echo hi"})[1] is True

    elsewhere = ToolBox(other, Permissions(mode="deny", store=PermissionStore(other)))
    assert elsewhere.dispatch("write_file", {"path": "y.txt", "content": "2"})[1] is True
    assert not (project / ".terminallm").exists()          # nothing is stored in the project
    assert (config_dir() / "permissions.json").exists()

    perms.clear()
    assert PermissionStore(project).load() == set() and perms.always == set()


# ── Plan mode ────────────────────────────────────────────────────────────────

def test_plan_mode_blocks_changes_even_with_auto_approval(tmp_path):
    (tmp_path / "a.txt").write_text("old")
    perms = Permissions(mode="auto")
    perms.plan_mode = True
    box = ToolBox(tmp_path, perms)
    for name, args in [("write_file", {"path": "a.txt", "content": "new"}),
                       ("edit_file", {"path": "a.txt", "old_string": "old", "new_string": "new"})]:
        text, is_error = box.dispatch(name, args)
        assert is_error and "plan mode" in text
    assert (tmp_path / "a.txt").read_text() == "old"
    assert box.dispatch("read_file", {"path": "a.txt"})[1] is False

    perms.plan_mode = False
    assert box.dispatch("write_file", {"path": "a.txt", "content": "new"})[1] is False


def test_plan_command_and_system_prompt(tmp_path):
    state = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(mode="deny"))
    assert "Plan mode is ON" not in state.build_system()
    cli.handle_command("/plan", state, cli.PrintEvents())
    assert state.permissions.plan_mode and "Plan mode is ON" in state.build_system()
    cli.handle_command("/plan off", state, cli.PrintEvents())
    assert not state.permissions.plan_mode
    assert AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(mode="deny"), plan=True).permissions.plan_mode
    assert cli.parse_args(["--plan"]).plan is True


# ── Task list ────────────────────────────────────────────────────────────────

def test_update_todos_validates_and_notifies(tmp_path):
    box = ToolBox(tmp_path, Permissions(mode="deny"))
    seen = []
    box.on_todos = seen.append
    todos = [{"content": "Read code", "status": "completed"}, {"content": "Fix bug", "status": "in_progress"}]
    text, is_error = box.dispatch("update_todos", {"todos": todos})
    assert not is_error and text == "Task list updated: 1 of 2 completed."
    assert box.todos == todos and seen == [todos]

    assert box.dispatch("update_todos", {"todos": [{"content": "x", "status": "doing"}]})[1] is True
    assert box.dispatch("update_todos", {"todos": [{"status": "pending"}]})[1] is True
    assert box.todos == todos
    assert "update_todos" in names(box.specs()) and "update_todos" not in names(box.specs(for_subagent=True))


# ── Images ───────────────────────────────────────────────────────────────────

def test_image_mention_becomes_an_image_block_and_survives_resume(make_client, tmp_path):
    (tmp_path / "shot.png").write_bytes(PNG)
    (tmp_path / "notes.txt").write_text("hello")
    (tmp_path / "huge.jpg").write_bytes(b"\xff" * 4_000_000)
    box = ToolBox(tmp_path, Permissions(mode="deny"))
    text, attached, images = box.expand_mentions("Compare @shot.png with @notes.txt and @huge.jpg")
    assert attached == ["shot.png", "notes.txt"]
    assert images == [{"image": {"format": "png", "source": {"bytes": PNG}}}]
    assert "hello" in text and "PNG" not in text

    client, runtime = make_client([([{"text": "a screenshot"}], "end_turn")])
    agent = Agent(client, SPECS, echo)
    agent.send(text, attachments=images)
    sent = runtime.requests[0]["messages"][0]["content"]
    assert sent[0] == images[0] and "text" in sent[1]
    assert_valid_history(agent.messages)

    memory.save_conversation("/work/img", "0a1b2c3d", agent.messages)
    assert memory.load_conversation("/work/img", "0a1b2c3d")[0] == agent.messages
    assert "PNG" not in str(memory.transcript(agent.messages))


# ── Web fetch ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("url", ["ftp://example.com/x", "file:///etc/passwd", "http://", "http://user:pw@example.com/"])
def test_bad_urls_are_refused(url):
    with pytest.raises(web.FetchError):
        web.split_url(url)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "169.254.169.254", "10.0.0.5", "192.168.1.1", "::1"])
def test_non_public_hosts_are_refused(host):
    with pytest.raises(web.FetchError):
        web.check_public_host(host)


def test_html_to_text_drops_scripts_and_keeps_structure():
    html = ("<html><head><title>My  Page</title><style>p{}</style></head><body><script>evil()</script>"
            "<h1>Hello</h1><p>First   line</p><ul><li>one</li><li>two</li></ul></body></html>")
    assert web.html_to_text(html) == "Title: My Page\n\nHello\n\nFirst line\n\none\n\ntwo"


@pytest.fixture
def site():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/page")
                self.end_headers()
            elif self.path == "/page":
                body = b"<html><title>T</title><body><p>Welcome</p><script>x</script></body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/binary":
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.end_headers()
                self.wfile.write(b"\x00\x01")
            else:
                self.send_error(404)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_web_fetch_tool(site, tmp_path):
    asked = []

    def prompt(req):
        asked.append(req)
        return "always"

    box = ToolBox(tmp_path, Permissions(prompt=prompt))

    # Default: an address that is local by its spelling is refused without asking.
    for url in (f"{site}/page", "http://localhost:8080/", "http://[::1]/", "http://10.0.0.5/"):
        text, is_error = box.dispatch("web_fetch", {"url": url})
        assert is_error and "non-public" in text
    assert asked == []

    box.allow_private_fetch = True
    text, is_error = box.dispatch("web_fetch", {"url": f"{site}/redirect"})
    assert asked[0].kind == "fetch" and asked[0].always_key == "fetch:127.0.0.1"
    assert not is_error and "Welcome" in text and "Untrusted web content" in text and "<p>" not in text
    assert f"{site}/page" in text.splitlines()[0]
    assert len(asked) == 1                                   # "always" for that host was remembered

    assert "HTTP 404" in box.dispatch("web_fetch", {"url": f"{site}/missing"})[0]
    assert "unsupported content type" in box.dispatch("web_fetch", {"url": f"{site}/binary"})[0]
    assert box.dispatch("web_fetch", {"url": "file:///etc/passwd"})[1] is True

    denied = ToolBox(tmp_path, Permissions(mode="deny"))
    text, is_error = denied.dispatch("web_fetch", {"url": "https://example.com/"})
    assert is_error and "Denied" in text


# ── Sub-agents ───────────────────────────────────────────────────────────────

def test_subagent_runs_separately_and_only_its_report_comes_back(make_client, tmp_path):
    (tmp_path / "big.txt").write_text("NEEDLE-123\n" + "filler\n" * 50)
    client, runtime = make_client([
        ([tool_use("run_subagent", {"task": "Find the needle in big.txt", "description": "find needle"})], "tool_use"),
        ([tool_use("read_file", {"path": "big.txt"}, "s1")], "tool_use"),       # sub-agent
        ([{"text": "The needle is NEEDLE-123."}], "end_turn"),                  # sub-agent report
        ([{"text": "Found it: NEEDLE-123"}], "end_turn"),
    ])
    state = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(mode="deny"))
    state.agent.client = state.client = client
    result = cli.send("where is the needle?", state, cli.PrintEvents())

    assert result.text == "Found it: NEEDLE-123"
    main, sub = runtime.requests[0], runtime.requests[1]
    assert "run_subagent" in names(main["toolConfig"]["tools"])
    sub_tools = names(sub["toolConfig"]["tools"])
    assert "run_subagent" not in sub_tools and "update_todos" not in sub_tools and "read_file" in sub_tools
    assert sub["messages"] == [{"role": "user", "content": [{"text": "Find the needle in big.txt"}]}]
    assert "sub-agent" in sub["system"][0]["text"]

    # The main conversation holds the report, not the file the sub-agent read.
    history = str(state.agent.messages)
    assert "The needle is NEEDLE-123." in history and "filler" not in history
    assert_valid_history(state.agent.messages)
    assert state.agent.total_usage["inputTokens"] == 40      # 2 main + 2 sub-agent calls


def test_subagent_cannot_nest_or_touch_the_task_list(tmp_path):
    box = ToolBox(tmp_path, Permissions(mode="deny"))
    assert box.dispatch("run_subagent", {"task": "x"})[1] is True      # no runner configured

    def runner(task):
        nested = box.dispatch("run_subagent", {"task": "again"})
        todos = box.dispatch("update_todos", {"todos": []})
        return f"{nested[1]} {todos[1]}"

    box.subagent_runner = runner
    assert box.dispatch("run_subagent", {"task": "do it"}) == ("True True", False)
    assert box.in_subagent is False
    assert box.dispatch("run_subagent", {"task": "  "})[1] is True


def test_subagent_prompt_and_external_tools(tmp_path):
    assert "sub-agent" in build_system_prompt(workdir=tmp_path, tools_enabled=True, subagent=True)
    box = ToolBox(tmp_path, Permissions(mode="deny"))
    box.external_specs = [{"toolSpec": {"name": "mcp__x__y", "description": "", "inputSchema": {"json": {}}}}]
    box.external_handlers = {"mcp__x__y": lambda inp: (f"got {inp['a']}", False)}
    assert "mcp__x__y" in names(box.specs()) and "mcp__x__y" in names(box.specs(for_subagent=True))
    assert box.dispatch("mcp__x__y", {"a": 1}) == ("got 1", False)
    box.external_handlers["mcp__x__y"] = lambda inp: 1 / 0
    assert box.dispatch("mcp__x__y", {"a": 1})[1] is True



def test_web_fetch_private_name_is_refused_after_approval(tmp_path, monkeypatch):
    """A name only shows it is private once resolved, and resolving waits for approval."""
    asked = []
    lookups = []

    def fake_getaddrinfo(host, *args, **kwargs):
        lookups.append((host, len(asked)))
        return [(2, 1, 6, "", ("10.1.2.3", 0))]

    monkeypatch.setattr("terminallm.web.socket.getaddrinfo", fake_getaddrinfo)
    box = ToolBox(tmp_path, Permissions(prompt=lambda req: asked.append(req) or "yes"))
    text, is_error = box.dispatch("web_fetch", {"url": "http://intranet.example/"})
    assert is_error and "non-public" in text
    assert len(asked) == 1 and lookups == [("intranet.example", 1)]


def test_non_interactive_denial_names_the_terminallm_option(tmp_path):
    box = ToolBox(tmp_path, Permissions(mode="deny"))
    text, is_error = box.dispatch("run_shell", {"command": "rm notes.txt"})
    assert is_error and text.startswith("Error: Denied")
    assert "start terminallm" in text and "adding --yes to a command changes nothing" in text


def test_system_prompt_names_the_shell(tmp_path):
    from terminallm.skills import shell_name

    prompt = build_system_prompt(workdir=tmp_path, tools_enabled=True)
    assert f"- Shell commands run through: {shell_name()}" in prompt
    assert ("cmd.exe" in shell_name()) == (os.name == "nt")
