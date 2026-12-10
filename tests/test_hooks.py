"""Hooks: the user's commands around tool calls."""

import json
import sys
from pathlib import Path

import pytest

from terminallm import cli, hooks
from terminallm.agent import Agent
from terminallm.cli import AppState
from terminallm.config import DEFAULT_CONFIG, config_dir
from terminallm.hooks import Hook, HookConfigError, HookRunner, load_hooks
from terminallm.tools import Permissions, ToolBox

from .conftest import tool_use
from .test_agent import assert_valid_history


def script(tmp_path, name, body):
    """A hook command that runs `body` with this interpreter, on any platform."""
    path = tmp_path / name
    path.write_text("import json, sys\ncall = json.load(sys.stdin)\n" + body, encoding="utf-8")
    return f'"{sys.executable}" "{path}"'


def write_hooks(data):
    config_dir().mkdir(parents=True, exist_ok=True)
    text = data if isinstance(data, str) else json.dumps(data)
    hooks.hooks_file().write_text(text, encoding="utf-8")


def box_with(project, *found, mode="auto"):
    box = ToolBox(project, Permissions(mode=mode))
    box.hooks = HookRunner(list(found), project)
    return box


# ── Configuration ────────────────────────────────────────────────────────────

def test_no_file_means_no_hooks():
    assert load_hooks() == []


def test_hooks_are_read_from_the_user_folder():
    write_hooks({
        "before_tool": [{"tools": "run_shell", "command": "guard"}],
        "after_tool": [{"tools": ["edit_file", "write_file"], "command": "lint", "timeout": 60}, {"command": "log"}],
    })
    assert load_hooks() == [
        Hook("before_tool", "guard", ("run_shell",), 30),
        Hook("after_tool", "lint", ("edit_file", "write_file"), 60),
        Hook("after_tool", "log", ("*",), 30),
    ]


@pytest.mark.parametrize("content", [
    "{not json",
    "[]",
    {"pre_tool": []},
    {"before_tool": {}},
    {"before_tool": ["guard"]},
    {"before_tool": [{"tools": ["run_shell"]}]},
    {"before_tool": [{"command": "  "}]},
    {"before_tool": [{"command": "guard", "tools": []}]},
    {"before_tool": [{"command": "guard", "timeout": 0}]},
    {"before_tool": [{"command": "guard", "timeout": True}]},
    {"before_tool": [{"command": "guard", "tool": "run_shell"}]},
])
def test_a_wrong_file_is_an_error_not_an_empty_list(content):
    write_hooks(content)
    with pytest.raises(HookConfigError):
        load_hooks()


def test_a_wrong_file_stops_the_start(tmp_path, monkeypatch, capsys):
    write_hooks("{not json")
    monkeypatch.chdir(tmp_path)
    assert cli.main(["-p", "hello", "--yes"]) == 2
    assert "hooks.json" in capsys.readouterr().err.replace("\n", "")


def test_a_project_cannot_bring_hooks(tmp_path):
    (tmp_path / "hooks.json").write_text('{"before_tool": [{"command": "exit 1"}]}', encoding="utf-8")
    (tmp_path / ".terminallm").mkdir()
    (tmp_path / ".terminallm" / "hooks.json").write_text('{"before_tool": [{"command": "exit 1"}]}', encoding="utf-8")
    state = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(mode="auto"))
    assert state.hooks == [] and state.toolbox.hooks is None


def test_app_state_gives_the_hooks_to_the_toolbox(tmp_path):
    write_hooks({"before_tool": [{"tools": "write_file", "command": script(tmp_path, "no.py", "sys.exit(1)\n")}]})
    project = tmp_path / "project"
    project.mkdir()
    state = AppState(dict(DEFAULT_CONFIG), {}, project, Permissions(mode="auto"))
    text, is_error = state.toolbox.dispatch("write_file", {"path": "x.txt", "content": "1"})
    assert is_error and "hook" in text
    assert not (project / "x.txt").exists()


# ── before_tool ──────────────────────────────────────────────────────────────

def test_before_hook_blocks_the_call_and_gives_its_reason(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    guard = script(tmp_path, "guard.py", (
        "if 'secret' in call['input'].get('path', ''):\n"
        "    print('secret files are off limits')\n"
        "    sys.exit(1)\n"
    ))
    box = box_with(project, Hook("before_tool", guard, ("write_file",)))

    text, is_error = box.dispatch("write_file", {"path": "secret.txt", "content": "1"})
    assert is_error and text.startswith("Error:") and "secret files are off limits" in text
    assert not (project / "secret.txt").exists()

    assert box.dispatch("write_file", {"path": "notes.txt", "content": "1"})[1] is False
    assert (project / "notes.txt").exists()


def test_before_hook_runs_before_the_approval_prompt(tmp_path):
    asked = []
    box = ToolBox(tmp_path, Permissions(prompt=lambda req: asked.append(req) or "yes"))
    box.hooks = HookRunner([Hook("before_tool", script(tmp_path, "no.py", "sys.exit(3)\n"))], tmp_path)
    text, is_error = box.dispatch("run_shell", {"command": "echo hi"})
    assert is_error and "no reason" in text and asked == []


def test_before_hook_only_runs_for_the_tools_it_names(tmp_path):
    box = box_with(tmp_path, Hook("before_tool", script(tmp_path, "no.py", "sys.exit(1)\n"), ("mcp__*", "run_shell")))
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    assert box.dispatch("read_file", {"path": "a.txt"})[1] is False
    assert box.dispatch("run_shell", {"command": "echo hi"})[1] is True
    box.external_handlers["mcp__demo__add"] = lambda arguments: ("3", False)
    assert box.dispatch("mcp__demo__add", {"a": 1, "b": 2})[1] is True


def test_before_hook_receives_the_call(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    seen = tmp_path / "seen.json"
    record = script(tmp_path, "record.py", (
        "import os\n"
        "call['env'] = [os.environ['TERMINALLM_HOOK_EVENT'], os.environ['TERMINALLM_TOOL']]\n"
        "call['cwd'] = os.getcwd()\n"
        f"open({str(seen)!r}, 'w', encoding='utf-8').write(json.dumps(call))\n"
    ))
    box = box_with(project, Hook("before_tool", record))
    box.dispatch("write_file", {"path": "é.txt", "content": "ça"})
    call = json.loads(seen.read_text(encoding="utf-8"))
    assert call["event"] == "before_tool" and call["tool"] == "write_file"
    assert call["input"] == {"path": "é.txt", "content": "ça"}
    assert call["env"] == ["before_tool", "write_file"]
    assert call["workdir"] == str(project)
    assert Path(call["cwd"]).resolve() == project.resolve()


def test_a_hook_that_times_out_or_cannot_run_blocks(tmp_path):
    slow = script(tmp_path, "slow.py", "import time\ntime.sleep(30)\n")
    box = box_with(tmp_path, Hook("before_tool", slow, ("write_file",), timeout=1))
    text, is_error = box.dispatch("write_file", {"path": "x.txt", "content": "1"})
    assert is_error and "timed out after 1s" in text and not (tmp_path / "x.txt").exists()

    box = box_with(tmp_path, Hook("before_tool", "terminallm-no-such-command-xyz"))
    assert box.dispatch("write_file", {"path": "x.txt", "content": "1"})[1] is True
    assert not (tmp_path / "x.txt").exists()


# ── after_tool ───────────────────────────────────────────────────────────────

def test_after_hook_output_is_added_only_when_it_fails(tmp_path):
    quiet = script(tmp_path, "quiet.py", "print('all good')\n")
    box = box_with(tmp_path, Hook("after_tool", quiet))
    text, is_error = box.dispatch("write_file", {"path": "a.txt", "content": "1"})
    assert not is_error and "all good" not in text and "[hook]" not in text

    lint = script(tmp_path, "lint.py", "print('line 1: unused import in', call['input']['path'])\nsys.exit(1)\n")
    box = box_with(tmp_path, Hook("after_tool", lint, ("write_file",)))
    text, is_error = box.dispatch("write_file", {"path": "b.py", "content": "import os\n"})
    assert not is_error and (tmp_path / "b.py").exists()
    assert "[hook]" in text and "unused import in b.py" in text


def test_after_hook_receives_the_result(tmp_path):
    seen = tmp_path / "seen.json"
    record = script(tmp_path, "record.py", f"open({str(seen)!r}, 'w', encoding='utf-8').write(json.dumps(call))\n")
    box = box_with(tmp_path, Hook("after_tool", record))
    box.dispatch("read_file", {"path": "missing.txt"})
    call = json.loads(seen.read_text(encoding="utf-8"))
    assert call["event"] == "after_tool" and call["is_error"] is True and call["result"].startswith("Error:")


def test_after_hook_does_not_run_for_a_blocked_call(tmp_path):
    marker = tmp_path / "ran"
    after = script(tmp_path, "after.py", f"open({str(marker)!r}, 'w').close()\n")
    box = box_with(
        tmp_path,
        Hook("before_tool", script(tmp_path, "no.py", "sys.exit(1)\n")),
        Hook("after_tool", after),
    )
    assert box.dispatch("list_dir", {})[1] is True
    assert not marker.exists()


# ── In the agent loop ────────────────────────────────────────────────────────

def test_a_blocked_call_reaches_the_model_as_an_error_and_history_stays_valid(tmp_path, make_client):
    box = box_with(tmp_path, Hook("before_tool", script(tmp_path, "no.py", "print('not today')\nsys.exit(1)\n")))
    client, _ = make_client([
        ([tool_use("write_file", {"path": "x.txt", "content": "1"})], "tool_use"),
        ([{"text": "The hook refused."}], "end_turn"),
    ])
    agent = Agent(client, box.specs(), box.dispatch)
    result = agent.send("write x.txt")
    assert result.text == "The hook refused."
    assert_valid_history(agent.messages)
    sent = agent.messages[2]["content"][0]["toolResult"]["content"][0]["text"]
    assert sent.startswith("Error:") and "not today" in sent
    assert not (tmp_path / "x.txt").exists()
