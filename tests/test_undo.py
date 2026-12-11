"""/undo: putting back the files the model changed, one turn at a time."""
from terminallm import cli
from terminallm.cli import AppState
from terminallm.config import DEFAULT_CONFIG
from terminallm.tools import MAX_UNDO_TURNS, Permissions, ToolBox

from .test_agent import assert_valid_history


def shown(capsys) -> str:
    captured = capsys.readouterr()
    return captured.out + captured.err


def box_in(tmp_path) -> ToolBox:
    (tmp_path / "a.py").write_bytes(b"x = 1\r\ny = 2\r\n")
    return ToolBox(tmp_path, Permissions(mode="auto"))


def test_undo_restores_an_edit_byte_for_byte_and_removes_a_created_file(tmp_path):
    box = box_in(tmp_path)
    box.changes.begin_turn()
    box.dispatch("edit_file", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 5"})
    box.dispatch("edit_file", {"path": "a.py", "old_string": "y = 2", "new_string": "y = 6"})
    box.dispatch("write_file", {"path": "new/b.txt", "content": "hello\n"})

    outcomes = dict(box.changes.undo_last())

    assert outcomes == {"a.py": "restored", "new/b.txt": "removed"}
    assert (tmp_path / "a.py").read_bytes() == b"x = 1\r\ny = 2\r\n"
    assert not (tmp_path / "new" / "b.txt").exists()
    assert box.changes.undo_last() == []


def test_undo_goes_back_one_turn_at_a_time_and_skips_turns_without_changes(tmp_path):
    box = box_in(tmp_path)
    box.changes.begin_turn()
    box.dispatch("write_file", {"path": "a.py", "content": "one\n"})
    box.changes.begin_turn()
    box.dispatch("write_file", {"path": "a.py", "content": "two\n"})
    box.changes.begin_turn()  # a turn that only talked
    box.dispatch("read_file", {"path": "a.py"})
    box.changes.begin_turn()

    assert box.changes.undo_last() == [("a.py", "restored")]
    assert (tmp_path / "a.py").read_text() == "one\n"
    assert box.changes.undo_last() == [("a.py", "restored")]
    assert (tmp_path / "a.py").read_bytes() == b"x = 1\r\ny = 2\r\n"


def test_undo_leaves_alone_a_file_that_changed_again_since(tmp_path):
    box = box_in(tmp_path)
    box.changes.begin_turn()
    box.dispatch("write_file", {"path": "a.py", "content": "model\n"})
    box.dispatch("write_file", {"path": "c.txt", "content": "made\n"})
    (tmp_path / "a.py").write_text("the user typed this\n")
    (tmp_path / "c.txt").unlink()

    assert dict(box.changes.undo_last()) == {"a.py": "skipped", "c.txt": "skipped"}
    assert (tmp_path / "a.py").read_text() == "the user typed this\n"
    assert not (tmp_path / "c.txt").exists()


def test_refused_and_failed_changes_are_not_recorded(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    box = ToolBox(tmp_path, Permissions(mode="deny"))
    box.changes.begin_turn()
    assert box.dispatch("write_file", {"path": "a.py", "content": "no\n"})[1] is True
    assert box.dispatch("edit_file", {"path": "a.py", "old_string": "absent", "new_string": "z"})[1] is True
    assert box.changes.undo_last() == []


def test_only_the_most_recent_turns_are_kept(tmp_path):
    box = box_in(tmp_path)
    for n in range(MAX_UNDO_TURNS + 5):
        box.changes.begin_turn()
        box.dispatch("write_file", {"path": "a.py", "content": f"{n}\n"})
    undone = 0
    while box.changes.undo_last():
        undone += 1
    assert undone == MAX_UNDO_TURNS
    assert (tmp_path / "a.py").read_text() == "4\n"


def test_undo_command_restores_and_tells_the_model_with_the_next_message(make_client, tmp_path, capsys):
    (tmp_path / "a.py").write_text("x = 1\n")
    write = {"toolUse": {"toolUseId": "t1", "name": "write_file", "input": {"path": "a.py", "content": "x = 2\n"}}}
    client, runtime = make_client([
        ([write], "tool_use"),
        ([{"text": "done"}], "end_turn"),
        ([{"text": "understood"}], "end_turn"),
    ])
    state = AppState(dict(DEFAULT_CONFIG, memory_enabled=False), {}, tmp_path, Permissions(mode="auto"))
    state.agent.client = client
    events = cli.PrintEvents()

    assert cli.handle_command("/undo", state, events) is True
    assert "Nothing to undo" in shown(capsys)

    cli.send("set x to 2", state, events)
    assert (tmp_path / "a.py").read_text() == "x = 2\n"

    cli.handle_command("/undo", state, events)
    out = shown(capsys)
    assert (tmp_path / "a.py").read_text() == "x = 1\n"
    assert "restored" in out and "a.py" in out

    cli.send("thanks", state, events)
    sent = runtime.requests[-1]["messages"][-1]["content"][0]["text"]
    assert "the user undid your file changes" in sent and "a.py" in sent and sent.endswith("thanks")
    assert state.undo_note == ""
    assert_valid_history(state.agent.messages)

    cli.handle_command("/undo", state, events)
    assert "Nothing to undo" in shown(capsys)


def test_changes_made_by_a_subagent_are_undone_with_the_turn(tmp_path):
    box = box_in(tmp_path)
    box.subagent_runner = lambda task: box.dispatch("write_file", {"path": "sub.txt", "content": task})[0]
    box.changes.begin_turn()
    box.dispatch("run_subagent", {"task": "write it"})
    assert (tmp_path / "sub.txt").exists()
    assert box.changes.undo_last() == [("sub.txt", "removed")]
