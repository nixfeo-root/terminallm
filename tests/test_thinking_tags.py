"""`<thinking>` blocks some models write at the start of an answer are not shown."""
import json

from terminallm import cli
from terminallm.bedrock import visible_text
from terminallm.config import DEFAULT_CONFIG

from .conftest import tool_use
from .test_agent import assert_valid_history


def test_leading_blocks_are_removed():
    assert visible_text("<thinking>I should read it.</thinking>\n\nThe answer is 7.") == "The answer is 7."
    assert visible_text("\n<thinking>a</thinking> <thinking>b\nc</thinking>\nDone.") == "Done."
    assert visible_text("<thinking>only a plan</thinking>") == ""


def test_text_without_a_leading_block_is_untouched():
    for text in (
        "Plain answer.",
        "  indented answer\n",
        "Use a `<thinking>` tag like <thinking>this</thinking>.",
        "```xml\n<thinking>kept</thinking>\n```",
        "<thinking>never closed, so it is shown",
    ):
        assert visible_text(text) == text


def test_a_block_still_being_written_is_hidden_while_streaming():
    assert visible_text("<thin", streaming=True) == ""
    assert visible_text("<thinking>half a thou", streaming=True) == ""
    assert visible_text("<thinking>a</thinking>\n<thinking>second", streaming=True) == ""
    assert visible_text("<thinking>a</thinking>\nThe ans", streaming=True) == "The ans"
    assert visible_text("<this is not the tag", streaming=True) == "<this is not the tag"
    assert visible_text("Hello", streaming=True) == "Hello"


def run_print(make_client, tmp_path, monkeypatch, script, as_json):
    monkeypatch.chdir(tmp_path)
    client, _ = make_client(script)
    settings = dict(DEFAULT_CONFIG, model_id="test.model", memory_enabled=False)
    return cli.run_print("hello", settings, {}, False, False, as_json=as_json, client=client)


SCRIPT = [
    ([{"text": "<thinking>I need the file.</thinking>"}, tool_use("read_file", {"path": "a.txt"})], "tool_use"),
    ([{"text": "<thinking>It says 7.</thinking>\n\nThe file says 7."}], "end_turn"),
]


def test_print_mode_shows_the_answer_only(make_client, tmp_path, monkeypatch, capsys):
    (tmp_path / "a.txt").write_text("7\n")
    assert run_print(make_client, tmp_path, monkeypatch, SCRIPT, as_json=False) == 0
    assert capsys.readouterr().out == "The file says 7.\n"


def test_json_result_has_the_answer_only(make_client, tmp_path, monkeypatch, capsys):
    (tmp_path / "a.txt").write_text("7\n")
    assert run_print(make_client, tmp_path, monkeypatch, SCRIPT, as_json=True) == 0
    assert json.loads(capsys.readouterr().out)["result"] == "The file says 7."


def test_history_keeps_what_the_model_wrote(make_client):
    from terminallm.agent import Agent

    specs = [{"toolSpec": {"name": "read_file", "description": "", "inputSchema": {"json": {"type": "object"}}}}]
    client, _ = make_client(SCRIPT)
    agent = Agent(client, specs, lambda name, tool_input: ("7", False))
    result = agent.send("hello")

    assert result.text == "The file says 7."
    assert agent.messages[1]["content"][0]["text"] == "<thinking>I need the file.</thinking>"
    assert agent.messages[-1]["content"][0]["text"].startswith("<thinking>It says 7.</thinking>")
    assert_valid_history(agent.messages)
