"""--print --json: one JSON object on stdout, whatever happened."""
import json

from botocore.exceptions import ClientError

from terminallm import cli
from terminallm.config import DEFAULT_CONFIG

from .conftest import tool_use


def run(make_client, tmp_path, monkeypatch, capsys, script, cfg=None, prompt="hello", yes=False):
    monkeypatch.chdir(tmp_path)
    client, runtime = make_client(script)
    settings = dict(DEFAULT_CONFIG, model_id="test.model", memory_enabled=False, **(cfg or {}))
    code = cli.run_print(prompt, settings, {}, yes, False, as_json=True, client=client)
    out = capsys.readouterr().out
    return code, json.loads(out), out


def test_answer_usage_and_tools_are_reported(make_client, tmp_path, monkeypatch, capsys):
    (tmp_path / "a.txt").write_text("content\n")
    script = [
        ([{"text": "Looking."}, tool_use("read_file", {"path": "a.txt"})], "tool_use"),
        ([tool_use("read_file", {"path": "missing.txt"}, "t2")], "tool_use"),
        ([{"text": "It says content."}], "end_turn",
         {"inputTokens": 100, "outputTokens": 7, "cacheReadInputTokens": 40}),
    ]
    code, report, out = run(make_client, tmp_path, monkeypatch, capsys, script)

    assert code == 0
    assert out.count("\n") == 1  # one line, nothing else on stdout
    assert report == {
        "ok": True,
        "result": "Looking.\n\nIt says content.",
        "error": None,
        "model": "test.model",
        "stop_reason": "end_turn",
        "model_calls": 3,
        "usage": {"input_tokens": 120, "output_tokens": 17, "cache_read_tokens": 40, "cache_write_tokens": 0},
        "cost_usd": None,
        "tools": [{"name": "read_file", "error": False}, {"name": "read_file", "error": True}],
    }


def test_cost_is_filled_when_the_model_has_a_price(make_client, tmp_path, monkeypatch, capsys):
    script = [([{"text": "hi"}], "end_turn", {"inputTokens": 1_000_000, "outputTokens": 100_000})]
    prices = {"prices": {"test.model": {"input": 3, "output": 15}}, "compact_threshold": 0}
    _, report, _ = run(make_client, tmp_path, monkeypatch, capsys, script, prices)
    assert report["cost_usd"] == 4.5


def test_a_failed_request_gives_ok_false_with_the_reason(make_client, tmp_path, monkeypatch, capsys):
    denied = ClientError({"Error": {"Code": "ResourceNotFoundException", "Message": "nope"}}, "Converse")
    code, report, _ = run(make_client, tmp_path, monkeypatch, capsys, [denied])

    assert code == 1
    assert report["ok"] is False and report["result"] == ""
    assert "was not found" in report["error"]
    assert report["model"] == "test.model" and report["tools"] == []


def test_stopping_at_the_step_limit_is_not_ok(make_client, tmp_path, monkeypatch, capsys):
    script = [([tool_use("list_dir", {})], "tool_use")]
    code, report, _ = run(make_client, tmp_path, monkeypatch, capsys, script, {"max_turns": 1})

    assert code == 1 and report["ok"] is False
    assert "max_turns" in report["error"]


def test_refused_change_without_yes_is_reported_as_a_tool_error(make_client, tmp_path, monkeypatch, capsys):
    script = [
        ([tool_use("write_file", {"path": "x.txt", "content": "x"})], "tool_use"),
        ([{"text": "I was not allowed."}], "end_turn"),
    ]
    code, report, _ = run(make_client, tmp_path, monkeypatch, capsys, script)

    assert code == 0 and report["ok"] is True
    assert report["tools"] == [{"name": "write_file", "error": True}]
    assert not (tmp_path / "x.txt").exists()


def test_empty_prompt_and_json_without_print(make_client, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.run_print("  ", dict(DEFAULT_CONFIG), {}, False, False, as_json=True) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False and report["error"] == "Empty prompt."

    assert cli.main(["--json"]) == 2
    captured = capsys.readouterr()
    assert "--json goes with --print" in captured.out + captured.err


def test_plain_print_mode_is_unchanged(make_client, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    client, _ = make_client([([{"text": "plain answer"}], "end_turn")])
    cfg = dict(DEFAULT_CONFIG, memory_enabled=False)
    assert cli.run_print("hello", cfg, {}, False, False, client=client) == 0
    assert capsys.readouterr().out == "plain answer\n"
