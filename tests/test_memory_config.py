import json
from pathlib import Path

from terminallm import memory, update
from terminallm.bedrock import BedrockClient, clean_content
from terminallm.cli import parse_args
from terminallm.config import DEFAULT_CONFIG, config_dir, config_file, load_config, save_config
from terminallm.skills import SkillRegistry, build_system_prompt

from .conftest import REAL_AWS_SESSION, REAL_FETCH_PYPI, RUN_HOME


def test_the_settings_folder_of_a_test_is_never_the_real_one(monkeypatch, tmp_path):
    """Not even after monkeypatch.undo(), which undoes whatever a fixture set with it,
    nor when a test takes the variable away: the home folder is one made for the run."""
    assert config_dir() == tmp_path / "tllm-home"
    monkeypatch.undo()
    assert config_dir() == tmp_path / "tllm-home"
    assert memory.memory_dir() == tmp_path / "tllm-home" / "memory"
    assert update.fetch_pypi is not REAL_FETCH_PYPI  # the guard on pypi.org is still in place too,
    assert BedrockClient._get_session is not REAL_AWS_SESSION  # and the one on the AWS session
    monkeypatch.delenv("TERMINALLM_HOME")
    assert Path.home() == Path(RUN_HOME) and config_dir() == Path(RUN_HOME) / ".terminallm"


def _messages():
    return [
        {"role": "user", "content": [{"text": "fix the bug in app.py"}]},
        {"role": "assistant", "content": [
            {"text": "Reading."},
            {"toolUse": {"toolUseId": "t1", "name": "read_file", "input": {"path": "app.py"}}},
        ]},
        {"role": "user", "content": [
            {"toolResult": {"toolUseId": "t1", "content": [{"text": "API_KEY=do-not-store"}]}},
        ]},
        {"role": "assistant", "content": [{"text": "Fixed."}]},
    ]


def test_transcript_leaves_tool_results_out():
    t = memory.transcript(_messages())
    assert [m["role"] for m in t] == ["user", "assistant", "assistant"]
    assert "[tool: read_file app.py]" in t[1]["content"]
    assert "do-not-store" not in json.dumps(t)


def test_memory_is_scoped_to_the_project():
    for project, summary in [("/work/a", "Worked on project A."), ("/work/b", "Worked on project B.")]:
        session = memory.new_session(project)
        memory.add_long_term_entry(summary, project)
        memory.close_session(session, _messages(), summary)

    ctx_a = memory.build_memory_context("/work/a")
    assert "project A" in ctx_a and "project B" not in ctx_a
    assert memory.build_memory_context("/work/other") == ""
    assert len(memory.format_history_display("/work/a")) == 1

    assert memory.clear_long_term("/work/a") == 1
    assert memory.build_memory_context("/work/a") == ""
    assert "project B" in memory.build_memory_context("/work/b")
    assert memory.clear_long_term(None) == 1


def test_session_without_summary_shows_first_request():
    session = memory.new_session("/work/a")
    memory.close_session(session, _messages())
    assert "fix the bug in app.py" in memory.build_memory_context("/work/a")


def test_config_roundtrip_and_unknown_keys():
    assert load_config() == DEFAULT_CONFIG
    cfg = dict(DEFAULT_CONFIG, model_id="some.model", profile="dev")
    save_config(cfg)
    stored = json.loads(config_file().read_text())
    assert stored["model_id"] == "some.model"
    assert not any("secret" in k or "key" in k for k in stored)

    config_file().write_text(json.dumps({"model_id": "m", "aws_secret_access_key": "x"}))
    loaded = load_config()
    assert loaded["model_id"] == "m" and "aws_secret_access_key" not in loaded

    config_file().write_text("{not json")
    assert load_config() == DEFAULT_CONFIG

    config_file().write_bytes(b"\xff\xfe" + '{"model_id": "m"}'.encode("utf-16-le"))  # saved as UTF-16
    assert load_config() == DEFAULT_CONFIG


def test_cli_arguments():
    args = parse_args(["-p", "hello", "--model", "m", "--profile", "dev", "--region", "eu-west-1", "--no-tools"])
    assert (args.prompt, args.model, args.profile, args.region, args.no_tools, args.yes) == (
        "hello", "m", "dev", "eu-west-1", True, False)
    assert parse_args([]).prompt is None


def test_request_shape_and_clean_content():
    client = BedrockClient({"model_id": "m", "max_tokens": 123})
    req = client.build_request([{"role": "user", "content": [{"text": "hi"}]}], "sys", [{"toolSpec": {}}])
    assert req["modelId"] == "m" and req["inferenceConfig"] == {"maxTokens": 123}
    assert req["system"] == [{"text": "sys"}] and req["toolConfig"] == {"tools": [{"toolSpec": {}}]}
    assert "system" not in client.build_request([], "") and "toolConfig" not in client.build_request([], "")
    assert clean_content([{"text": ""}, {"text": " \n"}, {"text": "a"}, {"toolUse": {}}]) == [
        {"text": "a"}, {"toolUse": {}}]


def test_system_prompt_assembly(tmp_path):
    review = SkillRegistry().get("review")
    prompt = build_system_prompt(review, "MEMORY-BLOCK", "", workdir=tmp_path, tools_enabled=True)
    assert str(tmp_path) in prompt and "MEMORY-BLOCK" in prompt and "edit_file" in prompt
    assert "senior engineer doing a code review" in prompt
    plain = build_system_prompt(workdir=tmp_path, tools_enabled=False)
    assert "edit_file" not in plain
