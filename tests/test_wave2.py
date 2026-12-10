"""Skills in files, project instructions, compaction, resume, model listing."""

import json
import os
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from terminallm import memory
from terminallm.agent import COMPACT_PREFIX, Agent, render_conversation
from terminallm.bedrock import BedrockClient
from terminallm.cli import AppState, parse_args
from terminallm.config import DEFAULT_CONFIG, config_dir
from terminallm.skills import (
    SkillRegistry, build_system_prompt, load_instructions, parse_skill_text,
)
from terminallm.tools import Permissions, ToolBox

from .conftest import FakeRuntime, tool_use
from .test_agent import SPECS, assert_valid_history, echo


def write_skill(root: Path, name: str, text: str) -> None:
    (root / name).mkdir(parents=True, exist_ok=True)
    (root / name / "SKILL.md").write_text(text, encoding="utf-8")


# ── Skills ───────────────────────────────────────────────────────────────────

def test_builtin_skills_are_packaged_as_files():
    names = SkillRegistry().names()
    assert {"code", "review", "explain", "shell", "architect", "debug"} <= set(names)
    review = SkillRegistry().get("review")
    assert review.source == "builtin" and "code review" in review.system_prompt
    assert review.description == "Code review: quality, security, performance"


def test_parse_skill_text():
    s = parse_skill_text("---\nname: Rel-Notes\ndescription: Write: notes\nicon: 📝\n---\n\nDo the thing.\n", "x")
    assert (s.name, s.description, s.icon, s.system_prompt) == ("rel-notes", "Write: notes", "📝", "Do the thing.")
    plain = parse_skill_text("# Deploy checklist\nStep one.", "deploy")
    assert plain.name == "deploy" and plain.description == "Deploy checklist"
    assert parse_skill_text("---\nname: x\n---\n", "x") is None          # no body
    assert parse_skill_text("body", "Bad Name!") is None               # unusable name


def test_project_skill_overrides_user_and_builtin(tmp_path):
    write_skill(config_dir() / "skills", "review", "---\ndescription: user review\n---\nUSER BODY")
    write_skill(config_dir() / "skills", "mine", "---\ndescription: my skill\n---\nMINE BODY")
    assert SkillRegistry(tmp_path).get("review").source == "user"

    write_skill(tmp_path / ".terminallm" / "skills", "review", "---\ndescription: project review\n---\nPROJECT BODY")
    reg = SkillRegistry(tmp_path)
    assert reg.get("review").system_prompt == "PROJECT BODY" and reg.get("review").source == "project"
    assert reg.get("mine").source == "user" and reg.get("code").source == "builtin"
    assert "- mine: my skill" in reg.index() and "PROJECT BODY" not in reg.index()


def test_load_skill_tool_and_specs(tmp_path):
    write_skill(tmp_path / ".terminallm" / "skills", "deploy", "---\ndescription: deploy it\n---\nRun the checklist.")
    box = ToolBox(tmp_path, Permissions(mode="deny"), skills=SkillRegistry(tmp_path))
    assert "load_skill" in [s["toolSpec"]["name"] for s in box.specs()]
    text, is_error = box.dispatch("load_skill", {"name": "deploy"})
    assert not is_error and "Run the checklist." in text
    text, is_error = box.dispatch("load_skill", {"name": "nope"})
    assert is_error and "deploy" in text

    bare = ToolBox(tmp_path, Permissions(mode="deny"))
    assert "load_skill" not in [s["toolSpec"]["name"] for s in bare.specs()]
    assert bare.dispatch("load_skill", {"name": "deploy"})[1] is True


def test_system_prompt_lists_skills_without_their_bodies(tmp_path):
    write_skill(tmp_path / ".terminallm" / "skills", "deploy", "---\ndescription: deploy it\n---\nSECRET-BODY")
    reg = SkillRegistry(tmp_path)
    prompt = build_system_prompt(workdir=tmp_path, tools_enabled=True, skills_index=reg.index())
    assert "- deploy: deploy it" in prompt and "load_skill" in prompt and "SECRET-BODY" not in prompt
    pinned = build_system_prompt(reg.get("deploy"), workdir=tmp_path, tools_enabled=True)
    assert "SECRET-BODY" in pinned
    assert "deploy it" not in build_system_prompt(workdir=tmp_path, tools_enabled=False, skills_index=reg.index())


# ── Instructions ─────────────────────────────────────────────────────────────

def test_instructions_user_then_project_and_own_file_wins(tmp_path):
    assert load_instructions(tmp_path) == []
    (tmp_path / "AGENTS.md").write_text("Use tabs.")
    assert load_instructions(tmp_path) == [("project instructions (AGENTS.md)", "Use tabs.")]

    (tmp_path / "TERMINALLM.md").write_text("Use spaces.")
    config_dir().mkdir(parents=True, exist_ok=True)
    (config_dir() / "TERMINALLM.md").write_text("Answer briefly.")
    found = load_instructions(tmp_path)
    assert [text for _, text in found] == ["Answer briefly.", "Use spaces."]

    prompt = build_system_prompt(workdir=tmp_path, instructions=found)
    assert "Use spaces." in prompt and "Answer briefly." in prompt and "Use tabs." not in prompt


# ── Compaction ───────────────────────────────────────────────────────────────

def test_compact_replaces_history_and_conversation_continues(make_client):
    client, runtime = make_client([
        ([tool_use("echo", {"v": "big"})], "tool_use"),
        ([{"text": "done"}], "end_turn"),
        ([{"text": "SUMMARY: user asked X, tool returned echo:big"}], "end_turn"),
        ([{"text": "continuing"}], "end_turn"),
    ])
    agent = Agent(client, SPECS, echo)
    agent.send("do X")
    assert agent.context_tokens == 15

    assert agent.compact(focus="the tool output") is True
    request = runtime.requests[2]
    sent = request["messages"][0]["content"][0]["text"]
    assert "USER: do X" in sent and "TOOL RESULT: echo:big" in sent and "the tool output" in sent
    assert "toolConfig" not in request
    assert len(agent.messages) == 1 and agent.messages[0]["content"][0]["text"].startswith(COMPACT_PREFIX)
    assert agent.context_tokens == 0

    agent.send("next")
    assert_valid_history(agent.messages)
    merged = runtime.requests[3]["messages"]
    assert len(merged) == 1 and merged[0]["content"][-1] == {"text": "next"}


def test_compact_does_nothing_on_a_short_or_failed_summary(make_client):
    client, _ = make_client([([{"text": "hi"}], "end_turn"), ([{"text": ""}], "end_turn")])
    agent = Agent(client, SPECS, echo)
    assert agent.compact() is False
    agent.send("hello")
    before = list(agent.messages)
    assert agent.compact() is False and agent.messages == before


def test_render_conversation_clips_long_results_and_keeps_the_end():
    messages = [
        {"role": "user", "content": [{"text": "START"}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "t", "content": [{"text": "x" * 10_000}]}}]},
        {"role": "assistant", "content": [{"text": "END"}]},
    ]
    out = render_conversation(messages, per_block=100)
    assert "8000 more characters" not in out and "9900 more characters" in out and len(out) < 400
    short = render_conversation(messages, per_block=100, total=50)
    assert short.startswith("[earlier part omitted]") and short.endswith("END")


def test_auto_compaction_before_a_turn(make_client, tmp_path, monkeypatch):
    client, runtime = make_client([([{"text": "the summary"}], "end_turn"), ([{"text": "ok"}], "end_turn")])
    from terminallm import cli

    state = AppState(dict(DEFAULT_CONFIG, compact_threshold=100), {}, tmp_path, Permissions(mode="deny"))
    state.agent.client = state.client = client
    state.agent.messages = [
        {"role": "user", "content": [{"text": "a"}]},
        {"role": "assistant", "content": [{"text": "b"}]},
    ]
    state.agent.context_tokens = 500
    result = cli.send("go on", state, cli.PrintEvents())
    assert result is not None and len(runtime.requests) == 2
    assert state.agent.messages[0]["content"][0]["text"].startswith(COMPACT_PREFIX)
    assert memory.load_resume(str(tmp_path.resolve())) == state.agent.messages


# ── Resume ───────────────────────────────────────────────────────────────────

def test_resume_roundtrip_keeps_tool_results_and_bytes():
    messages = [
        {"role": "user", "content": [{"text": "hi"}]},
        {"role": "assistant", "content": [
            {"reasoningContent": {"redactedContent": b"\x00\x01binary"}},
            {"toolUse": {"toolUseId": "t1", "name": "read_file", "input": {"path": "a"}}},
        ]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "content": [{"text": "file body"}]}}]},
    ]
    memory.save_resume("/work/a", messages)
    assert memory.load_resume("/work/a") == messages
    assert memory.load_resume("/work/b") == []

    path = memory._resume_file("/work/a")
    if os.name == "posix":  # Windows has no owner-only mode bits; the user profile's ACL applies
        assert oct(path.stat().st_mode & 0o777) == "0o600"
    memory.save_resume("/work/a", [])
    assert not path.exists() and memory.load_resume("/work/a") == []


def test_resume_ignores_a_damaged_file():
    path = memory._resume_file("/work/a")
    path.parent.mkdir(parents=True)
    for bad in ["{not json", json.dumps({"workdir": "/work/a", "messages": [{"role": "system", "content": []}]}),
                json.dumps({"workdir": "/elsewhere", "messages": [{"role": "user", "content": [{"text": "x"}]}]})]:
        path.write_text(bad)
        assert memory.load_resume("/work/a") == []


def test_continue_flag_restores_the_conversation(make_client, tmp_path):
    from terminallm import cli

    client, runtime = make_client([([{"text": "first answer"}], "end_turn"), ([{"text": "second"}], "end_turn")])
    first = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(mode="deny"))
    first.agent.client = client
    cli.send("first question", first, cli.PrintEvents())

    assert parse_args(["-c"]).resume is True and parse_args([]).resume is False
    fresh = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(mode="deny"))
    assert fresh.agent.messages == []
    again = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(mode="deny"), resume=True)
    assert again.resumed == 2
    again.agent.client = client
    cli.send("second question", again, cli.PrintEvents())
    assert [m["content"][0]["text"] for m in runtime.requests[1]["messages"]] == [
        "first question", "first answer", "second question"]


def test_memory_disabled_writes_nothing(make_client, tmp_path):
    from terminallm import cli

    client, _ = make_client([([{"text": "x"}], "end_turn")])
    state = AppState(dict(DEFAULT_CONFIG, memory_enabled=False), {}, tmp_path, Permissions(mode="deny"))
    state.agent.client = client
    cli.send("q", state, cli.PrintEvents())
    assert state.save_session(summarize=True) is None
    assert not (config_dir() / "memory").exists()


# ── Prompt caching and model listing ─────────────────────────────────────────

def test_cache_points_only_when_enabled():
    msgs = [{"role": "user", "content": [{"text": "hi"}]}]
    off = BedrockClient({"model_id": "m"}).build_request(msgs, "sys", [{"toolSpec": {}}])
    assert "cachePoint" not in json.dumps(off)
    on = BedrockClient({"model_id": "m", "prompt_caching": True}).build_request(msgs, "sys", [{"toolSpec": {}}])
    assert on["system"][-1] == {"cachePoint": {"type": "default"}}
    assert on["toolConfig"]["tools"] == [{"toolSpec": {}}, {"cachePoint": {"type": "default"}}]


def test_cache_points_are_dropped_when_the_model_rejects_them():
    def rejection(message):
        return ClientError({"Error": {"Code": "ValidationException", "Message": message}}, "ConverseStream")

    no_cache = rejection("This model doesn't support the cachePoint field. Remove cachePoint and try again.")
    runtime = FakeRuntime([no_cache, ([{"text": "hello"}], "end_turn"), ([{"text": "again"}], "end_turn")])
    client = BedrockClient({"model_id": "m", "prompt_caching": True}, client=runtime)
    msgs = [{"role": "user", "content": [{"text": "hi"}]}]

    assert client.converse_stream(msgs, "sys", [{"toolSpec": {}}]).text == "hello"
    assert "cachePoint" in json.dumps(runtime.requests[0]["system"])
    assert "cachePoint" not in json.dumps({k: v for k, v in runtime.requests[1].items() if k != "messages"})
    assert client.prompt_caching is False
    assert len(client.notices) == 1 and "prompt_caching" in client.notices[0]

    # Later calls no longer try, and say nothing more.
    assert client.converse(msgs, "sys").text == "again"
    assert len(runtime.requests) == 3 and len(client.notices) == 1

    # Any other rejection is not retried.
    other = FakeRuntime([rejection("The model returned the following errors: too many tokens")])
    strict = BedrockClient({"model_id": "m", "prompt_caching": True}, client=other)
    with pytest.raises(ClientError):
        strict.converse(msgs, "sys")
    assert len(other.requests) == 1 and strict.prompt_caching is True


def test_list_models_merges_models_and_profiles():
    class Control:
        def list_foundation_models(self, **kw):
            assert kw == {"byOutputModality": "TEXT"}
            return {"modelSummaries": [
                {"modelId": "b.model", "modelName": "B", "providerName": "P", "inferenceTypesSupported": ["ON_DEMAND"]},
                {"modelId": "old.model", "modelLifecycle": {"status": "LEGACY"}},
                {"modelId": "c.model", "inferenceTypesSupported": ["INFERENCE_PROFILE"]},
            ]}

        def list_inference_profiles(self, **kw):
            if "nextToken" not in kw:
                return {"inferenceProfileSummaries": [{"inferenceProfileId": "us.b.model", "status": "ACTIVE"}],
                        "nextToken": "n"}
            return {"inferenceProfileSummaries": [{"inferenceProfileId": "a.profile"}]}

    models = BedrockClient({"model_id": "m"}, control_client=Control()).list_models()
    assert [(m["id"], m["kind"]) for m in models] == [
        ("a.profile", "inference profile"), ("b.model", "on-demand"),
        ("c.model", "profile only"), ("us.b.model", "inference profile")]
