import pytest
from botocore.exceptions import ClientError

from ergoterminal.agent import EMPTY_RESPONSE, INTERRUPTED, Agent, AgentEvents

from .conftest import tool_use

SPECS = [{"toolSpec": {"name": "echo", "description": "", "inputSchema": {"json": {"type": "object"}}}}]


def echo(name, tool_input):
    return f"echo:{tool_input.get('v')}", False


def assert_valid_history(messages):
    """Every toolUse is answered by a toolResult in the next message; no empty text."""
    for i, m in enumerate(messages):
        assert m["content"], "empty message"
        for b in m["content"]:
            assert not ("text" in b and not b["text"].strip()), "empty text block"
        ids = [b["toolUse"]["toolUseId"] for b in m["content"] if "toolUse" in b]
        if ids:
            answered = [b["toolResult"]["toolUseId"] for b in messages[i + 1]["content"] if "toolResult" in b]
            assert answered == ids
    for a, b in zip(messages, messages[1:], strict=False):
        assert a["role"] != b["role"], "roles must alternate"


@pytest.mark.parametrize("streaming", [True, False])
def test_tool_round_trip(make_client, streaming):
    client, runtime = make_client([
        ([{"text": "Let me check."}, tool_use("echo", {"v": 1})], "tool_use"),
        ([{"text": "Done."}], "end_turn"),
    ])
    agent = Agent(client, SPECS, echo, streaming=streaming)
    chunks = []

    class Ev(AgentEvents):
        def on_text(self, chunk):
            chunks.append(chunk)

    result = agent.send("go", events=Ev())

    assert result.text == "Let me check.\n\nDone."
    assert "".join(chunks) == "Let me check.Done."
    assert result.model_calls == 2
    assert result.usage == {"inputTokens": 20, "outputTokens": 10}
    assert [m["role"] for m in agent.messages] == ["user", "assistant", "user", "assistant"]
    assert agent.messages[2]["content"][0]["toolResult"]["content"] == [{"text": "echo:1"}]
    assert_valid_history(agent.messages)
    assert "toolConfig" in runtime.requests[0]


def test_tool_history_is_kept_between_user_messages(make_client):
    client, runtime = make_client([
        ([tool_use("echo", {"v": "secret-42"})], "tool_use"),
        ([{"text": "ok"}], "end_turn"),
        ([{"text": "it was secret-42"}], "end_turn"),
    ])
    agent = Agent(client, SPECS, echo)
    agent.send("first")
    agent.send("what did the tool return?")

    sent = runtime.requests[2]["messages"]
    assert len(sent) == 5
    assert sent[2]["content"][0]["toolResult"]["content"][0]["text"] == "echo:secret-42"
    assert_valid_history(agent.messages)


def test_streamed_reasoning_block_is_preserved(make_client):
    reasoning = {"reasoningContent": {"reasoningText": {"text": "hmm", "signature": "sig"}}}
    client, _ = make_client([
        ([reasoning, tool_use("echo", {"v": 1})], "tool_use"),
        ([{"text": "done"}], "end_turn"),
    ])
    agent = Agent(client, SPECS, echo)
    agent.send("go")
    assert agent.messages[1]["content"][0] == reasoning


def test_empty_response_never_stores_an_empty_text_block(make_client):
    client, _ = make_client([([{"text": ""}], "end_turn"), ([{"text": "hello"}], "end_turn")])
    agent = Agent(client, SPECS, echo)
    result = agent.send("hi")

    assert result.text == ""
    assert agent.messages[1]["content"] == [{"text": EMPTY_RESPONSE}]
    agent.send("again")
    assert_valid_history(agent.messages)


def test_interrupt_before_any_response_restores_history(make_client):
    client, _ = make_client([KeyboardInterrupt(), ([{"text": "hello"}], "end_turn")])
    agent = Agent(client, SPECS, echo)
    with pytest.raises(KeyboardInterrupt):
        agent.send("hi")
    assert agent.messages == []

    agent.send("hi again")
    assert_valid_history(agent.messages)


def test_api_error_restores_history(make_client):
    error = ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "Converse")
    client, _ = make_client([([{"text": "one"}], "end_turn"), error])
    agent = Agent(client, SPECS, echo)
    agent.send("a")
    with pytest.raises(ClientError):
        agent.send("b")
    assert len(agent.messages) == 2


def test_interrupt_during_tools_keeps_a_valid_history(make_client):
    client, runtime = make_client([
        ([tool_use("echo", {"v": 1}, "t1"), tool_use("boom", {}, "t2"), tool_use("echo", {"v": 3}, "t3")], "tool_use"),
        ([{"text": "resumed"}], "end_turn"),
    ])

    def dispatch(name, tool_input):
        if name == "boom":
            raise KeyboardInterrupt
        return echo(name, tool_input)

    agent = Agent(client, SPECS, dispatch)
    with pytest.raises(KeyboardInterrupt):
        agent.send("go")

    results = [b["toolResult"]["content"][0]["text"] for b in agent.messages[-1]["content"]]
    assert results == ["echo:1", INTERRUPTED, INTERRUPTED]
    assert_valid_history(agent.messages)

    # The next message is merged into the pending user turn (roles keep alternating).
    agent.send("continue")
    assert_valid_history(agent.messages)
    merged = runtime.requests[1]["messages"][-1]["content"]
    assert "toolResult" in merged[0] and merged[-1] == {"text": "continue"}


def test_interrupt_mid_turn_after_tools_then_retry(make_client):
    client, _ = make_client([
        ([tool_use("echo", {"v": 1})], "tool_use"),
        KeyboardInterrupt(),
        KeyboardInterrupt(),
        ([{"text": "finally"}], "end_turn"),
    ])
    agent = Agent(client, SPECS, echo)
    with pytest.raises(KeyboardInterrupt):
        agent.send("go")
    assert len(agent.messages) == 3
    with pytest.raises(KeyboardInterrupt):
        agent.send("retry")  # fails before any response: merged text is removed again
    assert len(agent.messages[-1]["content"]) == 1
    agent.send("retry")
    assert_valid_history(agent.messages)


def test_turn_limit_is_reported(make_client):
    client, _ = make_client([([tool_use("echo", {"v": i}, f"t{i}")], "tool_use") for i in range(3)])
    agent = Agent(client, SPECS, echo, max_turns=3)
    result = agent.send("loop")
    assert result.hit_turn_limit and result.model_calls == 3
    assert_valid_history(agent.messages)


def test_tool_use_cut_off_by_max_tokens_is_dropped(make_client):
    cut = {"toolUse": {"toolUseId": "t1", "name": "echo", "input": {}, "_raw": '{"v": "unfinis'}}
    client, _ = make_client([([{"text": "Writing"}, cut], "max_tokens")])
    agent = Agent(client, SPECS, echo)
    result = agent.send("go")
    assert result.stop_reason == "max_tokens"
    assert agent.messages[-1]["content"] == [{"text": "Writing"}]


def test_tools_disabled_sends_no_tool_config(make_client):
    client, runtime = make_client([([{"text": "plain"}], "end_turn")])
    agent = Agent(client, SPECS, echo)
    agent.send("hi", use_tools=False)
    assert "toolConfig" not in runtime.requests[0]


def test_cached_tokens_are_counted(make_client):
    client, runtime = make_client([([{"text": "hi"}], "end_turn")])
    runtime.converse = lambda **kw: {
        "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 4, "outputTokens": 2, "cacheReadInputTokens": 1000},
    }
    agent = Agent(client, SPECS, echo, streaming=False)
    result = agent.send("hi")
    assert result.usage == {"inputTokens": 4, "outputTokens": 2, "cacheReadInputTokens": 1000}
    assert agent.total_usage["cacheReadInputTokens"] == 1000
