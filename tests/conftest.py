import pytest

from terminallm.bedrock import BedrockClient


DEFAULT_USAGE = {"inputTokens": 10, "outputTokens": 5}


class FakeRuntime:
    """Stands in for the boto3 bedrock-runtime client. No network.

    `script` is a list of responses, consumed one per model call. Each item is
    either (content_blocks, stop_reason), optionally followed by the usage to
    report, or an exception instance to raise.
    """

    def __init__(self, script):
        self.script = list(script)
        self.requests = []

    def _next(self, kwargs):
        # Snapshot the messages: the agent mutates its list afterwards.
        self.requests.append({**kwargs, "messages": [dict(m) for m in kwargs["messages"]]})
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        content, stop_reason, *usage = item
        return content, stop_reason, (usage[0] if usage else dict(DEFAULT_USAGE))

    def converse(self, **kwargs):
        content, stop_reason, usage = self._next(kwargs)
        return {
            "output": {"message": {"role": "assistant", "content": content}},
            "stopReason": stop_reason,
            "usage": usage,
        }

    def converse_stream(self, **kwargs):
        content, stop_reason, usage = self._next(kwargs)
        return {"stream": list(_events(content, stop_reason, usage))}


def _events(content, stop_reason, usage):
    import json

    yield {"messageStart": {"role": "assistant"}}
    for i, block in enumerate(content):
        if "text" in block:
            text = block["text"]
            half = len(text) // 2
            for piece in (text[:half], text[half:]):
                yield {"contentBlockDelta": {"contentBlockIndex": i, "delta": {"text": piece}}}
        elif "toolUse" in block:
            tu = block["toolUse"]
            yield {"contentBlockStart": {"contentBlockIndex": i, "start": {
                "toolUse": {"toolUseId": tu["toolUseId"], "name": tu["name"]}}}}
            raw = tu.get("_raw", json.dumps(tu["input"]))
            half = len(raw) // 2
            for piece in (raw[:half], raw[half:]):
                yield {"contentBlockDelta": {"contentBlockIndex": i, "delta": {"toolUse": {"input": piece}}}}
        elif "reasoningContent" in block:
            r = block["reasoningContent"]["reasoningText"]
            yield {"contentBlockDelta": {"contentBlockIndex": i, "delta": {"reasoningContent": {"text": r["text"]}}}}
            yield {"contentBlockDelta": {"contentBlockIndex": i, "delta": {
                "reasoningContent": {"signature": r["signature"]}}}}
        yield {"contentBlockStop": {"contentBlockIndex": i}}
    yield {"messageStop": {"stopReason": stop_reason}}
    yield {"metadata": {"usage": usage}}


def tool_use(name, tool_input, tool_id="t1"):
    return {"toolUse": {"toolUseId": tool_id, "name": name, "input": tool_input}}


@pytest.fixture
def make_client():
    def _make(script):
        runtime = FakeRuntime(script)
        return BedrockClient({"model_id": "test.model"}, client=runtime), runtime

    return _make


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Never touch the real ~/.terminallm."""
    monkeypatch.setenv("TERMINALLM_HOME", str(tmp_path / "tllm-home"))


@pytest.fixture(autouse=True)
def pypi_is_never_asked(monkeypatch):
    """No test reaches pypi.org: `terminallm update` is the only thing that may ask
    it, and its tests give their own opener or their own answer. A request made
    anywhere else, even one whose failure is swallowed, fails the test."""
    from terminallm import update

    real, asked = update.fetch_pypi, []

    def fetch_pypi(opener=None):
        if opener is None:
            asked.append("pypi.org")
            raise AssertionError("a test asked pypi.org")
        return real(opener)

    monkeypatch.setattr(update, "fetch_pypi", fetch_pypi)
    yield asked
    assert asked == [], "pypi.org was asked during this test"
