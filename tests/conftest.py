import atexit
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager

import pytest

# From the moment this file is loaded, the settings folder is one made for the
# run, and so is the home folder itself: a test that removes TERMINALLM_HOME, or
# sets it to "~/...", ends up under that folder too, not in the real ~/.terminallm.
# This comes before the imports below: botocore works out its own folders (~/.aws)
# when it is imported. Two things it cannot cover, which a test must not do:
# removing HOME itself, and naming a folder as "~<login>/...".
# The isolated_home fixture then gives each test a settings folder of its own.
RUN_HOME = tempfile.mkdtemp(prefix="terminallm-tests-")
os.environ["TERMINALLM_HOME"] = os.environ["HOME"] = os.environ["USERPROFILE"] = RUN_HOME
atexit.register(shutil.rmtree, RUN_HOME, ignore_errors=True)
# The same for the AWS side of the developer's environment: the tool lists the profiles of the
# AWS files, and takes a Bedrock API key for credentials. The files are those of the run's home
# (none), whatever the environment names; no profile and no key come from the environment.
os.environ["AWS_CONFIG_FILE"] = os.path.join(RUN_HOME, ".aws", "config")
os.environ["AWS_SHARED_CREDENTIALS_FILE"] = os.path.join(RUN_HOME, ".aws", "credentials")
for _variable in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_BEARER_TOKEN_BEDROCK"):
    os.environ.pop(_variable, None)

from terminallm import ui, update  # noqa: E402
from terminallm.bedrock import BedrockClient  # noqa: E402

REAL_FETCH_PYPI = update.fetch_pypi
REAL_AWS_SESSION = BedrockClient._get_session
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
def isolated_home(tmp_path):
    """Never touch the real ~/.terminallm.

    The variable is set here directly, not with monkeypatch: a test that calls
    monkeypatch.undo() would otherwise undo it for the rest of its run. What is
    set when this file is loaded is the net under it."""
    home, before = str(tmp_path / "tllm-home"), os.environ["TERMINALLM_HOME"]
    os.environ["TERMINALLM_HOME"] = home
    yield
    used = os.environ.get("TERMINALLM_HOME")
    os.environ["TERMINALLM_HOME"] = before
    assert used == home, "a test changed TERMINALLM_HOME: it may have used another settings folder"


class NotATerminal:
    """The developer's terminal as a test sees it. It can still be read, which a
    debugger needs; it does not say it is a terminal, so the tool leaves the keys
    typed there, and its modes, alone."""

    def __init__(self, stream):
        self._stream = stream

    def isatty(self) -> bool:
        return False

    def __getattr__(self, name):
        return getattr(self._stream, name)


@pytest.fixture(autouse=True)
def an_ordinary_terminal():
    """The terminal the suite is started from must not decide what the tool does: where TERM
    says "dumb", the input line is a plain prompt and nothing typed ahead is kept for it.
    Set directly, as the settings folder is, and for the same reason."""
    before = os.environ.get("TERM")
    os.environ["TERM"] = "xterm-256color"
    yield
    if before is None:
        os.environ.pop("TERM", None)
    else:
        os.environ["TERM"] = before


@contextmanager
def an_input_line_without_a_keyboard():
    """A prompt_toolkit session of its own, with an input that reads nothing and an output that
    writes nothing. The keys left in that input's store go with it."""
    from prompt_toolkit.application.current import create_app_session
    from prompt_toolkit.input import DummyInput
    from prompt_toolkit.input.typeahead import clear_typeahead
    from prompt_toolkit.output import DummyOutput

    with create_app_session(input=DummyInput(), output=DummyOutput()) as session:
        try:
            yield session
        finally:
            clear_typeahead(session.input)


@pytest.fixture(autouse=True)
def the_input_line_has_no_keyboard_of_the_machine():
    """prompt_toolkit makes, the first time it is asked, an input for the terminal or the console
    of the machine, and keeps it for the whole run. A test gets one that reads nothing, so that
    what it does with the input line's own store never reaches a real console."""
    with an_input_line_without_a_keyboard():
        yield


@pytest.fixture(autouse=True)
def nothing_typed_ahead_is_left_by_another_test():
    """What one test left waiting for the input line is not there for the next one."""
    ui.typed_ahead.forget()
    yield
    ui.typed_ahead.forget()


@pytest.fixture(autouse=True)
def the_real_keyboard_is_never_taken():
    """With `pytest -s` the input is the developer's own terminal: no test may take
    what is typed there, or change its modes. A test that needs a terminal makes one.
    Put in place directly, for the reason given in isolated_home."""
    before = sys.stdin
    try:
        a_terminal = before.isatty()
    except (AttributeError, ValueError):
        a_terminal = False
    if a_terminal:
        sys.stdin = NotATerminal(before)
    yield
    sys.stdin = before


@pytest.fixture(autouse=True)
def pypi_is_never_asked():
    """No test reaches pypi.org: `terminallm update` is the only thing that may ask
    it, and its tests give their own opener or their own answer. A request made
    anywhere else, even one whose failure is swallowed, fails the test.
    Put in place directly, for the reason given in isolated_home."""
    asked = []

    def fetch_pypi(opener=None):
        if opener is None:
            asked.append("pypi.org")
            raise AssertionError("a test asked pypi.org")
        return REAL_FETCH_PYPI(opener)

    update.fetch_pypi = fetch_pypi
    yield asked
    update.fetch_pypi = REAL_FETCH_PYPI
    assert asked == [], "pypi.org was asked during this test"


@pytest.fixture(autouse=True)
def aws_is_never_asked():
    """No client of a test builds the real AWS session: the clients of the tests are
    given a fake runtime (make_client). A test that reaches it fails, even when the
    code under test swallows the failure, and nothing is sent. Put in place directly,
    for the reason given in isolated_home. One test of test_aws_identity.py puts the
    real one back on purpose, and a few others there make a session of the AWS
    library themselves: each with AWS files of its own, which hold nothing the
    library can use (no such profile, a profile it cannot use, a file it cannot
    read), so that it refuses before anything is asked of anyone."""
    asked = []

    def _get_session(self):
        asked.append("aws")
        raise AssertionError("a test reached the real AWS session")

    BedrockClient._get_session = _get_session
    yield asked
    BedrockClient._get_session = REAL_AWS_SESSION
    assert asked == [], "the real AWS session was asked for during this test"
