"""An approval is answered after it is asked: keys typed before the question do not count."""
import io
import os
import select
import signal
import sys
import types

import pytest
from rich.console import Console
from rich.prompt import Prompt

from terminallm import ui
from terminallm.tools import ApprovalRequest

# A file change: Enter alone means yes.
WRITE = ApprovalRequest(
    kind="write", title="Write a.py", preview="x = 2", always_key="write", always_label="file changes", default=True,
)
# A server proposed by a project: Enter alone means no, and "y" has to be typed.
SERVER = ApprovalRequest(
    kind="mcp-server", title="Start the MCP server 'demo'", preview="python server.py",
    always_key="mcp-server:demo", always_label="this server", default=False,
)


@pytest.fixture
def never_left_waiting():
    """A test that ends up waiting for the keyboard fails, where it would block the whole run."""
    def give_up(signum, frame):
        raise AssertionError("the test was left waiting for the keyboard")

    before = signal.signal(signal.SIGALRM, give_up)
    signal.alarm(30)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, before)


def test_what_was_typed_ahead_is_discarded_once_the_question_is_on_screen(monkeypatch):
    printed, steps = io.StringIO(), []
    monkeypatch.setattr(ui, "console", Console(file=printed, width=80))
    monkeypatch.setattr(ui, "discard_typed_ahead", lambda: steps.append(("discard", printed.getvalue())))
    monkeypatch.setattr(Prompt, "ask", lambda *args, **kwargs: steps.append(("ask", "")) or "n")

    assert ui.ask_permission(WRITE) == "no"
    assert [step for step, _ in steps] == ["discard", "ask"]
    assert "Write a.py" in steps[0][1] and "x = 2" in steps[0][1]  # what is asked was shown first


@pytest.mark.skipif(os.name != "posix", reason="needs a pseudo-terminal")
@pytest.mark.parametrize("request_, typed_ahead", [(WRITE, b"\n"), (SERVER, b"y\n")])
def test_what_was_typed_before_a_question_does_not_approve(monkeypatch, never_left_waiting, request_, typed_ahead):
    """The whole question, on a real terminal device: only what is typed after it counts.
    Enter for a question whose answer by default is yes, "y" for one whose answer by default is no."""
    import pty

    master, slave = pty.openpty()
    try:
        keyboard = os.fdopen(slave, "r", closefd=False)
        monkeypatch.setattr(sys, "stdin", keyboard)
        monkeypatch.setattr(ui, "console", Console(file=io.StringIO(), width=80))
        real = ui.discard_typed_ahead

        def discard_then_the_user_answers():
            real()
            os.write(master, b"n\n")  # typed once the question is on screen

        monkeypatch.setattr(ui, "discard_typed_ahead", discard_then_the_user_answers)
        os.write(master, typed_ahead)  # typed before: for this question it would mean yes
        assert select.select([slave], [], [], 5)[0], "the terminal never received what was typed"
        assert ui.ask_permission(request_) == "no"
    finally:
        os.close(master)
        os.close(slave)


@pytest.mark.skipif(os.name != "posix", reason="needs a pseudo-terminal")
@pytest.mark.parametrize("typed_ahead", [b"\n", b"y\n", b"a\n", b"p\n", b"next message\n\n", b"half a line"])
def test_keys_typed_before_a_question_are_gone_from_the_terminal(monkeypatch, never_left_waiting, typed_ahead):
    import pty

    master, slave = pty.openpty()
    try:
        keyboard = os.fdopen(slave, "r", closefd=False)
        monkeypatch.setattr(sys, "stdin", keyboard)
        os.write(master, typed_ahead)
        if typed_ahead.endswith(b"\n"):  # a line not yet ended cannot be read: there is nothing to wait for
            assert select.select([slave], [], [], 5)[0], "the terminal never received what was typed"
        os.write(slave, b"what is asked")  # printed, and maybe not yet taken by the terminal
        ui.discard_typed_ahead()
        assert not select.select([slave], [], [], 0.2)[0]
        # Only what was typed went: what was printed is still on its way to the screen.
        assert select.select([master], [], [], 5)[0] and b"what is asked" in os.read(master, 4096)
        # What is typed afterwards is read as usual, with nothing of before in front of it.
        os.write(master, b"n\n")
        assert select.select([slave], [], [], 5)[0] and keyboard.readline() == "n\n"
    finally:
        os.close(master)
        os.close(slave)


def test_on_windows_the_keys_waiting_in_the_console_are_read_and_dropped(monkeypatch):
    waiting = list("y\r\x00H")  # a letter, Enter, and an arrow key, which comes as two codes
    console_keys = types.SimpleNamespace(kbhit=lambda: bool(waiting), getwch=lambda: waiting.pop(0))
    monkeypatch.setitem(sys.modules, "msvcrt", console_keys)
    if os.name != "nt":  # on Windows the tool's own test of the platform is the one at work
        monkeypatch.setattr(ui, "ON_WINDOWS", True)
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(isatty=lambda: True))
    ui.discard_typed_ahead()
    assert waiting == [] and ui.ON_WINDOWS is True


def test_the_console_is_the_one_of_the_platform_the_tool_runs_on():
    assert ui.ON_WINDOWS is (os.name == "nt")


def test_on_windows_the_console_is_left_alone_when_the_input_is_not_a_terminal(monkeypatch):
    """The keys of the console are not what a redirected input will read."""
    waiting = list("y\r")
    console_keys = types.SimpleNamespace(kbhit=lambda: bool(waiting), getwch=lambda: waiting.pop(0))
    monkeypatch.setitem(sys.modules, "msvcrt", console_keys)
    monkeypatch.setattr(ui, "ON_WINDOWS", True)
    piped = io.StringIO("n\n")
    monkeypatch.setattr(sys, "stdin", piped)
    ui.discard_typed_ahead()
    assert waiting == list("y\r") and piped.read() == "n\n"


def test_input_that_is_not_a_terminal_is_left_as_it_is(monkeypatch):
    """A pipe or a file holds what was written to be the answer."""
    piped = io.StringIO("y\n")
    monkeypatch.setattr(sys, "stdin", piped)
    ui.discard_typed_ahead()
    assert piped.read() == "y\n"


@pytest.mark.parametrize("stdin", [
    None,  # no standard input at all
    types.SimpleNamespace(isatty=lambda: True),  # says it is a terminal and has no file behind it
    types.SimpleNamespace(isatty=lambda: True, fileno=lambda: -1),
])
def test_a_terminal_that_cannot_be_emptied_stops_nothing(monkeypatch, stdin):
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(ui, "ON_WINDOWS", False)
    ui.discard_typed_ahead()  # nothing raised: the question is asked all the same


def test_a_terminal_that_refuses_to_be_emptied_stops_nothing(monkeypatch):
    """The refusal of the system itself: a file that says it is a terminal and is not one."""
    reading, writing = os.pipe()
    try:
        monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(isatty=lambda: True, fileno=lambda: reading))
        monkeypatch.setattr(ui, "ON_WINDOWS", False)
        ui.discard_typed_ahead()
    finally:
        os.close(reading)
        os.close(writing)
