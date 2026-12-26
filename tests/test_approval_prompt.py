"""An approval is answered after it is asked, by one of its letters typed by itself: keys typed
before the question do not count, neither does a line that comes with more text right behind it,
and neither does Enter alone, whatever is asked."""
import io
import os
import re
import select
import signal
import sys
import threading
import time
import types

import pytest
from rich.console import Console
from rich.prompt import Prompt

from terminallm import ui
from terminallm.tools import ApprovalRequest

from .conftest import NotATerminal

POSIX = pytest.mark.skipif(os.name != "posix", reason="needs a pseudo-terminal")

# A file change: the four answers.
WRITE = ApprovalRequest(
    kind="write", title="Write a.py", preview="x = 2", always_key="write", always_label="file changes",
)
# A command with a shell operator: yes or no only, nothing to always allow.
COMMAND = ApprovalRequest(kind="shell", title="Run ls; pwd", preview="ls; pwd")
A_PASTE = "as in a paste"  # from the line that says a pasted line is not an answer
A_WRONG_KEY = "Please select one of the available options"
ENTER_ALONE = "Enter alone is not an answer"  # from the line that says so, and names the letters
# Where text is given that must not answer, the person answers "p" unless the case says otherwise.
# Nothing else gives "project": a line of the text would give yes, no or always, and an input
# that has ended gives no.


class LeftWaiting(BaseException):
    """A test was left waiting for the keyboard. Not an Exception: the code under test swallows
    those around the terminal, and would swallow this one with them."""


@pytest.fixture
def never_left_waiting():
    """A test that ends up waiting for the keyboard fails, where it would block the whole run."""
    def give_up(signum, frame):
        raise LeftWaiting("the test was left waiting for the keyboard")

    before = signal.signal(signal.SIGALRM, give_up)
    signal.setitimer(signal.ITIMER_REAL, 10, 5)  # after 10 seconds, then every 5: one may be lost
    yield
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, before)


@pytest.fixture
def terminal(monkeypatch, never_left_waiting):
    """A pseudo-terminal in place of the keyboard: (where the person types, what the tool reads).
    What the tool prints goes to a text of its own, read with shown()."""
    import pty

    master, slave = pty.openpty()
    monkeypatch.setattr(sys, "stdin", os.fdopen(slave, "r", encoding="utf-8", closefd=False))
    monkeypatch.setattr(ui, "console", Console(file=io.StringIO(), width=200))
    yield master, slave
    os.close(master)
    os.close(slave)


def typed(master, keys: bytes) -> None:
    """Type keys, and wait until the terminal has taken them all. Its echo tells: a line not
    ended yet cannot be seen any other way."""
    os.write(master, keys)
    echoed, not_ended = b"", keys.rpartition(b"\n")[2]
    while echoed.count(b"\r\n") < keys.count(b"\n") or not echoed.endswith(not_ended):
        assert select.select([master], [], [], 5)[0], "the terminal never took what was typed"
        echoed += os.read(master, 4096)


def shown() -> str:
    return ui.console.file.getvalue()


def keys_after_each_question(monkeypatch, master, *keys: bytes, question: str = "Allow?") -> list:
    """Each time the tool reads an answer, the next of these is typed first: the question has
    been printed by then, so they are typed once it is asked."""
    left, real, reads = list(keys), input, []

    def the_keys_are_typed_then_the_line_is_read(*prompt):
        reads.append(shown().count(question))
        assert reads[-1] == len(reads), "an answer was read before its question was printed"
        if left:
            os.write(master, left.pop(0))
        return real(*prompt)

    monkeypatch.setattr("builtins.input", the_keys_are_typed_then_the_line_is_read)
    return left


def text_begins_after_the_look_before_each_question(monkeypatch, master, *pieces: bytes) -> list:
    """Each time the tool has found the keyboard quiet and is about to ask, the next of these
    arrives: after the last look at the keyboard, before the question is printed."""
    left, real = list(pieces), ui._take

    def the_look_then_the_text(wait=0):
        found = real(wait)
        if not wait and left:
            os.write(master, left.pop(0))
        return found

    monkeypatch.setattr(ui, "_take", the_look_then_the_text)
    return left


def arriving_when_waited_for(patch, master, *pieces: bytes) -> list:
    """Text that comes a piece at a time: each time the tool waits to see whether the keyboard is
    quiet, the next piece arrives before that wait is over. No clock is involved.
    Put in place last: the helpers above wait for the terminal too."""
    left, real = list(pieces), select.select

    def the_next_piece_arrives(reading, writing, failing, wait=None):
        if wait and left:
            os.write(master, left.pop(0))
        return real(reading, writing, failing, wait)

    patch.setattr(select, "select", the_next_piece_arrives)
    return left


def arriving_as_line_mode_comes_back(patch, master, *pieces) -> list:
    """Text that comes at the one moment a take does not look: each time a take has looked for
    the last time and puts line mode back, the next piece is in the terminal first (None: nothing)."""
    import termios

    left, real = list(pieces), termios.tcsetattr

    def the_next_piece_arrives_first(fd, when, modes):
        late = left.pop(0) if modes[3] & termios.ICANON and left else None
        if late:
            os.write(master, late)
            assert select.select([fd], [], [], 5)[0], "the terminal never took what arrived"
        return real(fd, when, modes)

    patch.setattr(termios, "tcsetattr", the_next_piece_arrives_first)
    return left


def a_terminal_program_gives(master, pieces: list, gap: float, answered: threading.Event, at_the_question=False):
    """What a terminal program does with a paste, or a program that types: it gives the text a
    piece at a time, `gap` seconds apart, each piece when the terminal has room for it. Then the
    person answers "p", and answers again for as long as the question waits."""
    def asked():
        return "Allow?" in shown() or answered.is_set()

    while at_the_question and not asked():
        time.sleep(0.01)
    for piece in pieces:
        while piece and not answered.is_set():
            if select.select([], [master], [], 0.05)[1]:
                try:
                    piece = piece[os.write(master, piece):]
                except BlockingIOError:
                    pass
        time.sleep(gap)
    while not asked():
        time.sleep(0.01)
    while not answered.wait(0.3):  # well after the last piece: an answer right behind it would be part of it
        os.write(master, b"p\n")


def answer_while(master, request_, pieces: list, gap: float, at_the_question=False) -> str:
    """What the question is answered while that text is given, in a thread of its own."""
    os.set_blocking(master, False)
    answered = threading.Event()
    giving = threading.Thread(
        target=a_terminal_program_gives, args=(master, pieces, gap, answered, at_the_question), daemon=True,
    )
    giving.start()
    try:
        return ui.ask_permission(request_)
    finally:
        answered.set()
        giving.join(5)
        assert not giving.is_alive()


def test_the_input_of_a_test_is_not_a_terminal():
    """True of any test, however the suite was started: the test below runs this one from a terminal."""
    assert not sys.stdin.isatty()


@POSIX
def test_a_suite_started_from_a_terminal_does_not_give_that_terminal_to_its_tests():
    """`pytest -s` leaves the input as it is, which is the developer's own terminal: no test may take
    what is typed there, or change its modes. The test above is run that way, on a terminal made here."""
    import pty
    import subprocess

    master, slave = pty.openpty()
    try:
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider",
             f"{__file__}::test_the_input_of_a_test_is_not_a_terminal"],
            stdin=slave, capture_output=True, text=True, timeout=120,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            # Options of the run that started this one must not choose the tests of that one.
            env={name: value for name, value in os.environ.items() if name not in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS")},
        )
    finally:
        os.close(master)
        os.close(slave)
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_terminal_hidden_from_the_tool_can_still_be_read():
    """A debugger started from a test reads the developer's keys through it."""
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    hidden = NotATerminal(Terminal("typed by the developer\n"))
    assert not hidden.isatty() and hidden.readline() == "typed by the developer\n"


# ── The question ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("could_be_read, expected", [
    # Nothing is emptied where the keyboard can be read: what comes after the look is for the answer.
    (True, [("take", 0), ("ask", 0), ("take", ui.TAKE_QUIET)]),
    # On Windows, or with a terminal that cannot be read that way, it is emptied instead.
    (False, [("take", 0), ("discard", 0), ("ask", 0), ("take", ui.TAKE_QUIET)]),
])
def test_the_keyboard_is_taken_before_the_question_and_looked_at_again_behind_the_answer(
    monkeypatch, could_be_read, expected,
):
    printed, steps = io.StringIO(), []
    monkeypatch.setattr(ui, "console", Console(file=printed, width=80))
    monkeypatch.setattr(
        ui, "_take", lambda wait=0: steps.append(("take", wait, printed.getvalue())) or ("", could_be_read, False),
    )
    monkeypatch.setattr(ui, "discard_typed_ahead", lambda: steps.append(("discard", 0, printed.getvalue())))
    monkeypatch.setattr(Prompt, "ask", lambda *args, **kwargs: steps.append(("ask", 0, "")) or "n")

    assert ui.ask_permission(WRITE) == "no"
    assert [step[:2] for step in steps] == expected
    assert "Write a.py" in steps[0][2] and "x = 2" in steps[0][2]  # what is asked was shown first


def test_the_keyboard_is_quiet_after_a_tenth_of_a_second():
    assert ui.TAKE_QUIET == 0.1  # the figure the README gives


@POSIX
@pytest.mark.parametrize("typed_ahead", [
    b"\n",  # Enter alone: taken like the rest, so the question does not even say that it is no answer
    b"y\n",
    b"a\n",
    b"n\n",
    b"the next message\n\n",
    b"half a li",
])
def test_what_was_typed_before_a_question_does_not_answer_it(terminal, monkeypatch, typed_ahead):
    master, slave = terminal
    typed(master, typed_ahead)
    left = keys_after_each_question(monkeypatch, master, b"p\n")
    assert ui.ask_permission(WRITE) == "project"  # the person's answer, typed once the question is asked
    assert left == [] and shown().count("Allow?") == 1
    assert A_PASTE not in shown() and A_WRONG_KEY not in shown() and ENTER_ALONE not in shown()


@POSIX
def test_the_question_is_asked_once_the_keyboard_is_quiet(terminal, monkeypatch):
    """A paste made while the model works, still arriving when the question comes: two of its
    pieces are an empty line by itself, which is Enter alone, and its last one a `y` by itself,
    which reads as a yes. All of it is taken before asking."""
    master, slave = terminal
    typed(master, b"the first piece of a paste\n")
    left = keys_after_each_question(monkeypatch, master, b"p\n")
    pieces = arriving_when_waited_for(monkeypatch, master, b"\n", b"its third piece\n", b"\n", b"y\n")
    assert ui.ask_permission(WRITE) == "project"
    assert left == [] and pieces == [] and shown().count("Allow?") == 1
    assert A_PASTE not in shown() and ENTER_ALONE not in shown()


@POSIX
@pytest.mark.parametrize("begins, then, said, kept", [
    # Then Enter. A line that is no answer, with nothing but Enter behind it, is a wrong key:
    # nothing of it is kept.
    (b"a line of text\n", b"\n", A_WRONG_KEY, ""),
    (b"a line of text\n", b"y\n", A_PASTE, "a line of text\ny"),  # text behind it: all of it is kept
    (b"half a li", b"\n", A_WRONG_KEY, ""),  # a line not ended yet, then Enter: read whole it is no answer
    (b"half a li", b"y\n", A_WRONG_KEY, ""),
])
def test_text_that_begins_just_before_the_question_is_printed_is_read_whole(
    terminal, monkeypatch, begins, then, said, kept,
):
    """Nothing typed is thrown away unseen. Here text begins after the last look at the keyboard,
    and its last piece is Enter alone, or reads as an answer by itself: the first piece is still
    in the terminal when that line is read, so the whole is seen for what it is."""
    master, slave = terminal
    begun = text_begins_after_the_look_before_each_question(monkeypatch, master, begins)
    left = keys_after_each_question(monkeypatch, master, then, b"p\n")
    assert ui.ask_permission(WRITE) == "project"
    assert begun == [] and left == [] and shown().count("Allow?") == 2 and shown().count(said) == 1
    assert ENTER_ALONE not in shown()  # the line read had text on it
    assert ui.typed_ahead.collect(True) == (kept, False, "question" if kept else "")


@POSIX
@pytest.mark.parametrize("request_, keys, then, answer", [
    (WRITE, b"y\nmore text of a paste\n", b"p\n", "project"),
    (WRITE, b"a\nhalf a li", b"p\n", "project"),
    (WRITE, b"n\nmore text of a paste\n", b"y\n", "yes"),  # a line of a paste does not refuse either
    (COMMAND, b"y\nmore text of a paste\n", b"n\n", "no"),  # nor does it answer a yes-or-no question
    # An empty line is no answer by itself. With text behind it, it is a line of a paste like
    # the others, and is told so: not Enter pressed for nothing.
    (WRITE, b"\nmore text of a paste\n", b"p\n", "project"),
    (COMMAND, b"\nmore text of a paste\n", b"n\n", "no"),
])
def test_an_answer_with_text_right_behind_it_does_not_count(terminal, monkeypatch, request_, keys, then, answer):
    """A paste that arrives when the question is on screen: one of its lines reads as an answer."""
    master, slave = terminal
    left = keys_after_each_question(monkeypatch, master, keys, then)
    assert ui.ask_permission(request_) == answer  # the person's own answer, typed afterwards
    assert left == [] and shown().count(A_PASTE) == 1 and shown().count("Allow?") == 2
    assert A_WRONG_KEY not in shown() and ENTER_ALONE not in shown()


@POSIX
@pytest.mark.parametrize("line", [b"y", b""])  # a line that reads as a yes, and Enter alone
@pytest.mark.parametrize("behind", [b"\n" * 50 + b"more text of a paste\n", b"\n" * 50])
def test_an_answer_with_more_behind_it_than_a_take_keeps_does_not_count(terminal, monkeypatch, line, behind):
    """What is kept of what came behind the answer is blank, empty lines: the rest is not looked
    at, so it is not taken for Enter pressed again. Nothing of it is text to keep."""
    master, slave = terminal
    monkeypatch.setattr(ui, "TAKE_BYTES", 20)
    left = keys_after_each_question(monkeypatch, master, line + b"\n" + behind, b"p\n")
    assert ui.ask_permission(WRITE) == "project"
    assert left == [] and shown().count(A_PASTE) == 1 and shown().count("Allow?") == 2
    assert ENTER_ALONE not in shown() and ui.typed_ahead.collect(True) == ("", False, "")


@POSIX
@pytest.mark.parametrize("line, said, kept", [
    # Behind a line that reads as a yes; and behind a line that is no answer, kept with it. An
    # empty line is one of those: it is the line break it was, and nothing in front of the text.
    (b"y", "What came behind it is kept for the input line.", "more text of a paste"),
    (b"a pasted line", "The text is kept for the input line.", "a pasted line\nmore text of a paste"),
    (b"", "The text is kept for the input line.", "more text of a paste"),
])
def test_text_behind_a_line_of_which_only_the_start_is_kept_is_said_to_be_cut(terminal, monkeypatch, line, said, kept):
    master, slave = terminal
    monkeypatch.setattr(ui, "TAKE_BYTES", 20)
    left = keys_after_each_question(monkeypatch, master, line + b"\nmore text of a paste, and more of it\n", b"p\n")
    assert ui.ask_permission(WRITE) == "project"
    assert left == [] and shown().count(A_PASTE) == 1 and said in shown()
    assert "Only its start is kept: it was very long." in shown()
    assert ui.typed_ahead.collect(True) == (kept, False, "cut")


@POSIX
@pytest.mark.parametrize("term", ["dumb", "unknown"])
@pytest.mark.parametrize("typed_ahead", [b"\n", b"y\n", b"a\n", b"then run the tests\n"])
def test_in_a_dumb_terminal_what_was_typed_before_a_question_does_not_answer_it_either(
    terminal, monkeypatch, term, typed_ahead,
):
    """Nothing is kept for the input line there, which could not show it. What was typed is taken
    out of the terminal all the same, and dropped without a word, as in 0.17.2."""
    master, slave = terminal
    monkeypatch.setenv("TERM", term)
    typed(master, typed_ahead)
    left = keys_after_each_question(monkeypatch, master, b"p\n")
    assert ui.ask_permission(WRITE) == "project"
    assert left == [] and shown().count("Allow?") == 1 and ENTER_ALONE not in shown()
    assert "kept" not in shown() and "discarded" not in shown() and ui.typed_ahead.collect(True) == ("", False, "")


@POSIX
@pytest.mark.parametrize("line", [b"y", b"", b"a pasted line"])  # reads as a yes; Enter alone; no answer
def test_in_a_dumb_terminal_a_paste_made_at_the_question_is_refused_and_said_to_be_discarded(
    terminal, monkeypatch, line,
):
    master, slave = terminal
    monkeypatch.setenv("TERM", "dumb")
    left = keys_after_each_question(monkeypatch, master, line + b"\nmore text of a paste\n", b"p\n")
    assert ui.ask_permission(WRITE) == "project"
    assert left == [] and shown().count("as in a paste: it is not an answer, and that text was discarded") == 1
    assert ui.typed_ahead.kept == "" and ENTER_ALONE not in shown() and A_WRONG_KEY not in shown()


@POSIX
@pytest.mark.parametrize("alone", [b"y\n", b"a\n", b"\n"])
def test_a_line_that_arrives_by_itself_is_no_answer_when_more_text_follows_it_closely(terminal, monkeypatch, alone):
    """Text given a line at a time: the line that reads as a yes has nothing behind it yet when it
    is read. The rest comes while the tool looks behind it. The same goes for an empty line, which
    is then a line of that text and not Enter pressed for nothing."""
    master, slave = terminal
    left = keys_after_each_question(monkeypatch, master, alone, b"p\n")
    pieces = arriving_when_waited_for(monkeypatch, master, b"the text goes on\n", b"and on\n")
    assert ui.ask_permission(WRITE) == "project"
    assert left == [] and pieces == [] and shown().count(A_PASTE) == 1 and shown().count("Allow?") == 2
    assert ENTER_ALONE not in shown()


@POSIX
@pytest.mark.parametrize("at_once", [True, False])
def test_a_pasted_line_that_is_no_answer_is_not_taken_for_a_wrong_key(terminal, monkeypatch, at_once):
    """The paste is taken whole and the question asked again once, not once for each of its lines."""
    master, slave = terminal
    first, rest = b"a first pasted line\n", [b"a second one\n", b"\n", b"a fourth one\n"]
    left = keys_after_each_question(monkeypatch, master, first + b"".join(rest) if at_once else first, b"p\n")
    pieces = arriving_when_waited_for(monkeypatch, master, *([] if at_once else rest))
    assert ui.ask_permission(WRITE) == "project"
    assert left == [] and pieces == [] and shown().count(A_PASTE) == 1 and shown().count("Allow?") == 2
    assert A_WRONG_KEY not in shown() and ENTER_ALONE not in shown()


@POSIX
@pytest.mark.parametrize("request_, keys, then, answer", [
    (WRITE, b"x\n", b"p\n", "project"),
    (WRITE, b"yes\n\n", b"p\n", "project"),  # Enter pressed twice behind it
    (COMMAND, b"a\n", b"y\n", "yes"),  # nothing to always allow for this one
])
def test_a_wrong_key_typed_by_a_person_is_told_so_and_asked_again(terminal, monkeypatch, request_, keys, then, answer):
    master, slave = terminal
    left = keys_after_each_question(monkeypatch, master, keys, then)
    assert ui.ask_permission(request_) == answer
    assert left == [] and shown().count(A_WRONG_KEY) == 1 and shown().count("Allow?") == 2
    assert A_PASTE not in shown() and ENTER_ALONE not in shown()


@POSIX
@pytest.mark.parametrize("keys, answer", [(b"p\n\n", "project"), (b"y\n\n\n", "yes"), (b"y\n  \n", "yes")])
def test_enter_pressed_again_behind_an_answer_is_not_a_paste(terminal, monkeypatch, keys, answer):
    master, slave = terminal
    keys_after_each_question(monkeypatch, master, keys)
    assert ui.ask_permission(WRITE) == answer
    assert A_PASTE not in shown() and ENTER_ALONE not in shown() and shown().count("Allow?") == 1


@POSIX
def test_text_that_arrives_just_as_line_mode_comes_back_does_not_answer(terminal, monkeypatch):
    """A take reads the terminal without line mode. Text that arrives after its last look and
    before line mode is back is cut into lines again by macOS; Linux hands it to the next reader
    in one piece, and a reader keeps for itself what it was given beyond its first line, where no
    take can see it. Hence a take looks again once line mode is back, and takes the lines that came."""
    master, slave = terminal
    left = keys_after_each_question(monkeypatch, master, b"x\n", b"p\n")
    # Before the question nothing arrives; behind the wrong key "x", text does, with an empty line
    # at its head; and more of it as that text has been taken.
    arriving = arriving_as_line_mode_comes_back(monkeypatch, master, None, b"\nmore text\n\n", b"\nand more\n")
    assert ui.ask_permission(WRITE) == "project"
    assert left == [] and arriving == [] and shown().count("Allow?") == 2
    assert shown().count(A_PASTE) == 1 and A_WRONG_KEY not in shown()  # "x" had text behind it
    assert ui.typed_ahead.collect(True) == ("x\n\nmore text\n\n\nand more", False, "question")  # and all of it is kept


@POSIX
@pytest.mark.parametrize("line, at, count, gap", [
    # Given as fast as the terminal takes it, 42,000 characters: more than a terminal holds on
    # either system (about 1,000 on macOS; some 12,000 on Linux, read in its source, not measured).
    (b"y", 650, 800, 0),  # a line that reads as a yes
    (b"y", 300, 800, 0),
    (b"y", 5, 800, 0),
    (b"a", 650, 800, 0),
    (b"", 650, 800, 0),  # an empty line: Enter alone, which is no answer wherever it comes
    (b"y", 150, 200, 0.03),
    (b"y", 30, 60, 0.3),  # the pieces of a slow paste: the question is on screen before the last one
    (b"", 30, 60, 0.3),
])
def test_a_paste_still_arriving_does_not_answer_a_question(terminal, line, at, count, gap):
    """A paste larger than a terminal holds, made while the model works, with a line in it that
    reads as a yes. The question that follows is answered by the person, not by that line."""
    master, slave = terminal
    lines = [b"line %03d of the pasted text ........................" % number for number in range(count)]
    lines[at] = line
    paste = b"\n".join(lines) + b"\n"
    pieces = [paste[start:start + 1024] for start in range(0, len(paste), 1024)]
    typed(master, b"\n")  # typed first, so that the question comes when the paste has begun
    assert answer_while(master, WRITE, pieces, gap) == "project"


@POSIX
@pytest.mark.parametrize("pieces, gap", [
    # A line at a time, the fourth one a `y` by itself.
    ([b"line one\n", b"line two\n", b"line three\n", b"y\n", b"line five\n", b"line six\n"], 0.02),
    # A key at a time. The `y` and its Enter would answer if the machine held this test up for a
    # tenth of a second both just in front of them and just behind them, which is the limit the
    # README states and not what is tried here.
    ([bytes([key]) for key in b"one\ny\nthree\nfou"] + [b"r\n"], 0.005),
    # With an empty line in place of the `y`: Enter alone, which is no answer however it arrives.
    ([b"line one\n", b"line two\n", b"line three\n", b"\n", b"line five\n", b"line six\n"], 0.02),
    ([bytes([key]) for key in b"one\ntwo\n\nfour\nfive\n"], 0.005),
])
@pytest.mark.parametrize("at_the_question", [True, False])
def test_text_that_comes_a_line_or_a_key_at_a_time_does_not_answer_either(terminal, pieces, gap, at_the_question):
    """What a program that types does, or a link that passes keys on one by one: each line is in
    the terminal before the next one has come. Begun once the question is on screen, or before it."""
    master, slave = terminal
    assert answer_while(master, WRITE, pieces, gap, at_the_question) == "project"


@POSIX
def test_pieces_a_few_hundredths_of_a_second_apart_do_not_answer(terminal):
    """Made before the question: the middle piece is a `y` by itself, which reads as a yes. That the
    question is asked only once is checked without a clock, by
    test_the_question_is_asked_once_the_keyboard_is_quiet."""
    master, slave = terminal
    typed(master, b"the first piece of a paste\n")
    assert answer_while(master, WRITE, [b"", b"y\n", b"its third piece\n"], 0.03) == "project"


@POSIX
@pytest.mark.parametrize("keys, kept, said", [
    (b"then run the tests\n\n", "then run the tests", "kept for the input line: then run the tests"),
    (b"one\ntwo\nhalf a li", "one\ntwo\nhalf a li", "kept for the input line: one (+2 lines)"),
    (b"\n", "", ""),  # Enter pressed for nothing: nothing to keep, nothing to say
    (b"y\n", "", "What you typed before this question was discarded."),  # an answer typed too early is no message
])
def test_what_was_typed_before_a_question_is_kept_for_the_input_line(terminal, monkeypatch, keys, kept, said):
    master, slave = terminal
    typed(master, keys)
    left = keys_after_each_question(monkeypatch, master, b"p\n")
    assert ui.ask_permission(WRITE) == "project"
    assert left == [] and said in shown() and ("Typed before this question" in shown()) == bool(kept)
    assert ui.typed_ahead.collect(True) == (kept, False, "question" if kept else "")  # never sent by itself


@POSIX
@pytest.mark.parametrize("keys, said, kept", [
    # A first line that is no answer is text like the rest: all of it is kept.
    (b"a first pasted line\na second one\n\na fourth one\n", "The text is kept for the input line.",
     "a first pasted line\na second one\n\na fourth one"),
    # An empty first line too: it is the line break it was, and nothing in front of the text.
    (b"\nthe rest of a paste\n", "The text is kept for the input line.", "the rest of a paste"),
    # A first line that reads as an answer says nothing of its own: what came behind it is kept.
    (b"y\nthe rest of a paste\nhalf a li", "What came behind it is kept for the input line.",
     "the rest of a paste\nhalf a li"),
])
def test_a_paste_made_at_the_question_is_kept_for_the_input_line(terminal, monkeypatch, keys, said, kept):
    master, slave = terminal
    left = keys_after_each_question(monkeypatch, master, keys, b"p\n")
    assert ui.ask_permission(WRITE) == "project"
    assert left == [] and shown().count(said) == 1 and shown().count(A_PASTE) == 1
    assert ui.typed_ahead.collect(True) == (kept, False, "question")


@POSIX
@pytest.mark.parametrize("request_, keys, then, answer, kept", [
    (WRITE, b"y\n\x1b[A", b"p\n", "project", ""),  # an arrow key right behind the answer
    (WRITE, b"a\n\x01\x02", b"p\n", "project", ""),  # two Ctrl keys
    (WRITE, b"y\n\x1b[201~", b"p\n", "project", ""),  # the mark that ends a paste
    # The start of a string of the terminal's own, as in text copied from a log: what follows it is text.
    (WRITE, b"y\n\x1b]0;copied from a log\nsecond pasted line\n", b"p\n", "project",
     "]0;copied from a log\nsecond pasted line"),
    (COMMAND, b"y\n\x1bPlease do not\n", b"n\n", "no", "Please do not"),
    # Behind Enter alone as well, which is then a line of a paste and not Enter pressed for nothing.
    (WRITE, b"\n\x01\x02", b"p\n", "project", ""),
    (WRITE, b"\n\x1b]0;copied from a log\nsecond pasted line\n", b"p\n", "project",
     "]0;copied from a log\nsecond pasted line"),
])
def test_an_answer_with_keys_that_are_not_text_right_behind_it_does_not_count(
    terminal, monkeypatch, request_, keys, then, answer, kept,
):
    """As in 0.17.2, anything at all right behind a line means it is no answer: also keys that
    carry no text, and whatever hides text from the input line."""
    master, slave = terminal
    left = keys_after_each_question(monkeypatch, master, keys, then)
    assert ui.ask_permission(request_) == answer  # the person's own answer, typed afterwards
    assert left == [] and shown().count(A_PASTE) == 1 and shown().count("Allow?") == 2
    assert ("kept for the input line" in shown()) == bool(kept) and ENTER_ALONE not in shown()
    assert ui.typed_ahead.collect(True) == (kept, False, "question" if kept else "")


@POSIX
def test_what_was_typed_before_the_list_of_conversations_does_not_choose_one(terminal, monkeypatch):
    master, slave = terminal
    typed(master, b"2\n")
    # Enter: leave things as they are
    left = keys_after_each_question(monkeypatch, master, b"\n", question="Continue which one?")
    assert ui.ask_conversation() is None
    assert left == [] and ui.typed_ahead.collect(True) == ("2", False, "question")


def test_ctrl_c_at_the_question_is_not_an_answer(monkeypatch):
    def ctrl_c(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(ui, "console", Console(file=io.StringIO(), width=80))
    monkeypatch.setattr(Prompt, "ask", ctrl_c)
    with pytest.raises(KeyboardInterrupt):  # the turn is interrupted, as anywhere else in it
        ui.ask_permission(WRITE)


def test_input_that_is_not_a_terminal_answers_as_it_is_written(monkeypatch):
    """A pipe or a file holds what was written to be the answer, whatever follows it."""
    piped = io.StringIO("p\nthe next line\n")
    monkeypatch.setattr(sys, "stdin", piped)
    monkeypatch.setattr(ui, "console", Console(file=io.StringIO(), width=80))
    assert ui.ask_permission(WRITE) == "project"
    assert piped.read() == "the next line\n" and A_PASTE not in shown()


def test_an_input_that_has_ended_is_a_no(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    monkeypatch.setattr(ui, "console", Console(file=io.StringIO(), width=80))
    assert ui.ask_permission(WRITE) == "no"


@POSIX
def test_the_end_of_input_typed_at_the_question_is_a_no(terminal, monkeypatch):
    """Ctrl+D on an empty line: the terminal tells whoever reads that nothing more will come."""
    master, slave = terminal
    left = keys_after_each_question(monkeypatch, master, b"\x04")
    assert ui.ask_permission(WRITE) == "no"
    assert left == [] and shown().count("Allow?") == 1


def test_an_input_that_ends_after_a_wrong_key_is_a_no(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("x\n"))
    monkeypatch.setattr(ui, "console", Console(file=io.StringIO(), width=80))
    assert ui.ask_permission(WRITE) == "no"
    assert shown().count(A_WRONG_KEY) == 1 and shown().count("Allow?") == 2


def test_on_windows_the_console_is_emptied_before_each_asking_and_nothing_is_looked_for(monkeypatch):
    """Nothing is taken out of a Windows console. Its keys are dropped before the question, and
    again before it is asked again after a wrong key; the line read afterwards is the answer,
    whatever follows it."""
    waiting, dropped = list("y\r"), []

    class Keyboard(io.StringIO):
        def isatty(self):
            return True

        def readline(self, *size):
            line = super().readline(*size)
            if line == "x\n":
                waiting.append("\r")  # Enter pressed again behind the wrong key: in the console by now
            return line

    console_keys = types.SimpleNamespace(kbhit=lambda: bool(waiting), getwch=lambda: dropped.append(waiting.pop(0)))
    monkeypatch.setitem(sys.modules, "msvcrt", console_keys)
    monkeypatch.setattr(ui, "ON_WINDOWS", True)
    keyboard = Keyboard("x\np\nthe next line\n")
    monkeypatch.setattr(sys, "stdin", keyboard)
    monkeypatch.setattr(ui, "console", Console(file=io.StringIO(), width=80))
    assert ui.ask_permission(WRITE) == "project"
    assert dropped == list("y\r") + ["\r"] and waiting == [] and keyboard.read() == "the next line\n"
    assert shown().count(A_WRONG_KEY) == 1 and A_PASTE not in shown()


# ── No answer by default ─────────────────────────────────────────────────────

@POSIX
@pytest.mark.parametrize("request_, letters, then, answer", [
    (WRITE, "y, n, a or p", b"y\n", "yes"),
    (WRITE, "y, n, a or p", b"n\n", "no"),
    (WRITE, "y, n, a or p", b"a\n", "always"),
    (COMMAND, "y or n", b"y\n", "yes"),
    (COMMAND, "y or n", b"n\n", "no"),
])
def test_enter_alone_is_not_an_answer(terminal, monkeypatch, request_, letters, then, answer):
    """No approval question has an answer by default, whatever is asked: the letter has to be typed."""
    master, slave = terminal
    left = keys_after_each_question(monkeypatch, master, b"\n", then)
    assert ui.ask_permission(request_) == answer
    assert left == [] and shown().count("Allow?") == 2
    assert shown().count(f"{ENTER_ALONE}: type {letters}.") == 1
    assert A_WRONG_KEY not in shown() and A_PASTE not in shown()
    assert ui.typed_ahead.collect(True) == ("", False, "")  # and nothing of it waits for the input line


@POSIX
@pytest.mark.parametrize("nothing", [b"\n", b"   \n", b"\t\n"])
def test_enter_alone_is_no_answer_however_often_it_is_pressed(terminal, monkeypatch, nothing):
    """Blanks in front of it change nothing: there is no letter on that line."""
    master, slave = terminal
    left = keys_after_each_question(monkeypatch, master, nothing, nothing, nothing, b"p\n")
    assert ui.ask_permission(WRITE) == "project"
    assert left == [] and shown().count(ENTER_ALONE) == 3 and shown().count("Allow?") == 4
    assert A_WRONG_KEY not in shown() and A_PASTE not in shown()


@POSIX
def test_enter_pressed_several_times_in_a_row_is_told_once(terminal, monkeypatch):
    """Enter pressed again right behind Enter alone is neither a paste nor a line to answer once
    more: it is dropped, and the question is asked again once."""
    master, slave = terminal
    left = keys_after_each_question(monkeypatch, master, b"\n\n\n", b"y\n")
    assert ui.ask_permission(WRITE) == "yes"
    assert left == [] and shown().count(ENTER_ALONE) == 1 and shown().count("Allow?") == 2
    assert A_PASTE not in shown()


@POSIX
def test_the_end_of_input_typed_behind_enter_alone_is_a_no(terminal, monkeypatch):
    master, slave = terminal
    left = keys_after_each_question(monkeypatch, master, b"\n", b"\x04")
    assert ui.ask_permission(WRITE) == "no"
    assert left == [] and shown().count(ENTER_ALONE) == 1 and shown().count("Allow?") == 2


@POSIX
def test_enter_alone_leaves_a_line_begun_before_the_question_as_it_was(terminal, monkeypatch):
    """The line being typed when the question came waits for the input line, not ended: Enter
    at the question is neither an answer nor the end of that line, with blanks in front of it
    or without, and those blanks are not added to it."""
    master, slave = terminal
    typed(master, b"half a li")
    left = keys_after_each_question(monkeypatch, master, b"\n", b"   \n", b"y\n")
    assert ui.ask_permission(WRITE) == "yes"
    assert left == [] and shown().count(ENTER_ALONE) == 2 and shown().count("Allow?") == 3
    assert ui.typed_ahead.kept == "half a li"  # not ended, and no blank added
    typed(master, b"ne")  # the person goes on typing it
    assert ui.typed_ahead.collect(True) == ("half a line", False, "question")


@POSIX
@pytest.mark.parametrize("nothing", [b"", b"   "])  # an empty line of the paste, or one of blanks
def test_an_empty_line_of_a_paste_ends_the_line_begun_before_the_question(terminal, monkeypatch, nothing):
    """Kept as the line break it was: the text behind it does not go on the line that was being
    typed when the question came."""
    master, slave = terminal
    typed(master, b"half a li")
    left = keys_after_each_question(monkeypatch, master, nothing + b"\nmore text of a paste\n", b"p\n")
    assert ui.ask_permission(WRITE) == "project"
    assert left == [] and shown().count(A_PASTE) == 1 and ENTER_ALONE not in shown()
    assert ui.typed_ahead.kept == "half a li" + nothing.decode() + "\nmore text of a paste\n"
    assert ui.typed_ahead.collect(True) == (
        "half a li" + nothing.decode() + "\nmore text of a paste", False, "question",
    )


@POSIX
def test_a_letter_typed_between_enter_alone_and_the_question_asked_again_does_not_answer(terminal, monkeypatch):
    """The keyboard is taken before each asking, each one that follows Enter alone too: a letter
    that falls between the line that says so and the question is not the answer to it, the first
    time Enter is pressed alone and the next."""
    master, slave = terminal
    say = ui._enter_alone

    def the_letter_is_typed_as_the_line_is_said(choices):
        typed(master, b"y\n")
        return say(choices)

    monkeypatch.setattr(ui, "_enter_alone", the_letter_is_typed_as_the_line_is_said)
    left = keys_after_each_question(monkeypatch, master, b"\n", b"\n", b"p\n")
    assert ui.ask_permission(WRITE) == "project"
    assert left == [] and shown().count(ENTER_ALONE) == 2 and shown().count("Allow?") == 3
    assert shown().count("What you typed before this question was discarded.") == 2
    assert ui.typed_ahead.collect(True) == ("", False, "")


@pytest.mark.parametrize("request_, lines, answer, asked, unread", [
    (WRITE, "\ny\nthe next line\n", "yes", 2, "the next line\n"),
    (WRITE, "\n  \n\np\n", "project", 4, ""),
    # The line written behind the empty one answers the same question, not the next one. Up to
    # 0.18.2 an empty line refused a command: this `y`, written for what came next, now runs it.
    (COMMAND, "\ny\n", "yes", 2, ""),
    (WRITE, "\n", "no", 2, ""),  # the input ends with nothing answered: no, as for any input that has ended
    (COMMAND, "\n\n", "no", 3, ""),
])
def test_an_empty_line_is_no_answer_when_the_input_is_not_a_terminal_either(
    monkeypatch, request_, lines, answer, asked, unread,
):
    """A script that gave an empty line for an answer gets the question again, whatever that line
    stood for: the line it writes next answers that same question, and when its input ends there
    the answer is no."""
    piped = io.StringIO(lines)
    monkeypatch.setattr(sys, "stdin", piped)
    monkeypatch.setattr(ui, "console", Console(file=io.StringIO(), width=200))
    assert ui.ask_permission(request_) == answer
    assert shown().count("Allow?") == asked and shown().count(ENTER_ALONE) == asked - 1
    assert piped.read() == unread and A_WRONG_KEY not in shown() and A_PASTE not in shown()


def test_on_windows_enter_alone_is_not_an_answer_either(monkeypatch):
    """Nothing is looked for behind a line there: an empty one is told so, and the question is
    asked again, once the console has been emptied as before any asking."""
    waiting, dropped, lines_read = list("\r"), [], []

    class Keyboard(io.StringIO):
        def isatty(self):
            return True

        def readline(self, *size):
            line = super().readline(*size)
            lines_read.append(line)
            if lines_read == ["\n"]:
                waiting.extend("y\r")  # typed right behind the first Enter alone: in the console by now
            return line

    console_keys = types.SimpleNamespace(kbhit=lambda: bool(waiting), getwch=lambda: dropped.append(waiting.pop(0)))
    monkeypatch.setitem(sys.modules, "msvcrt", console_keys)
    monkeypatch.setattr(ui, "ON_WINDOWS", True)
    keyboard = Keyboard("\n\ny\nthe next line\n")
    monkeypatch.setattr(sys, "stdin", keyboard)
    monkeypatch.setattr(ui, "console", Console(file=io.StringIO(), width=80))
    assert ui.ask_permission(WRITE) == "yes"
    assert shown().count(ENTER_ALONE) == 2 and shown().count("Allow?") == 3
    # Enter typed before the question went, and so did the letter typed behind Enter alone.
    assert dropped == ["\r", "y", "\r"] and waiting == [] and keyboard.read() == "the next line\n"


@pytest.mark.parametrize("request_, question", [
    (WRITE, "p = always in this project (saved) [y/n/a/p]: "),
    (COMMAND, "Allow? y = yes, n = no [y/n]: "),
])
def test_the_question_shows_its_letters_and_no_answer_for_enter(monkeypatch, request_, question):
    """Nothing in parentheses behind the letters, where the answer that Enter gives would be shown."""
    monkeypatch.setattr(sys, "stdin", io.StringIO("n\n"))
    monkeypatch.setattr(ui, "console", Console(file=io.StringIO(), width=200))
    assert ui.ask_permission(request_) == "no"
    assert shown().endswith(question)


def test_the_line_for_enter_alone_names_the_letters_of_the_question_and_looks_like_the_one_for_a_wrong_key(monkeypatch):
    """Its style is the one rich has for an answer that is none of the choices, which rich gives its
    own line for a wrong key. As both are printed at the question they come out in the same colour,
    and none of the markup is left to read."""
    assert ui._enter_alone(["y", "n"]) == (
        "[prompt.invalid.choice]Enter alone is not an answer: type y or n.[/prompt.invalid.choice]"
    )
    assert ui._enter_alone(["y", "n", "a", "p"]) == (
        "[prompt.invalid.choice]Enter alone is not an answer: type y, n, a or p.[/prompt.invalid.choice]"
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO("\nx\nn\n"))  # Enter alone, a wrong key, then no
    monkeypatch.setattr(ui, "console", Console(  # one that draws colours, whatever the environment says
        file=io.StringIO(), width=200, force_terminal=True, color_system="standard", no_color=False,
        legacy_windows=False,
    ))
    assert ui.ask_permission(WRITE) == "no"

    def drawn(text: str) -> tuple:
        """The colour codes right in front of this text and right behind it, as it was printed."""
        return re.search(r"((?:\x1b\[[0-9;]*m)*)" + re.escape(text) + r"((?:\x1b\[[0-9;]*m)*)", shown()).groups()

    enter_alone, a_wrong_key = drawn(f"{ENTER_ALONE}: type y, n, a or p."), drawn(A_WRONG_KEY)
    assert enter_alone == a_wrong_key and a_wrong_key != ("", "")
    assert "prompt.invalid" not in shown()  # the name of the style, in whatever way a console would show it


def test_a_request_cannot_name_an_answer_for_enter():
    """What is asked says what would be done and what may be always allowed, never what Enter answers."""
    with pytest.raises(TypeError):
        ApprovalRequest(kind="shell", title="Run ls", preview="ls", default=False)
    with pytest.raises(TypeError):
        ApprovalRequest(kind="write", title="Write a.py", preview="x = 2", default=True)


# ── Emptying the terminal ────────────────────────────────────────────────────

@POSIX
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
    assert ui.take_typed_ahead() == ""  # and nothing is taken from it


def test_a_terminal_that_refuses_to_be_emptied_stops_nothing(monkeypatch):
    """The refusal of the system itself: a file that says it is a terminal and is not one."""
    reading, writing = os.pipe()
    try:
        os.write(writing, b"y\n")
        monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(isatty=lambda: True, fileno=lambda: reading))
        monkeypatch.setattr(ui, "ON_WINDOWS", False)
        ui.discard_typed_ahead()
        assert ui.take_typed_ahead() == "" and os.read(reading, 10) == b"y\n"  # and nothing was read from it
    finally:
        os.close(reading)
        os.close(writing)


@POSIX
def test_a_terminal_that_cannot_be_read_without_line_mode_is_emptied_before_the_question(terminal, monkeypatch):
    """What 0.17.1 did, kept for a terminal that does not let its settings be read: nothing can
    be taken from it, so what was typed before the question is thrown away, not kept."""
    import termios

    def refuses(fd):
        raise termios.error(25, "Inappropriate ioctl for device")

    master, slave = terminal
    typed(master, b"y\n")  # typed before the question, which would read it as a yes
    monkeypatch.setattr(termios, "tcgetattr", refuses)
    left = keys_after_each_question(monkeypatch, master, b"p\n")
    assert ui._take() == ("", False, False)
    assert ui.ask_permission(WRITE) == "project" and left == [] and shown().count("Allow?") == 1
    assert "Typed before this question" not in shown() and ui.typed_ahead.collect(True) == ("", False, "")


# ── Taking what was typed out of the terminal ────────────────────────────────

def modes(slave) -> list:
    """The terminal's settings, without the mark macOS sets by itself when line mode comes back."""
    import termios

    now = termios.tcgetattr(slave)
    now[3] &= ~getattr(termios, "PENDIN", 0)
    return now


@POSIX
@pytest.mark.parametrize("keys, text", [
    (b"then run the tests\n", "then run the tests\n"),
    (b"one\ntwo\n", "one\ntwo\n"),
    (b"half a thought", "half a thought"),  # a line not ended yet
    (b"one\nhalf", "one\nhalf"),
    (b"abcX\x7fd\n", "abcd\n"),  # Backspace, which the terminal applied itself
    ("déjà vu\n".encode(), "déjà vu\n"),
    (b"caf\xe9\n", "caf\ufffd\n"),  # not written as the terminal says it writes: taken all the same
    (b"\n", "\n"),
    (b"", ""),
])
def test_lines_and_half_lines_are_taken_and_the_terminal_is_left_as_it_was(terminal, keys, text):
    import termios

    master, slave = terminal
    before = modes(slave)
    typed(master, keys)
    os.write(slave, b"what is printed")
    assert ui.take_typed_ahead() == text
    assert modes(slave) == before and before[3] & termios.ICANON and before[3] & termios.ECHO
    assert ui.take_typed_ahead() == ""  # taken once
    assert select.select([master], [], [], 5)[0] and b"what is printed" in os.read(master, 4096)
    typed(master, b"n\n")  # what is typed afterwards is read as usual
    assert sys.stdin.readline() == "n\n"


@POSIX
@pytest.mark.parametrize("keys, wait, waits", [
    (b"", 0, [0]),  # nothing typed: no wait at all
    (b"", 0.05, [0.05]),  # or the wait asked for
    (b"a line\n", 0, [0, ui.TAKE_QUIET]),  # something typed: more may be on its way
    (b"half a li", 0.05, [0.05, ui.TAKE_QUIET]),
])
def test_a_take_waits_for_a_first_key_as_long_as_it_is_told_then_for_the_keyboard_to_be_quiet(
    terminal, monkeypatch, keys, wait, waits,
):
    master, slave = terminal
    typed(master, keys)
    asked, real = [], select.select
    monkeypatch.setattr(select, "select", lambda r, w, x, wait: asked.append(wait) or real(r, w, x, wait))
    ui.take_typed_ahead(wait)
    assert asked == waits + [0]  # and one look without a wait, once line mode is back


@POSIX
def test_the_pieces_of_a_paste_are_taken_together_and_not_printed(terminal, monkeypatch):
    """A long paste arrives in pieces. Here the next piece arrives each time the take waits for more."""
    master, slave = terminal
    pieces = [b"piece %d of a paste, its first line\nand its second one\n" % number for number in range(6)]
    typed(master, pieces[0])  # in the terminal before the take, and printed when it was typed
    with monkeypatch.context() as patch:
        left = arriving_when_waited_for(patch, master, *pieces[1:])
        assert ui.take_typed_ahead() == b"".join(pieces).decode() and left == []
    assert not select.select([master], [], [], 0.2)[0]  # nothing of it was printed over what is on screen


@POSIX
def test_a_take_keeps_only_so_much_and_reads_the_rest_all_the_same(terminal, monkeypatch):
    master, slave = terminal
    monkeypatch.setattr(ui, "TAKE_BYTES", 2500)
    pieces = [bytes([97 + number]) * 999 + b"\n" for number in range(6)]  # 6,000 characters
    typed(master, pieces[0])
    with monkeypatch.context() as patch:
        left = arriving_when_waited_for(patch, master, *pieces[1:])
        assert ui.take_typed_ahead() == b"".join(pieces).decode()[:2500] + "…" and left == []
        assert ui.take_typed_ahead() == ""  # the rest was read, not left for the question
    typed(master, b"n\n")
    assert sys.stdin.readline() == "n\n"


@POSIX
@pytest.mark.parametrize("keys, text", [
    (b"\n\n\n\n\ntext\n", "\n\n\n…"),  # what is kept is blank, what is not kept is not: the whole is not blank
    (b"\n\n\n\n\n", "\n\n\n…"),
    (b"abc", "abc"),  # all of it is kept
])
def test_a_take_says_when_more_came_than_it_keeps(terminal, monkeypatch, keys, text):
    master, slave = terminal
    monkeypatch.setattr(ui, "TAKE_BYTES", 3)
    typed(master, keys)
    assert ui.take_typed_ahead() == text


@POSIX
def test_a_take_goes_on_for_as_long_as_text_keeps_arriving(terminal, monkeypatch):
    """No time limit: a take that stopped while text was still arriving would let the question be
    asked in the middle of it. Here text arrives for 2.6 seconds, a piece every 0.06 second."""
    master, slave = terminal
    pieces = [b"line %02d of a text that keeps arriving\n" % number for number in range(45)]
    typed(master, pieces[0])
    left, real = pieces[1:], select.select

    def the_next_piece_arrives_after_a_while(reading, writing, failing, wait=None):
        if wait and left:
            time.sleep(0.06)
            os.write(master, left.pop(0))
        return real(reading, writing, failing, wait)

    with monkeypatch.context() as patch:
        patch.setattr(select, "select", the_next_piece_arrives_after_a_while)
        assert ui.take_typed_ahead() == b"".join(pieces).decode() and left == []


@POSIX
def test_a_take_also_takes_what_arrives_as_line_mode_comes_back(terminal, monkeypatch):
    """Whole lines, twice in a row: nothing of them is left for whoever reads next."""
    master, slave = terminal
    typed(master, b"typed before\n")
    with monkeypatch.context() as patch:
        arriving = arriving_as_line_mode_comes_back(patch, master, b"and as line mode came back\n", b"twice\n\n")
        assert ui.take_typed_ahead() == "typed before\nand as line mode came back\ntwice\n\n" and arriving == []
    assert not select.select([slave], [], [], 0.2)[0]


@POSIX
def test_a_take_does_not_look_for_ever_at_a_terminal_that_always_says_it_can_be_read(terminal, monkeypatch):
    """As a terminal that is gone does: there is nothing to read from it, and it says there is.
    The take gives up, and says the terminal was not left quiet: it is emptied before a question."""
    master, slave = terminal
    looks = []
    monkeypatch.setattr(ui, "TAKE_LOOKS", 3)
    with monkeypatch.context() as patch:
        patch.setattr(select, "select", lambda reading, writing, failing, wait: looks.append(wait) or (reading, [], []))
        assert ui._take() == ("", False, False)
    assert looks == [0, 0] * 3  # each time: without line mode, then with it
    assert ui._take() == ("", True, False)  # the same terminal, when it says what is so


@POSIX
def test_a_paste_larger_than_the_terminal_holds_is_taken_whole(terminal):
    """A program that pastes waits when the terminal is full, and goes on as soon as there is room.
    47,000 characters: more than a terminal holds on either system."""
    master, slave = terminal
    paste = b"".join(b"line %04d of a long paste, long enough\n" % number for number in range(1200))
    os.set_blocking(master, False)  # the program is never left inside a write that cannot end
    stop = threading.Event()

    def a_terminal_program():
        left = paste
        while left and not stop.is_set():
            if select.select([], [master], [], 0.05)[1]:
                try:
                    left = left[os.write(master, left):]
                except BlockingIOError:
                    pass

    pasting = threading.Thread(target=a_terminal_program, daemon=True)
    pasting.start()
    try:
        assert select.select([slave], [], [], 5)[0]
        taken, deadline = "", time.monotonic() + 8
        while len(taken) < len(paste):  # one take on a machine that is not held up; never a line out of order
            assert time.monotonic() < deadline, "the rest of the paste never came"
            taken += ui.take_typed_ahead()
        assert taken == paste.decode()
    finally:
        stop.set()
        pasting.join(5)
    assert not pasting.is_alive()


@POSIX
def test_ctrl_c_during_a_take_goes_through_and_the_terminal_is_left_as_it_was(terminal, monkeypatch):
    master, slave = terminal
    before = modes(slave)
    typed(master, b"something typed\n")

    def ctrl_c(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(select, "select", ctrl_c)
        with pytest.raises(KeyboardInterrupt):
            ui.take_typed_ahead()
    assert modes(slave) == before


@POSIX
def test_a_take_ends_when_the_terminal_goes_away(monkeypatch, never_left_waiting):
    """The window is closed while the take waits for more: what it had is what it gives."""
    import pty

    master, slave = pty.openpty()
    gone, real = [], select.select

    def the_terminal_goes_away(reading, writing, failing, wait=None):
        if wait and not gone:
            gone.append(os.close(master))
        return real(reading, writing, failing, wait)

    try:
        monkeypatch.setattr(sys, "stdin", os.fdopen(slave, "r", encoding="utf-8", closefd=False))
        os.write(master, b"typed before the window was closed\n")
        assert select.select([slave], [], [], 5)[0]
        with monkeypatch.context() as patch:
            patch.setattr(select, "select", the_terminal_goes_away)
            assert ui.take_typed_ahead() == "typed before the window was closed\n"
    finally:
        if not gone:
            os.close(master)
        os.close(slave)


def test_nothing_is_taken_from_an_input_that_is_not_a_terminal(monkeypatch):
    piped = io.StringIO("first\nsecond\n")
    monkeypatch.setattr(sys, "stdin", piped)
    assert ui.take_typed_ahead() == "" and ui.take_typed_ahead(ui.TAKE_QUIET) == ""
    assert piped.read() == "first\nsecond\n"


@POSIX
@pytest.mark.parametrize("on_windows, a_terminal", [(True, True), (False, False)])
def test_what_the_tool_is_told_about_its_input_is_what_decides(terminal, monkeypatch, on_windows, a_terminal):
    """Nothing is taken on Windows, nor from an input that says it is not a terminal, even when
    taking would work: the line is left for whoever reads next."""
    master, slave = terminal
    typed(master, b"left where it is\n")
    monkeypatch.setattr(ui, "ON_WINDOWS", on_windows)
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(isatty=lambda: a_terminal, fileno=lambda: slave))
    assert ui.take_typed_ahead() == ""
    assert select.select([slave], [], [], 5)[0] and os.read(slave, 100) == b"left where it is\n"


def test_on_windows_nothing_is_taken_and_the_console_is_left_alone(monkeypatch):
    waiting = list("next\r")
    console_keys = types.SimpleNamespace(kbhit=lambda: bool(waiting), getwch=lambda: waiting.pop(0))
    monkeypatch.setitem(sys.modules, "msvcrt", console_keys)
    monkeypatch.setattr(ui, "ON_WINDOWS", True)
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(isatty=lambda: True))
    assert ui.take_typed_ahead() == "" and waiting == list("next\r")
