"""What is typed while the tool is busy: one plain line is sent when the answer ends, anything else
waits in the input line, and what was typed before a question is kept for it."""
import io
import os
import select
import subprocess
import sys
import time

import pytest
from botocore.exceptions import ClientError
from rich.console import Console
from rich.prompt import Prompt

from terminallm import cli, ui
from terminallm.config import DEFAULT_CONFIG

from .conftest import tool_use
from .test_agent import assert_valid_history

POSIX = pytest.mark.skipif(os.name != "posix", reason="needs a pseudo-terminal")


@pytest.fixture(autouse=True)
def what_is_printed(monkeypatch):
    monkeypatch.setattr(ui, "console", Console(file=io.StringIO(), width=200))


def shown() -> str:
    return ui.console.file.getvalue()


def holding(monkeypatch, *takes) -> list:
    """What the terminal gives back each time the tool looks, in turn; nothing once they are used up.
    It is a terminal that can be read: each look leaves it with nothing waiting. A take given as
    (text, True) is one that kept only the start of what came."""
    waiting = list(takes)

    def look(wait=0):
        taken = waiting.pop(0) if waiting else ""
        return (taken, True, False) if isinstance(taken, str) else (taken[0], True, taken[1])

    monkeypatch.setattr(ui, "_take", look)
    return waiting


# ── The text in what was typed ───────────────────────────────────────────────

@pytest.mark.parametrize("keys, text", [
    ("second message\n", "second message\n"),
    ("second message\r", "second message\n"),  # Enter as the input line reads it
    ("one\r\ntwo\n", "one\ntwo\n"),
    ("half a thought", "half a thought"),
    ("ab\x1b[Acd\n", "abcd\n"),  # an arrow key
    ("x\x1b[30;1Ry\n", "xy\n"),  # the terminal's answer to "where is the cursor"
    ("\x1bOP\x1b]0;title\x07ok\n", "ok\n"),
    ("\x1b]11;rgb:0000/0000/0000\x1b\\ok\n", "ok\n"),  # an answer of the terminal ended the other way
    ("see \x1b]8;;https://example.com\x07this\x1b]8;;\x07 link\n", "see this link\n"),
    ("\x1b[200~pasted\x1b[201~\n", "pasted\n"),  # the marks a terminal puts around a paste
    # Esc, then a sentence: a string of the terminal's own that is not ended is text, all of it.
    ("\x1bPlease stop and list the files\n", "Please stop and list the files\n"),
    ("\x1b]not a title\nmore\n", "]not a title\nmore\n"),
    ("\x1b_under\n\x1b^caret\n", "_under\n^caret\n"),
    ("one\x1b\rtwo\r", "one\ntwo\n"),  # Esc then Enter, a new line at the input line: the line break stays
    ("\x1bhello\n", "ello\n"),  # Esc takes the key that follows, as Alt with a key does
    ("hello\x1b\x1b[A world\n", "hello world\n"),  # and a whole key when it is one: Alt with an arrow
    ("\x1b\x1bOPhi\n", "hi\n"),
    ("a\x1b\x1b[1;3Ab\x1b\x1b[15~c\n", "abc\n"),  # an arrow pressed with another key held, a function key
    ("\x1b\x1b[200~pasted\x1b[201~\n", "pasted\n"),  # Esc, then a paste
    ("\x1b\x1b\x1b[Aup\n", "up\n"),  # Esc three times, then an arrow
    # Esc pressed twice takes a key of the keyboard and nothing else: a sentence stays whole,
    ("\x1b\x1bbe brief\n", "be brief\n"),
    ("\x1b\x1bOpen the README\n", "Open the README\n"),
    ("\x1b\x1b[x] done, [ ] to do\n", "[x] done, [ ] to do\n"),
    # unless it begins as an arrow or a function key does: nothing tells the two apart.
    ("\x1b\x1bOAuth works\n", "uth works\n"),
    ("\x1b\x1b[A] first\n", "] first\n"),
    ("caf\udcff au lait\n", "caf\ufffd au lait\n"),  # a byte that was no text, as Python passes it on
    ("abc\x04", "abc"),  # Ctrl+D: not text
    ("\x03\x15\x17", ""),
    ("tw\x7fo\n", "to\n"),  # Backspace where the terminal did not apply it
    ("tw\x08o\n", "to\n"),  # the other key that erases
    ("\x7f\x7fa\n\x7fb\n", "a\nb\n"),  # and it never goes back over a line break
    ("a\tb\n", "a\tb\n"),
    ("déjà vu ✓ 日本\n", "déjà vu ✓ 日本\n"),
    ("ça va\u00a0? l\u2019été\u202f!\n", "ça va\u00a0? l\u2019été\u202f!\n"),  # no-break spaces are text
    ("a\u200db\u00adc\n", "a\u200db\u00adc\n"),  # so are joiners and soft hyphens
])
def test_the_text_is_kept_and_the_keys_that_are_not_text_are_dropped(keys, text):
    assert ui.typed_text(keys) == text


@pytest.mark.parametrize("start, ends", [
    ("[", "ABCDEFGHPQRSZ~"),  # arrows, Home and End, function keys, Shift+Tab, the marks of a paste
    ("[1;5", "ABCDEFGHPQRSZ~"),  # the same with another key held
    ("O", "ABCDEFGHPQRS"),
    ("[?1", ""),  # no key of the keyboard begins so
])
def test_esc_pressed_twice_goes_with_a_key_of_the_keyboard_and_with_nothing_else(start, ends):
    """Whatever else follows two Escs is text, and stays: both Escs go, and nothing more."""
    for char in map(chr, range(0x20, 0x7f)):
        key = start + char
        assert ui.typed_text(f"a\x1b\x1b{key}b\n") == ("ab\n" if char in ends else f"a{key}b\n"), key


# ── What becomes of it ───────────────────────────────────────────────────────

@pytest.mark.parametrize("keys, may_send, expected", [
    ("then run the tests\n", True, ("then run the tests", True, "sent")),
    ("then run the tests\r", True, ("then run the tests", True, "sent")),
    ("\n\n  then run the tests  \n\n", True, ("  then run the tests  ", True, "sent")),
    ("then run the tests\n", False, ("then run the tests", False, "not answered")),
    ("one\ntwo\n", True, ("one\ntwo", False, "lines")),
    ("one\n\ntwo\n", True, ("one\n\ntwo", False, "lines")),
    ("one\ntw", True, ("one\ntw", False, "lines")),
    ("half a thou", True, ("half a thou", False, "")),
    # Nothing typed is changed. A line being typed keeps the space typed last: the next word follows it.
    ("fix the bug in ", True, ("fix the bug in ", False, "")),
    ("first line\nand the ", True, ("first line\nand the ", False, "lines")),
    ("para one\n\nlast line ", True, ("para one\n\nlast line ", False, "lines")),
    # A pasted change keeps its line of one space, and a line its two spaces at the end.
    ("@@ -1 +1 @@\n def f():\n \n-    return 1\n", True, ("@@ -1 +1 @@\n def f():\n \n-    return 1", False, "lines")),
    ("first line  \nsecond\t\n", True, ("first line  \nsecond\t", False, "lines")),
    ("hello\n ", True, ("hello", True, "sent")),  # a line begun with a space alone is not a line yet
    ("   ", True, ("", False, "")),
    ("/clear\n", True, ("/clear", False, "command")),
    ("  /undo\n", True, ("  /undo", False, "command")),
    ("/cle", True, ("/cle", False, "")),
    ("\n\n", True, ("", False, "")),
    ("", True, ("", False, "")),
    ("\x04", True, ("", False, "")),  # Ctrl+D typed ahead does not end the session
    ("fix it\x1b[D\x1b[Dthe\n", True, ("fix itthe", False, "check")),  # a correction made with an arrow key is lost
    ("abc\x15def\n", True, ("abcdef", False, "check")),  # Ctrl+U read by the input line too early
    ("ab\x7fc\n", True, ("ac", False, "check")),  # a Backspace applied here: it may not be what the terminal showed
    ("\x1bPlease stop and list the files\n", True, ("Please stop and list the files", False, "check")),
    ("line1\x1b\rline2\r", True, ("line1\nline2", False, "lines")),
    ("caf\ufffd au lait\n", True, ("caf\ufffd au lait", False, "check")),  # bytes that were no text
    ("a\x85b\n", True, ("ab", False, "check")),  # a control character of the other kind
    ("x" * 1024, True, ("x" * 1024, False, "check")),  # cut by the terminal
    ("x" * 1024 + "a short line\n", True, ("x" * 1024 + "a short line", False, "check")),
])
def test_one_plain_line_is_sent_and_anything_else_waits(monkeypatch, keys, may_send, expected):
    holding(monkeypatch, keys)
    assert ui.TypedAhead().collect(may_send) == expected


def test_what_follows_a_command_waits_for_the_input_line_after_it(monkeypatch):
    holding(monkeypatch, "/clear\nstart again\n\nfrom the tests\n")
    ahead = ui.TypedAhead()
    assert ahead.collect(True) == ("/clear", False, "command, more")
    assert ahead.collect(True) == ("start again\n\nfrom the tests", False, "rest")
    assert ahead.collect(True) == ("", False, "")
    holding(monkeypatch, "/clear\nstart again\n")  # one line after the command: still not sent by itself
    assert ahead.collect(True) == ("/clear", False, "command, more")
    assert ahead.collect(True) == ("start again", False, "rest")
    holding(monkeypatch, "/clear\nstart again\n", "from the tests\n")  # more is typed while the command runs
    assert ahead.collect(True) == ("/clear", False, "command, more")
    assert ahead.collect(True) == ("start again\nfrom the tests", False, "rest")  # on a line of its own


@pytest.mark.parametrize("taken, entered, command, waits", [
    ("/system\nbe", "/system\nbe brief please", "/system", "be brief please"),
    ("/usage\nline two\nnow fix", "/usage\nline two\nnow fix the bug", "/usage", "line two\nnow fix the bug"),
    ("/usage\nnow ", "/usage\nnow ", "/usage", "now "),  # Enter pressed on it as it was
    # The command was corrected in the input line, or given a word: it runs as it is now, and alone.
    ("/modle\nuse", "/model\nuse the short one", "/model", "use the short one"),
    ("/system\nnow fix", "/system terse\nnow fix the bug", "/system terse", "now fix the bug"),
    ("/system\nnow fix", "/system \nnow fix the bug", "/system ", "now fix the bug"),
    ("/usage\nnow fix", "\n/usage\nnow fix the bug", "/usage", "now fix the bug"),  # an empty line put in front
    ("/usage\nnow fix", " \n\t\n/usage\nnow fix the bug", "/usage", "now fix the bug"),  # or lines of blanks
    ("  /usage\nnow fix", "  /usage\nnow fix the bug", "/usage", "now fix the bug"),  # blanks before the command
])
def test_a_command_with_a_line_being_typed_behind_it_is_shown_whole_and_run_alone(
    monkeypatch, taken, entered, command, waits,
):
    """The answer ends while a message is being typed behind a command. Had the command been put in
    the input line by itself, the rest of the typing would have landed behind it, and the Enter meant
    for the message would have run the command with those words."""
    holding(monkeypatch, taken)
    ahead = ui.TypedAhead()
    assert ahead.collect(True) == (taken, False, "command, more")
    assert ahead.first_line(entered) == command  # what the input line returned: the command runs alone
    assert ahead.first_line(entered) == entered  # once: the same text entered later is left as it is
    assert ahead.collect(True) == (waits, False, "rest")
    assert ahead.collect(True) == ("", False, "")


@pytest.mark.parametrize("entered", ["/usage\n", "/usage\n  ", "/usage\n\n \n"])
def test_a_command_whose_line_behind_was_erased_there_holds_nothing_back(monkeypatch, entered):
    """In the input line the user erased what was being typed behind the command: nothing waits
    behind it, and a line typed while the command runs is sent like any other."""
    holding(monkeypatch, "/usage\nnow", "then run the tests\n")
    ahead = ui.TypedAhead()
    assert ahead.collect(True) == ("/usage\nnow", False, "command, more")
    assert ahead.first_line(entered) == "/usage" and ahead.kept == ""
    assert ahead.collect(True) == ("then run the tests", True, "sent")


@pytest.mark.parametrize("entered", [
    "/usage\nnow fix the bug",
    "/usage\nnow fix the bug\n",  # an empty line was left at the end, in the input line
    "/usage\n\nnow fix the bug\n\n",
])
def test_what_is_typed_while_that_command_runs_follows_the_line_that_waited(monkeypatch, entered):
    """On a line of its own, and with no empty line that nobody typed between the two."""
    holding(monkeypatch, "/usage\nnow", "and the tests\n")
    ahead = ui.TypedAhead()
    ahead.collect(True)
    assert ahead.first_line(entered) == "/usage"
    assert ahead.collect(True) == ("now fix the bug\nand the tests", False, "rest")


def test_what_the_input_line_returns_is_left_as_it_is_otherwise(monkeypatch):
    ahead = ui.TypedAhead()
    assert ahead.first_line("/system a\nb") == "/system a\nb"  # typed there, with a new line in it
    for entered in ("be brief\nplease", "be brief please", "/system be brief"):
        # The command was taken out there, or all of it made one line: nothing to split.
        holding(monkeypatch, "/system\nbe")
        ahead.collect(True)
        assert ahead.first_line(entered) == entered
        assert ahead.collect(True) == ("", False, "")
    holding(monkeypatch, "/system\nbe")
    ahead.collect(True)
    ahead.forget()  # Ctrl+C at that input line
    assert ahead.first_line("/system\nbe brief") == "/system\nbe brief" and ahead.kept == ""


def test_what_was_typed_before_a_question_is_kept_and_never_sent_by_itself(monkeypatch):
    holding(monkeypatch, "then run the tests\n", "and half a li", "ne\n")
    ahead = ui.TypedAhead()
    ahead.keep(("y", "n"))
    ahead.keep(("y", "n"))
    assert "not its answer" in shown() and "then run the tests" in shown() and "and half a li" in shown()
    # The pieces of one line stay one line.
    assert ahead.collect(True) == ("then run the tests\nand half a line", False, "question")
    assert ahead.collect(True) == ("", False, "")


def test_what_was_typed_is_shown_as_it_is_and_cut_when_long(monkeypatch):
    holding(
        monkeypatch, "[bold]not a style[/bold] " + "x" * 80 + "\nsecond line\nthird\n",
        "use :warning: and a[:x:] here, 3.14 times\n",
    )
    ahead = ui.TypedAhead()
    ahead.keep()
    assert "[bold]not a style[/bold] " + "x" * 35 + "… (+2 lines)" in shown()  # 60 characters of the first line
    ahead.keep()
    assert "kept for the input line: use :warning: and a[:x:] here, 3.14 times" in shown()  # no picture for a name
    for keys, note in (
        ("C:\\\nmore\n", "kept for the input line: C:\\ (+1 line)"),  # one backslash at the end of a line
        ("a\\\\\n", "kept for the input line: a\\\\\n"),  # and two
        ("ends with \\[\nmore\n", "kept for the input line: ends with \\[ (+1 line)"),
    ):
        holding(monkeypatch, keys)
        ahead.keep()
        assert note in shown()


@pytest.mark.parametrize("keys", ["\n", "\n\n\n", "  \n"])
def test_enter_pressed_for_nothing_before_a_question_says_nothing(monkeypatch, keys):
    holding(monkeypatch, keys)
    ahead = ui.TypedAhead()
    ahead.keep(("y", "n"))
    assert shown() == "" and ahead.kept == ""


@pytest.mark.parametrize("keys", ["y\n", "\nn\n", "A\n", "p"])
def test_an_answer_typed_before_its_question_neither_counts_nor_becomes_a_message(monkeypatch, keys):
    holding(monkeypatch, keys)
    ahead = ui.TypedAhead()
    ahead.keep(("y", "n", "a", "p"))
    assert "What you typed before this question was discarded." in shown()
    assert ahead.collect(True) == ("", False, "")


def test_a_letter_that_ends_a_line_begun_before_is_not_taken_for_an_early_answer(monkeypatch):
    """Two questions in one turn: "the sk" was kept at the first, and "y" and Enter come before the second."""
    holding(monkeypatch, "the sk", "y\n")
    ahead = ui.TypedAhead()
    ahead.keep(("y", "n"))
    ahead.keep(("y", "n"))
    assert "discarded" not in shown() and "kept for the input line: y" in shown()
    assert ahead.collect(True) == ("the sky", False, "question")


def test_enter_alone_still_ends_a_line_begun_before(monkeypatch):
    holding(monkeypatch, "hello wor", "\n", "next\n")
    ahead = ui.TypedAhead()
    for _ in range(3):
        ahead.keep(("y", "n"))
    assert ahead.collect(True) == ("hello wor\nnext", False, "question")


def test_enter_alone_behind_a_whole_line_adds_no_empty_line(monkeypatch):
    holding(monkeypatch, "abc\n", "\n", "\n\n", "def\n")
    ahead = ui.TypedAhead()
    for _ in range(4):
        ahead.keep(("y", "n"))
    assert ahead.collect(True) == ("abc\ndef", False, "question")


@pytest.mark.parametrize("takes, text", [
    (("hello", " ", "world\n"), "hello world"),  # the space between two words, taken by itself
    (("a", "\t", "b\n"), "a\tb"),
    (("def f():\n", "    ", "return 1\n"), "def f():\n    return 1"),  # the start of a line
    (("abc", " ", "y\n"), "abc y"),  # "y" goes on with the line begun
])
def test_blanks_typed_by_themselves_belong_to_what_is_kept_already(monkeypatch, takes, text):
    """Several questions in one turn, and a take that falls on nothing but a space."""
    holding(monkeypatch, *takes)
    ahead = ui.TypedAhead()
    for _ in takes:
        ahead.keep(("y", "n"))
    assert "discarded" not in shown() and ahead.collect(True) == (text, False, "question")


def test_blanks_alone_begin_no_line_and_keep_nothing_by_themselves(monkeypatch):
    holding(monkeypatch, "  ", "abc\n", " ", "y\n")
    ahead = ui.TypedAhead()
    ahead.keep(("y", "n"))
    assert ahead.kept == ""  # nothing is kept yet: blanks alone are nothing
    for _ in range(3):
        ahead.keep(("y", "n"))
    # "y" was typed on a line of its own, behind a space: an answer typed too early, as without the space.
    assert "What you typed before this question was discarded." in shown()
    assert ahead.collect(True) == ("abc", False, "question")


@pytest.mark.parametrize("behind", [" ", " \n", "\n \n"])
def test_a_space_right_behind_an_answer_goes_with_the_line_begun_before_the_question(monkeypatch, behind):
    """Enter pressed again right behind an answer is nothing: it ends no line either."""
    holding(monkeypatch, "hello", behind, "world\n")
    ahead = ui.TypedAhead()
    ahead.keep(("y", "n"))
    assert ahead.keep_behind() == ""  # the answer stands: nothing but a blank followed it
    assert ahead.collect(True) == ("hello world", False, "question")


def test_blanks_right_behind_an_answer_begin_the_next_line_of_what_is_kept(monkeypatch):
    holding(monkeypatch, "def f():\n", "    ", "return 1\n")
    ahead = ui.TypedAhead()
    ahead.keep(("y", "n"))
    assert ahead.keep_behind() == ""
    assert ahead.collect(True) == ("def f():\n    return 1", False, "question")


@pytest.mark.parametrize("before_the_question, waits, why", [
    (" ", "start again", "rest"),  # blanks alone say nothing of their own
    ("and more\n", "start again\nand more", "question"),
])
def test_blanks_typed_before_a_question_leave_what_follows_a_command_its_reason(
    monkeypatch, before_the_question, waits, why,
):
    """A command that asks a question was run from the input line, with a message waiting behind it."""
    holding(monkeypatch, "/setup\nstart again\n", before_the_question)
    ahead = ui.TypedAhead()
    assert ahead.collect(True) == ("/setup", False, "command, more")
    ahead.keep()
    assert ahead.collect(True) == (waits, False, why)


@pytest.mark.parametrize("early", ["\x1b[A", "\x1b", "\x01", "\x1b[Ay\n", "\x1b[30;1R"])
def test_a_key_that_is_not_text_typed_before_a_question_does_not_hold_back_what_is_typed_later(monkeypatch, early):
    """An arrow key pressed while the model works is dropped, and nothing of it stays: a plain line
    typed once the question is answered is sent like any other."""
    holding(monkeypatch, early, "", "then run the tests\n")
    ahead = ui.TypedAhead()
    ahead.keep(("y", "n"))
    assert ahead.keep_behind() == "" and ahead.kept == ""
    assert ahead.collect(True) == ("then run the tests", True, "sent")


@pytest.mark.parametrize("line, behind, verdict, kept", [
    # Behind a line that read as an answer: the line said nothing of its own, only what follows is kept.
    (None, "the rest of a paste\n", "behind", "the rest of a paste\n"),
    # Behind a line that was no answer: the line is text too.
    ("a first pasted line", "a second one\n", "kept", "a first pasted line\na second one\n"),
    ("", "more\n", "kept", "\nmore\n"),
    ("\x1b[200~first", "second\x1b[201~\n", "kept", "first\nsecond\n"),  # with the marks of a paste around it
    ("caf\udcff", "au lait\n", "kept", "caf\ufffd\nau lait\n"),  # a byte that was no text in the line read
    # A terminal's string that is not ended hides nothing of the text behind it.
    (None, "\x1b]0;copied from a log\nsecond pasted line\n", "behind", "]0;copied from a log\nsecond pasted line\n"),
])
def test_text_right_behind_a_line_read_at_a_question_is_kept(monkeypatch, line, behind, verdict, kept):
    waits = []
    monkeypatch.setattr(ui, "_take", lambda wait=0: (waits.append(wait) or behind, True, False))
    ahead = ui.TypedAhead()
    assert ahead.keep_behind(line) == verdict and (ahead.kept, ahead.why) == (kept, "question")
    assert waits == [ui.TAKE_QUIET]  # the look behind a line waits: text may come a line at a time


def test_what_is_kept_behind_a_line_comes_after_what_was_kept_before_the_question(monkeypatch):
    holding(monkeypatch, "typed before\n", "pasted behind\n")
    ahead = ui.TypedAhead()
    ahead.keep(("y", "n"))
    assert ahead.keep_behind("a pasted line") == "kept"
    assert ahead.collect(True) == ("typed before\na pasted line\npasted behind", False, "question")


@pytest.mark.parametrize("behind", ["", "\n", "  \n\n"])
def test_enter_pressed_again_behind_a_line_is_nothing_to_keep(monkeypatch, behind):
    holding(monkeypatch, behind)
    ahead = ui.TypedAhead()
    assert ahead.keep_behind("x") == "" and ahead.kept == ""


@pytest.mark.parametrize("behind", ["\x1b[A", "\x01", "\x1b[201~", "\x01\x02\x05", ("\n\n", True)])
def test_keys_that_are_not_text_right_behind_a_line_still_mean_it_is_no_answer(monkeypatch, behind):
    """As in 0.17.2, an answer counts only when nothing at all follows it: what followed is judged
    as the keyboard sent it, before the keys that are not text are left out. Nothing is kept of
    those, and no later line is held back for them."""
    holding(monkeypatch, behind)
    ahead = ui.TypedAhead()
    assert ahead.keep_behind() == "keys" and ahead.kept == ""
    holding(monkeypatch, behind)
    assert ahead.keep_behind("x") == "keys" and ahead.kept == ""


@pytest.mark.parametrize("could_be_read, emptied", [(True, 0), (False, 1)])
def test_before_a_question_the_terminal_is_emptied_only_where_it_could_not_be_read(
    monkeypatch, could_be_read, emptied,
):
    """Where the terminal was read and left quiet, what comes next is for the answer: nothing is
    thrown away unseen. Where it was not, a Windows console or a terminal that cannot be read, it
    is emptied as before. What a take did give is kept either way."""
    calls = []
    monkeypatch.setattr(ui, "_take", lambda wait=0: ("then run the tests\n", could_be_read, False))
    monkeypatch.setattr(ui, "discard_typed_ahead", lambda: calls.append("emptied"))
    ui.before_question(("y", "n"))
    assert len(calls) == emptied
    assert (ui.typed_ahead.kept, ui.typed_ahead.why) == ("then run the tests\n", "question")


@pytest.mark.parametrize("taken, expected", [
    (("then run the te", True), ("then run the te", False, "cut")),
    (("one\ntwo\nthr", True), ("one\ntwo\nthr", False, "cut")),
    (("then run the tests\n", True), ("then run the tests", False, "cut")),  # never sent by itself
    (("\n\n\n", True), ("", False, "")),
])
def test_text_of_which_a_take_kept_only_the_start_waits_and_the_user_is_told(monkeypatch, taken, expected):
    holding(monkeypatch, taken)
    assert ui.TypedAhead().collect(True) == expected


def test_text_cut_before_a_question_is_said_to_be_cut_there_and_at_the_input_line(monkeypatch):
    holding(monkeypatch, ("one\ntwo\nthr", True))
    ahead = ui.TypedAhead()
    ahead.keep(("y", "n"))
    assert "kept for the input line, only its start: it was very long: one (+2 lines)" in shown()
    assert ahead.collect(True) == ("one\ntwo\nthr", False, "cut")


@pytest.mark.parametrize("line, verdict", [(None, "behind, cut"), ("a pasted line", "kept, cut")])
def test_text_cut_behind_a_line_is_said_to_be_cut_there_and_at_the_input_line(monkeypatch, line, verdict):
    holding(monkeypatch, ("more of the pa", True))
    ahead = ui.TypedAhead()
    assert ahead.keep_behind(line) == verdict
    assert "Only its start is kept: it was very long." in ui._NOT_AN_ANSWER[verdict]
    assert ahead.collect(True)[1:] == (False, "cut")


@pytest.mark.parametrize("why, said", [
    ("sent", "Typed ahead, sent now:"),
    ("question", "it was typed before or at a question"),
    ("rest", "it follows a command"),
    ("lines", "several lines make one message"),
    ("command", "a command is not run by itself"),
    ("command, more", "Enter runs it, and what you typed after it comes next; Ctrl+C drops both"),
    ("check", "check it"),
    ("cut", "only its start was kept, check it"),
    ("not answered", "the answer before it did not end normally"),
])
def test_the_line_above_the_input_line_says_why(why, said):
    ui.print_typed_ahead(why)
    assert said in shown() and ("not sent" in shown()) == (why != "sent")


def test_nothing_typed_and_nothing_is_said():
    ui.print_typed_ahead("")
    assert shown() == ""


def test_the_help_says_where_typing_ahead_applies():
    ui.print_help()
    assert "Typing ahead" in shown() and "(macOS, Linux; not in a dumb terminal)" in shown()


# ── Where none of it applies ─────────────────────────────────────────────────

def parsed(keys: str) -> list:
    """The keys as the input line itself reads them from a terminal."""
    from prompt_toolkit.input.vt100_parser import Vt100Parser

    presses = []
    parser = Vt100Parser(presses.append)
    parser.feed(keys)
    parser.flush()
    return presses


def read_too_early(keys: str):
    """Put keys where the input line keeps what it read too early. Returns what tells what is left there."""
    from prompt_toolkit.application.current import get_app_session
    from prompt_toolkit.input.typeahead import get_typeahead, store_typeahead

    source = get_app_session().input
    get_typeahead(source)  # whatever another test left
    store_typeahead(source, parsed(keys))
    return lambda: "".join(press.data for press in get_typeahead(source))


def test_the_input_line_of_a_test_has_no_keyboard_of_the_machine():
    """What the suite gives every test (tests/conftest.py): a session of its own for the input line,
    with an input that reads nothing, so that the store of keys read too early, which these tests
    fill, is never the one of a real console."""
    import contextvars

    from prompt_toolkit.application.current import get_app_session
    from prompt_toolkit.input import DummyInput

    of_the_whole_run = contextvars.Context().run(get_app_session)  # the one a test would have without that
    assert get_app_session() is not of_the_whole_run and isinstance(get_app_session().input, DummyInput)


def test_the_keys_a_test_left_for_the_input_line_go_with_it():
    """Each test has an input of its own, and what it left in that input's store is not there for
    a later test that happens to be given the same store."""
    from prompt_toolkit.input.typeahead import get_typeahead, store_typeahead

    from .conftest import an_input_line_without_a_keyboard

    with an_input_line_without_a_keyboard() as first:
        store_typeahead(first.input, parsed("left by a test\r"))
    with an_input_line_without_a_keyboard() as second:
        assert second.input is not first.input
    assert get_typeahead(first.input) == []
    with pytest.raises(RuntimeError), an_input_line_without_a_keyboard() as third:
        store_typeahead(third.input, parsed("left by a test that failed\r"))
        raise RuntimeError
    assert get_typeahead(third.input) == []


def test_nothing_is_taken_from_an_input_that_is_not_a_terminal(monkeypatch):
    """A pipe holds what was written to be read in turn: also what the input line read too early."""
    monkeypatch.setattr(sys, "stdin", io.StringIO("first\nsecond\n"))
    left = read_too_early("second\r")
    ahead = ui.TypedAhead()
    ahead.keep(("y", "n"))
    assert ahead.keep_behind("x") == "" and ahead.collect(True) == ("", False, "")
    assert shown() == "" and sys.stdin.read() == "first\nsecond\n" and left() == "second\r"


class Keyboard(io.StringIO):
    """An input that says it is a terminal, with nothing behind it that could be taken."""

    def isatty(self):
        return True


def test_on_windows_nothing_is_taken_and_what_the_input_line_read_too_early_stays_there(monkeypatch):
    monkeypatch.setattr(ui, "ON_WINDOWS", True)
    monkeypatch.setattr(sys, "stdin", Keyboard(""))
    left = read_too_early("second\r")
    ahead = ui.TypedAhead()
    assert ahead.keep(("y", "n")) is False  # so the console is emptied, as before
    assert ahead.keep_behind("x") == "" and ahead.collect(True) == ("", False, "")
    assert shown() == "" and left() == "second\r"


def test_bytes_that_were_no_text_among_the_keys_read_too_early_can_be_shown(monkeypatch):
    """The input line passes such bytes on in a form that no terminal can print: left so, the note
    at the next question would end the session. They become the mark the terminal's own text has."""
    as_a_terminal_writes = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    monkeypatch.setattr(ui, "console", Console(file=as_a_terminal_writes, width=200))
    monkeypatch.setattr(ui, "ON_WINDOWS", False)
    monkeypatch.setattr(sys, "stdin", Keyboard(""))
    read_too_early("caf\udcff au lait\r")
    ahead = ui.TypedAhead()
    ahead.keep(("y", "n"))
    ui.console.print("and what is printed next")
    as_a_terminal_writes.flush()
    printed = as_a_terminal_writes.buffer.getvalue().decode("utf-8")
    assert "kept for the input line: caf\ufffd au lait" in printed and "and what is printed next" in printed
    assert ahead.collect(True) == ("caf\ufffd au lait", False, "question")


def test_a_line_with_bytes_that_were_no_text_is_not_sent_by_itself(monkeypatch):
    monkeypatch.setattr(ui, "ON_WINDOWS", False)
    monkeypatch.setattr(sys, "stdin", Keyboard(""))
    read_too_early("caf\udcff au lait\r")
    assert ui.TypedAhead().collect(True) == ("caf\ufffd au lait", False, "check")


def test_two_marks_of_the_input_line_itself_are_not_keys(monkeypatch):
    from prompt_toolkit.application.current import get_app_session
    from prompt_toolkit.input.typeahead import get_typeahead, store_typeahead
    from prompt_toolkit.key_binding import key_processor
    from prompt_toolkit.keys import Keys

    monkeypatch.setattr(ui, "ON_WINDOWS", False)
    monkeypatch.setattr(sys, "stdin", Keyboard(""))
    press = key_processor.KeyPress
    end_of_a_wait = getattr(key_processor, "_Flush", press("?", data="_Flush"))
    source = get_app_session().input
    get_typeahead(source)
    store_typeahead(source, [press("a"), end_of_a_wait, press(Keys.SIGINT), press("b"), press("?")])
    assert ui._read_too_early() == "ab?"  # a question mark typed by the user is a key like another


def test_in_a_dumb_terminal_a_terminal_that_could_not_be_read_is_emptied_all_the_same(monkeypatch):
    emptied = []
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.setattr(ui, "_take", lambda wait=0: ("", False, False))
    monkeypatch.setattr(ui, "discard_typed_ahead", lambda: emptied.append(True))
    ui.before_question(("y", "n"))
    assert emptied == [True]


@POSIX
@pytest.mark.parametrize("term", ["dumb", "unknown"])
def test_in_a_terminal_that_says_it_is_dumb_nothing_is_kept_and_the_input_line_reads_for_itself(monkeypatch, term):
    """The console of some editors: the input line is a plain prompt there, which neither shows a text
    it is given nor sends it. So nothing is taken for it, and what was typed before a question is
    dropped without a word, as before."""
    import pty

    monkeypatch.setenv("TERM", term)
    master, slave = pty.openpty()
    try:
        monkeypatch.setattr(sys, "stdin", os.fdopen(slave, "r", encoding="utf-8", closefd=False))
        left = read_too_early("read too early\r")
        ahead = ui.TypedAhead()
        os.write(master, b"typed before the question\n")
        assert select.select([slave], [], [], 5)[0], "the terminal never received what was typed"
        assert ahead.keep(("y", "n")) is True and (ahead.kept, shown()) == ("", "")  # taken, and dropped
        os.write(master, b"right behind the answer\n")
        assert select.select([slave], [], [], 5)[0]
        assert ahead.keep_behind() == "discarded" and ahead.kept == ""
        os.write(master, b"typed during the answer\n")
        assert select.select([slave], [], [], 5)[0]
        assert ahead.collect(True) == ("", False, "")
        assert select.select([slave], [], [], 5)[0], "what was typed is no longer in the terminal"
        assert sys.stdin.readline() == "typed during the answer\n"  # left for the plain prompt
        assert left() == "read too early\r"
    finally:
        os.close(master)
        os.close(slave)


@POSIX
def test_keys_the_input_line_read_too_early_come_before_those_in_the_terminal(monkeypatch):
    import pty

    master, slave = pty.openpty()
    try:
        monkeypatch.setattr(sys, "stdin", os.fdopen(slave, "r", encoding="utf-8", closefd=False))
        left = read_too_early("two\r\x1b[200~pasted\rtext\x1b[201~")  # Enter and a paste, as the input line reads them
        os.write(master, b"three\n")
        assert select.select([slave], [], [], 5)[0], "the terminal never received what was typed"
        assert ui.TypedAhead().collect(True) == ("two\npasted\ntextthree", False, "lines")
        assert left() == ""
    finally:
        os.close(master)
        os.close(slave)


@POSIX
def test_one_line_of_which_a_take_kept_only_the_start_is_not_sent_by_itself(monkeypatch):
    """One plain line ended with Enter is what gets sent by itself: not when more of it came than
    a take keeps. What is left of it waits in the input line, and the line above it says it was cut."""
    import pty

    master, slave = pty.openpty()
    try:
        monkeypatch.setattr(sys, "stdin", os.fdopen(slave, "r", encoding="utf-8", closefd=False))
        monkeypatch.setattr(ui, "TAKE_BYTES", 12)
        os.write(master, b"then run the tests\n")
        assert select.select([slave], [], [], 5)[0], "the terminal never received what was typed"
        assert ui.TypedAhead().collect(True) == ("then run the", False, "cut")
    finally:
        os.close(master)
        os.close(slave)


THE_INPUT_LINE = """
import sys
from terminallm import ui
text, send_now, why = ui.typed_ahead.collect(True)
ui.print_typed_ahead(why)
line = ui.get_prompt_session(None).prompt("ask> ", default=text, accept_default=send_now)
open(sys.argv[1], "w", encoding="utf-8").write(repr((text, send_now, why, line)))
"""


@POSIX
@pytest.mark.parametrize("term, collected, returned", [
    # An ordinary terminal: the line is taken, and the input line sends it by itself.
    ("xterm-256color", ("then run the tests", True, "sent"), "then run the tests"),
    # One that says it is dumb: nothing is taken, and the plain prompt reads the line itself.
    ("dumb", ("", False, ""), "then run the tests"),
    ("unknown", ("", False, ""), "then run the tests"),
])
def test_the_real_input_line_sends_a_line_typed_ahead(tmp_path, term, collected, returned):
    """The other session tests stand in for the input line. Here it is the real one, in a program
    of its own on a pseudo-terminal: the line typed before it is shown must be what it returns,
    with nobody pressing a key."""
    import pty

    master, slave = pty.openpty()
    result = tmp_path / "returned.txt"
    paths = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.environ.get("PYTHONPATH")]
    setting = dict(os.environ, TERM=term, PYTHONPATH=os.pathsep.join(filter(None, paths)))  # this code first
    os.write(master, b"then run the tests\n")  # typed ahead: in the terminal before the program looks
    child = subprocess.Popen(
        [sys.executable, "-c", THE_INPUT_LINE, str(result)], stdin=slave, stdout=slave, stderr=slave, env=setting,
        start_new_session=True,
    )
    os.close(slave)
    seen, limit = b"", time.monotonic() + 30
    try:
        while child.poll() is None and time.monotonic() < limit:
            if select.select([master], [], [], 0.05)[0]:
                try:
                    seen += os.read(master, 65536)
                    while b"\x1b[6n" in seen:  # as a terminal does, say where the cursor is when asked
                        seen = seen.replace(b"\x1b[6n", b"", 1)
                        os.write(master, b"\x1b[1;1R")
                except OSError:
                    break  # the program is ending, and its terminal goes a moment before it does
        try:
            child.wait(timeout=max(1.0, limit - time.monotonic()))
        except subprocess.TimeoutExpired:
            pytest.fail(f"the input line was left waiting; on screen: {seen[-400:]!r}")
    finally:
        if child.poll() is None:
            child.kill()
        child.wait()
        os.close(master)
    assert result.exists(), f"the program ended before its input line returned; on screen: {seen[-400:]!r}"
    assert result.read_text(encoding="utf-8") == repr((*collected, returned)), seen[-400:]


# ── The session ──────────────────────────────────────────────────────────────

class InputLine:
    """Stands in for the prompt: what the user does at each input line, and what each one held."""

    def __init__(self, *lines):
        self.lines, self.held, self.sent_by_itself = list(lines), [], []

    def prompt(self, *args, default="", accept_default=False, **kwargs):
        self.held.append(default)
        if accept_default:
            self.sent_by_itself.append(default)
            return default
        if not self.lines:
            raise EOFError
        line = self.lines.pop(0)
        if line is KeyboardInterrupt:
            raise KeyboardInterrupt
        return default if line is None else line  # None: Enter on what the line holds


def session(monkeypatch, make_client, tmp_path, script, line, takes, **settings):
    """An interactive session: `takes` is what the terminal holds each time the tool looks."""
    monkeypatch.chdir(tmp_path)
    client, runtime = make_client(script)
    client.check_credentials = lambda: (True, "test credentials")
    monkeypatch.setattr(cli, "BedrockClient", lambda cfg: client)
    monkeypatch.setattr(ui, "get_prompt_session", lambda completer, **how: line)
    left = holding(monkeypatch, *takes)
    states = []
    real = cli.AppState
    monkeypatch.setattr(cli, "AppState", lambda *a, **k: states.append(real(*a, **k)) or states[-1])
    assert cli.run_interactive(dict(DEFAULT_CONFIG, memory_enabled=False, **settings), {}, resume=False) == 0
    assert_valid_history(states[0].agent.messages)
    assert left == [], "the tool looked at the keyboard fewer times than the test expects"
    received = [
        [b["text"] for b in r["messages"][-1]["content"] if "text" in b] for r in runtime.requests
    ]
    return [texts[-1] for texts in received if texts], shown(), states[0]


def answering(monkeypatch, *answers) -> list:
    """What is answered at each approval question, in turn. A question asked once more than the
    test expects fails the tool call it is asked for, where a stand-in that always answers could
    go round for ever."""
    left = list(answers)
    monkeypatch.setattr(Prompt, "ask", lambda *args, **kwargs: left.pop(0))
    return left


ANSWER = ([{"text": "Done."}], "end_turn")
WRITE_A_NOTE = ([tool_use("write_file", {"path": "note.txt", "content": "written\n"})], "tool_use")


def test_a_line_typed_during_an_answer_is_sent_when_the_answer_is_finished(monkeypatch, make_client, tmp_path):
    line = InputLine("first message")
    received, said, _ = session(
        monkeypatch, make_client, tmp_path, [ANSWER, ANSWER], line, ["", "then run the tests\n"],
    )
    assert received == ["first message", "then run the tests"]
    assert line.sent_by_itself == ["then run the tests"]  # through the input line, where the user sees it go
    assert said.count("Typed ahead, sent now:") == 1


def test_an_answer_that_ends_on_a_stop_sequence_ended_normally_too(monkeypatch, make_client, tmp_path):
    line = InputLine("first message")
    received, _, _ = session(
        monkeypatch, make_client, tmp_path, [([{"text": "Done."}], "stop_sequence"), ANSWER], line,
        ["", "then run the tests\n"],
    )
    assert received == ["first message", "then run the tests"] and line.sent_by_itself == ["then run the tests"]


def test_each_answer_sends_at_most_one_line(monkeypatch, make_client, tmp_path):
    line = InputLine("first message")
    received, _, _ = session(
        monkeypatch, make_client, tmp_path, [ANSWER, ANSWER, ANSWER], line, ["", "second\n", "third\n"],
    )
    assert received == ["first message", "second", "third"]


def test_a_line_typed_before_the_first_input_line_or_after_a_command_is_sent_as_before(
    monkeypatch, make_client, tmp_path,
):
    line = InputLine("/usage")
    received, _, _ = session(
        monkeypatch, make_client, tmp_path, [ANSWER, ANSWER], line, ["typed while it started\n", "", "hello there\n"],
    )
    assert received == ["typed while it started", "hello there"] and line.sent_by_itself == received


def test_a_line_being_typed_when_the_answer_ends_goes_on_in_the_input_line_with_its_last_space(
    monkeypatch, make_client, tmp_path,
):
    line = InputLine("first message", "fix the bug in calc.py")  # the user goes on typing, then Enter
    received, said, _ = session(monkeypatch, make_client, tmp_path, [ANSWER, ANSWER], line, ["", "fix the bug in "])
    assert line.held == ["", "fix the bug in ", ""] and "Typed ahead" not in said
    assert received == ["first message", "fix the bug in calc.py"]


def test_several_lines_wait_in_the_input_line_and_make_one_message(monkeypatch, make_client, tmp_path):
    paste = "".join(f"line {n}\n" for n in range(1, 21))
    line = InputLine("first message", None)
    received, said, _ = session(monkeypatch, make_client, tmp_path, [ANSWER, ANSWER], line, ["", paste])
    assert line.held[1] == paste.strip() and "several lines make one message" in said
    assert received == ["first message", paste.strip()]  # one message, one model call: not twenty


def test_several_lines_left_alone_are_never_sent(monkeypatch, make_client, tmp_path):
    line = InputLine("first message")  # then the end of input: the user never pressed Enter
    received, _, _ = session(monkeypatch, make_client, tmp_path, [ANSWER], line, ["", "one\ntwo\n"])
    assert received == ["first message"] and line.held == ["", "one\ntwo"] and line.sent_by_itself == []


@pytest.mark.parametrize("command", ["/clear", "/undo", "/exit", "/resume 2", "/deploy now"])
def test_a_command_typed_during_an_answer_is_not_run_by_itself(monkeypatch, make_client, tmp_path, command):
    ran = []
    real = cli.handle_command
    monkeypatch.setattr(cli, "handle_command", lambda cmd, *a: ran.append(cmd) or real(cmd, *a))
    line = InputLine("first message")
    received, said, state = session(monkeypatch, make_client, tmp_path, [ANSWER], line, ["", command + "\n"])
    assert ran == [] and line.held == ["", command] and "a command is not run by itself" in said
    assert received == ["first message"] and len(state.agent.messages) == 2


def test_enter_runs_the_command_that_waited_and_what_followed_it_waits_in_turn(monkeypatch, make_client, tmp_path):
    line = InputLine("first message", None, None)
    received, said, state = session(
        monkeypatch, make_client, tmp_path, [ANSWER, ANSWER], line, ["", "/clear\nstart again\n"],
    )
    assert line.held[1:3] == ["/clear", "start again"] and "Conversation cleared." in said
    assert "what you typed after it comes next" in said and "it follows a command" in said
    assert received == ["first message", "start again"] and len(state.agent.messages) == 2


@pytest.mark.parametrize("entered, meanwhile, waits", [
    ("/usage\nnow fix the bug", "", "now fix the bug"),
    (" \n/usage\nnow fix the bug", "", "now fix the bug"),  # a line of blanks was put in front of the command there
    ("/usage\nnow fix the bug", "and the tests\n", "now fix the bug\nand the tests"),  # typed while the command ran
])
def test_a_message_being_typed_behind_a_command_is_not_given_to_the_command(
    monkeypatch, make_client, tmp_path, entered, meanwhile, waits,
):
    """"/usage" and Enter, then "now fix" was typed when the answer ended; the user goes on with
    " the bug" and Enter. The command runs as it was typed, and the message waits whole."""
    ran = []
    real = cli.handle_command
    monkeypatch.setattr(cli, "handle_command", lambda cmd, *a: ran.append(cmd) or real(cmd, *a))
    line = InputLine("first message", entered, None)
    received, said, _ = session(
        monkeypatch, make_client, tmp_path, [ANSWER, ANSWER], line,
        # at start-up; after the first answer; after the command
        ["", "/usage\nnow fix", meanwhile],
    )
    assert ran == ["/usage"] and line.held[1:3] == ["/usage\nnow fix", waits]
    assert received == ["first message", waits] and line.sent_by_itself == []


def test_ctrl_c_at_the_input_line_drops_everything_that_waited(monkeypatch, make_client, tmp_path):
    line = InputLine("first message", KeyboardInterrupt)
    received, _, _ = session(monkeypatch, make_client, tmp_path, [ANSWER], line, ["", "/clear\nstart again\n"])
    assert line.held == ["", "/clear", ""] and received == ["first message"]


def throttled():
    return ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "ConverseStream")


@pytest.mark.parametrize("script, settings", [
    ([throttled()], {}),  # the model call fails
    ([([{"text": "I cannot help with that."}], "guardrail_intervened")], {}),  # withheld
    ([([{"text": "I cannot help with that."}], "content_filtered")], {}),
    ([([{"text": "Half an ans"}], "max_tokens")], {}),  # cut at the output limit
    ([([{"text": ""}], "end_turn")], {}),  # nothing said
    ([([tool_use("list_dir", {"path": "."})], "tool_use")], {"max_turns": 1}),  # the step limit
    ([KeyboardInterrupt()], {}),  # Ctrl+C, and a line the input line had read too early
])
def test_nothing_is_sent_by_itself_after_an_answer_that_did_not_end_normally(
    monkeypatch, make_client, tmp_path, script, settings,
):
    line = InputLine("first message")
    received, said, _ = session(
        monkeypatch, make_client, tmp_path, script, line, ["", "now commit it\n"], **settings,
    )
    assert received == ["first message"] and line.held == ["", "now commit it"] and line.sent_by_itself == []
    assert "the answer before it did not end normally" in said


def test_the_turn_after_a_failed_one_sends_again(monkeypatch, make_client, tmp_path):
    line = InputLine("first message", None)
    received, _, _ = session(
        monkeypatch, make_client, tmp_path, [throttled(), ANSWER, ANSWER], line, ["", "again\n", "and then this\n"],
    )
    assert received == ["first message", "again", "and then this"] and line.sent_by_itself == ["and then this"]


def test_a_failed_turn_holds_back_only_what_was_typed_during_it(monkeypatch, make_client, tmp_path):
    """After the failure the user runs a command: a line typed behind that command is sent as usual."""
    line = InputLine("first message", "/usage")
    received, _, _ = session(
        monkeypatch, make_client, tmp_path, [throttled(), ANSWER], line,
        # at start-up; after the turn that failed; after /usage
        ["", "", "hello there\n"],
    )
    assert received == ["first message", "hello there"] and line.sent_by_itself == ["hello there"]


def test_a_line_typed_before_a_question_of_the_turn_waits_in_the_input_line(monkeypatch, make_client, tmp_path):
    """The file change is accepted, the turn goes on to its end, and the line is still not sent by itself."""
    answering(monkeypatch, "y")
    line = InputLine("write a note")
    received, said, _ = session(
        monkeypatch, make_client, tmp_path, [WRITE_A_NOTE, ANSWER], line,
        # at start-up; before the question; right behind its answer; after the turn's answer
        ["", "then run the tests\n", "", "and the linter\n"],
    )
    assert (tmp_path / "note.txt").exists() and received == ["write a note"]
    assert line.held == ["", "then run the tests\nand the linter"] and line.sent_by_itself == []
    assert "not its answer, kept for the input line: then run the tests" in said
    assert "it was typed before or at a question" in said


def test_ctrl_c_at_a_question_gives_back_what_was_kept_before_it(monkeypatch, make_client, tmp_path):
    def ctrl_c(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(Prompt, "ask", ctrl_c)
    line = InputLine("write a note")
    received, said, _ = session(monkeypatch, make_client, tmp_path, [WRITE_A_NOTE], line, ["", "then run the tests\n"])
    assert line.held == ["", "then run the tests"] and line.sent_by_itself == []  # it was promised: it is there
    assert "Interrupted." in said and not (tmp_path / "note.txt").exists()


def test_an_answer_with_text_right_behind_it_does_not_count_and_the_text_is_kept(monkeypatch, make_client, tmp_path):
    """A line of a paste was read as the answer: the question is asked again, the text is kept."""
    answers = ["y", "n"]
    monkeypatch.setattr(Prompt, "ask", lambda *args, **kwargs: answers.pop(0))
    line = InputLine("write a note")
    received, said, _ = session(
        monkeypatch, make_client, tmp_path, [WRITE_A_NOTE, ANSWER], line,
        # at start-up; before the question; behind "y"; before it is asked again; behind "n"; after the turn
        ["", "", "the rest of a paste\n", "", "", ""],
    )
    assert not (tmp_path / "note.txt").exists() and answers == []
    assert "as in a paste: it is not an answer. What came behind it is kept" in said
    assert line.held == ["", "the rest of a paste"]


def test_an_answer_with_keys_that_are_not_text_right_behind_it_does_not_count_either(
    monkeypatch, make_client, tmp_path,
):
    """What 0.17.2 refused is still refused: here an arrow key right behind the "y"."""
    answers = ["y", "n"]
    monkeypatch.setattr(Prompt, "ask", lambda *args, **kwargs: answers.pop(0))
    line = InputLine("write a note")
    received, said, _ = session(
        monkeypatch, make_client, tmp_path, [WRITE_A_NOTE, ANSWER], line,
        # at start-up; before the question; behind "y"; before it is asked again; behind "n"; after the turn
        ["", "", "\x1b[A", "", "", ""],
    )
    assert not (tmp_path / "note.txt").exists() and answers == []
    assert "other keys right behind it, as in a paste: it is not an answer" in said
    assert line.held == ["", ""] and "kept for the input line" not in said


def test_what_was_typed_before_the_questions_of_setup_is_not_their_answer(monkeypatch, make_client, tmp_path):
    monkeypatch.setattr(Prompt, "ask", lambda *args, default="", **kwargs: default)  # Enter at each question
    line = InputLine("/setup")
    received, said, state = session(
        monkeypatch, make_client, tmp_path, [ANSWER], line,
        # at start-up; before the first question of /setup; before the input line that follows
        ["", "my-profile\n", ""],
    )
    assert "not its answer, kept for the input line: my-profile" in said
    assert state.cfg.get("profile") is None and received == []
    assert line.held == ["", "my-profile"] and line.sent_by_itself == []


@pytest.mark.parametrize("term", ["dumb", "unknown"])
def test_in_a_dumb_terminal_the_session_is_as_it_was_before(monkeypatch, make_client, tmp_path, term):
    """Nothing is put in the input line there, which could neither show it nor send it: the input
    line reads what was typed itself. What is typed before a question is taken, so that it does
    not answer, and dropped without a word."""
    monkeypatch.setenv("TERM", term)
    answering(monkeypatch, "y")
    line = InputLine("write a note")
    received, said, _ = session(
        monkeypatch, make_client, tmp_path, [WRITE_A_NOTE, ANSWER], line,
        # before the question; right behind its answer. Nothing is looked at before an input line.
        ["then run the tests\n", ""],
    )
    assert (tmp_path / "note.txt").exists() and received == ["write a note"]
    assert line.held == ["", ""] and line.sent_by_itself == []
    assert "Typed" not in said and "kept for the input line" not in said


def test_print_mode_never_looks_at_the_keyboard(monkeypatch, make_client, tmp_path, capsys):
    def looked(wait=0):
        raise AssertionError("print mode looked at the keyboard")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ui, "_take", looked)
    monkeypatch.setattr(ui, "take_typed_ahead", looked)
    before = ui.console
    client, _ = make_client([ANSWER])
    try:
        assert cli.run_print("hello", dict(DEFAULT_CONFIG), {}, auto_approve=False, resume=False, client=client) == 0
    finally:
        ui.set_console(before)
    assert "Done." in capsys.readouterr().out
