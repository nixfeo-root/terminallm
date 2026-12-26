import io
import os
import sys

import pytest
from rich.console import Console

from terminallm import ui, web
from terminallm.tools import (
    MAX_RESULT_CHARS, Permissions, ToolBox, ToolError, shell_always_key,
)


@pytest.fixture
def box(tmp_path):
    (tmp_path / "a.py").write_bytes(b"x = 1\ny = 2\nx = 1\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("hello world\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "junk.js").write_text("hello junk\n")
    return ToolBox(tmp_path, Permissions(mode="auto"))


# ── Path confinement ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw", ["../outside.txt", "/etc/passwd", "sub/../../x"])
def test_paths_outside_workdir_are_refused(box, raw):
    with pytest.raises(ToolError):
        box.safe_path(raw)
    text, is_error = box.dispatch("read_file", {"path": raw})
    assert is_error and "outside the working directory" in text


def test_symlink_escaping_workdir_is_refused(box, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "secret.txt"
    outside.write_text("top secret")
    try:
        os.symlink(outside, box.workdir / "link.txt")
    except OSError:
        pytest.skip("symbolic links are not permitted for this user (Windows without developer mode)")
    text, is_error = box.dispatch("read_file", {"path": "link.txt"})
    assert is_error and "top secret" not in text
    text, _ = box.dispatch("search_files", {"pattern": "secret"})
    assert "top secret" not in text


# ── Reading, listing, searching ──────────────────────────────────────────────

def test_read_file_and_range(box):
    text, is_error = box.dispatch("read_file", {"path": "a.py"})
    assert not is_error and text == "# a.py (3 lines)\nx = 1\ny = 2\nx = 1"
    text, _ = box.dispatch("read_file", {"path": "a.py", "start_line": 2, "end_line": 2})
    assert text == "# a.py (lines 2-2 of 3)\ny = 2"


def test_read_missing_and_binary(box):
    assert box.dispatch("read_file", {"path": "nope.py"})[1] is True
    (box.workdir / "bin.dat").write_bytes(b"\x00\x01\x02")
    text, is_error = box.dispatch("read_file", {"path": "bin.dat"})
    assert is_error and "binary" in text


def test_large_result_is_truncated(box):
    (box.workdir / "big.txt").write_text("a" * (MAX_RESULT_CHARS * 2))
    text, is_error = box.dispatch("read_file", {"path": "big.txt"})
    assert not is_error
    assert len(text) < MAX_RESULT_CHARS + 200 and "output truncated" in text


def test_recursive_listing_and_search_skip_ignored_dirs(box):
    listing, _ = box.dispatch("list_dir", {"path": ".", "recursive": True})
    assert "a.py" in listing and os.path.join("sub", "b.txt") in listing
    assert "junk.js" not in listing

    found, _ = box.dispatch("search_files", {"pattern": "hello"})
    assert "b.txt:1: hello world" in found and "junk" not in found

    filtered, _ = box.dispatch("search_files", {"pattern": "hello", "file_pattern": "*.py"})
    assert filtered.startswith("No match")


def test_invalid_input_is_an_error_not_a_crash(box):
    assert box.dispatch("read_file", {"nope": 1})[1] is True
    assert box.dispatch("unknown_tool", {})[1] is True
    assert box.dispatch("search_files", {"pattern": "("})[1] is True


# ── Editing and writing ──────────────────────────────────────────────────────

def test_edit_file_unique_replacement(box):
    text, is_error = box.dispatch("edit_file", {"path": "a.py", "old_string": "y = 2", "new_string": "y = 3"})
    assert not is_error, text
    assert (box.workdir / "a.py").read_text() == "x = 1\ny = 3\nx = 1\n"


def test_edit_and_write_keep_line_endings(box):
    crlf = box.workdir / "win.txt"
    crlf.write_bytes(b"one\r\ntwo\r\nthree\r\n")
    # The model only ever sees "\n": a multi-line match must still work, and stay CRLF.
    text, is_error = box.dispatch("edit_file", {"path": "win.txt", "old_string": "one\ntwo", "new_string": "1\n2\n2b"})
    assert not is_error, text
    assert crlf.read_bytes() == b"1\r\n2\r\n2b\r\nthree\r\n"

    lf = box.workdir / "unix.txt"
    lf.write_bytes(b"one\ntwo\n")
    box.dispatch("edit_file", {"path": "unix.txt", "old_string": "two", "new_string": "2"})
    assert lf.read_bytes() == b"one\n2\n"

    box.dispatch("write_file", {"path": "new.txt", "content": "a\nb\n"})
    assert (box.workdir / "new.txt").read_bytes() == b"a\nb\n"      # never translated, on any system


def test_edit_file_ambiguous_or_missing(box):
    text, is_error = box.dispatch("edit_file", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 9"})
    assert is_error and "2 times" in text
    text, is_error = box.dispatch("edit_file", {"path": "a.py", "old_string": "zzz", "new_string": "q"})
    assert is_error and "not found" in text
    assert (box.workdir / "a.py").read_text() == "x = 1\ny = 2\nx = 1\n"

    box.dispatch("edit_file", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 9", "replace_all": True})
    assert (box.workdir / "a.py").read_text() == "x = 9\ny = 2\nx = 9\n"


def test_write_file_creates_parents(box):
    text, is_error = box.dispatch("write_file", {"path": "new/dir/c.txt", "content": "hi"})
    assert not is_error and (box.workdir / "new/dir/c.txt").read_text() == "hi"


# ── Permissions ──────────────────────────────────────────────────────────────

def test_denied_changes_do_nothing(tmp_path):
    (tmp_path / "a.txt").write_text("old")
    box = ToolBox(tmp_path, Permissions(mode="deny"))
    for name, args in [
        ("write_file", {"path": "a.txt", "content": "new"}),
        ("edit_file", {"path": "a.txt", "old_string": "old", "new_string": "new"}),
        ("run_shell", {"command": "echo hi > a.txt"}),
    ]:
        text, is_error = box.dispatch(name, args)
        assert is_error and "Denied" in text
    assert (tmp_path / "a.txt").read_text() == "old"


def test_prompt_receives_a_diff_and_always_is_remembered(tmp_path):
    (tmp_path / "a.txt").write_text("old\n")
    asked = []

    def prompt(req):
        asked.append(req)
        return "always"

    box = ToolBox(tmp_path, Permissions(prompt=prompt))
    box.dispatch("edit_file", {"path": "a.txt", "old_string": "old", "new_string": "new"})
    box.dispatch("write_file", {"path": "b.txt", "content": "x"})
    assert len(asked) == 1
    assert "-old" in asked[0].preview and "+new" in asked[0].preview


def test_user_refusal(tmp_path):
    box = ToolBox(tmp_path, Permissions(prompt=lambda req: "no"))
    text, is_error = box.dispatch("write_file", {"path": "b.txt", "content": "x"})
    assert is_error and "Denied by the user" in text and not (tmp_path / "b.txt").exists()


def files_of(folder) -> dict:
    return {str(path.relative_to(folder)): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


@pytest.mark.parametrize("tool, arguments, refused", [
    ("write_file", {"path": "new.txt", "content": "x\n"}, "new.txt was not written."),
    ("write_file", {"path": "a.py", "content": "x = 3\n"}, "a.py was not written."),
    ("edit_file", {"path": "a.py", "old_string": "y = 2", "new_string": "y = 3"}, "a.py was not modified."),
    ("run_shell", {"command": "echo ran > ran.txt"}, "The command was not run."),
    ("run_shell", {"command": "echo ran"}, "The command was not run."),  # one that can be always allowed
    ("web_fetch", {"url": "https://example.com/page"}, "The page was not fetched."),
])
def test_enter_alone_at_the_question_approves_nothing(monkeypatch, box, tool, arguments, refused):
    """The requests as the tools make them, answered at the real question by an empty line and
    then the end of input: no kind of request has an answer by default."""
    shown, fetched = io.StringIO(), []
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n"))
    monkeypatch.setattr(ui, "console", Console(file=shown, width=200))
    monkeypatch.setattr(web, "fetch", lambda url, **how: fetched.append(url) or (url, "a page"))  # no network here
    before = files_of(box.workdir)
    asking = ToolBox(box.workdir, Permissions(prompt=ui.ask_permission))
    text, is_error = asking.dispatch(tool, arguments)
    assert is_error and text == f"Error: Denied by the user. {refused}"
    assert shown.getvalue().count("Enter alone is not an answer") == 1 and shown.getvalue().count("Allow?") == 2
    assert files_of(box.workdir) == before and fetched == [] and asking.permissions.always == set()


def test_enter_alone_then_the_letter_is_the_answer(monkeypatch, box):
    shown = io.StringIO()
    monkeypatch.setattr(sys, "stdin", io.StringIO("\ny\n"))
    monkeypatch.setattr(ui, "console", Console(file=shown, width=200))
    asking = ToolBox(box.workdir, Permissions(prompt=ui.ask_permission))
    text, is_error = asking.dispatch("write_file", {"path": "new.txt", "content": "x\n"})
    assert not is_error and (box.workdir / "new.txt").read_text() == "x\n"
    assert shown.getvalue().count("Enter alone is not an answer: type y, n, a or p.") == 1


def test_shell_always_key():
    assert shell_always_key("git status --short") == "shell:git status"
    assert shell_always_key("pytest") == "shell:pytest"
    for risky in ["git status; rm -rf x", "ls | sh", "echo $(whoami)", "a && b", "cat < f", "echo `id`"]:
        assert shell_always_key(risky) is None


def test_always_for_one_shell_prefix_does_not_cover_others(tmp_path):
    answers = iter(["always", "no"])
    box = ToolBox(tmp_path, Permissions(prompt=lambda req: next(answers)))
    assert box.dispatch("run_shell", {"command": "echo one"})[0] == "one"
    assert box.dispatch("run_shell", {"command": "echo one two"})[0] == "one two"  # same prefix
    text, is_error = box.dispatch("run_shell", {"command": "printf x"})
    assert is_error and "Denied" in text


def test_run_shell_output_exit_code_and_timeout(box):
    # Through the Python interpreter, so the same commands work in sh and in cmd.exe.
    py = f'"{sys.executable}" -c'
    script = "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"
    text, is_error = box.dispatch("run_shell", {"command": f'{py} "{script}"'})
    assert not is_error and "out" in text and "[stderr]" in text and "[exit code: 3]" in text
    text, is_error = box.dispatch("run_shell", {"command": f'{py} "import time; time.sleep(5)"', "timeout": 1})
    assert is_error and "timed out" in text
