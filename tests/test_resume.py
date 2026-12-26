"""Several conversations kept per folder: --continue, --resume and /resume."""
import io
import itertools
import json
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from botocore.exceptions import ClientError
from rich.console import Console
from rich.prompt import Prompt

from terminallm import cli, memory, ui
from terminallm.agent import COMPACT_PREFIX
from terminallm.cli import AppState, parse_args
from terminallm.config import DEFAULT_CONFIG
from terminallm.tools import Permissions

from .conftest import tool_use
from .test_agent import assert_valid_history

WORK = "/work/a"
REAL_STAMP = memory._stamp  # the fixture below puts a clock of its own in its place


def said(*texts: str) -> list[dict]:
    """A conversation: the user and the model in turn."""
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": [{"text": t}]} for i, t in enumerate(texts)]


def shown(capsys) -> str:
    """What was printed, on one line: the terminal width must not decide where a sentence breaks."""
    captured = capsys.readouterr()
    return " ".join((captured.out + captured.err).split())


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """Each save happens one second after the one before: the order of the
    conversations does not depend on how fast the test runs. And what is printed
    does not depend on the width of the terminal the tests are run in."""
    monkeypatch.setattr(ui, "console", Console(width=200))
    start, ticks = datetime(2026, 12, 22, 10, 0, 0), itertools.count()
    monkeypatch.setattr(
        memory, "_stamp", lambda: (start + timedelta(seconds=next(ticks))).isoformat(timespec="microseconds")
    )


def ids(workdir: str = WORK) -> list[str]:
    return [c["id"] for c in memory.list_conversations(workdir)]


def texts(messages: list[dict]) -> list[str]:
    return [m["content"][0]["text"] for m in messages]


# ── What is kept on disk ─────────────────────────────────────────────────────

def test_a_conversation_is_kept_whole_tool_results_and_bytes_included():
    messages = [
        {"role": "user", "content": [{"text": "hi"}]},
        {"role": "assistant", "content": [
            {"reasoningContent": {"redactedContent": b"\x00\x01binary"}},
            {"toolUse": {"toolUseId": "t1", "name": "read_file", "input": {"path": "a"}}},
        ]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "content": [{"text": "file body"}]}}]},
    ]
    memory.save_conversation(WORK, "0a1b2c3d", messages)

    assert memory.load_conversation(WORK, "0a1b2c3d") == (messages, "hi")
    assert memory.list_conversations("/work/b") == [] and memory.load_conversation("/work/b", "0a1b2c3d") == ([], "")
    path = memory._conversation_file(WORK, "0a1b2c3d")
    if os.name == "posix":  # Windows has no owner-only mode bits; the user profile's ACL applies
        assert oct(path.stat().st_mode & 0o777) == "0o600"
        assert oct(path.parent.stat().st_mode & 0o777) == "0o700"
    # Nothing left to keep: the file goes.
    memory.save_conversation(WORK, "0a1b2c3d", [])
    assert not path.exists() and memory.load_conversation(WORK, "0a1b2c3d") == ([], "")


def test_the_conversations_of_a_folder_are_listed_from_the_most_recent():
    memory.save_conversation(WORK, "aaaaaaaa", said("Fix the parser", "Done."), "A title of its own")
    memory.save_conversation(WORK, "bbbbbbbb", said("Write the release notes", "Here.", "Shorter", "There."))
    memory.save_conversation("/work/elsewhere", "cccccccc", said("Another project", "Yes."))

    assert memory.list_conversations(WORK) == [
        {"id": "bbbbbbbb", "saved_at": "2026-12-22T10:00:01.000000", "when": "2026-12-22 10:00",
         "title": "Write the release notes", "messages": 4},
        {"id": "aaaaaaaa", "saved_at": "2026-12-22T10:00:00.000000", "when": "2026-12-22 10:00",
         "title": "A title of its own", "messages": 2},
    ]
    assert memory.load_conversation(WORK, "aaaaaaaa")[1] == "A title of its own"
    # Going on with the older one puts it first again, under the same id.
    longer = said("Fix the parser", "Done.", "And the tests?", "They pass.")
    memory.save_conversation(WORK, "aaaaaaaa", longer, "A title of its own")
    assert ids() == ["aaaaaaaa", "bbbbbbbb"]
    assert memory.list_conversations(WORK)[0]["messages"] == 4


def test_the_order_is_the_order_in_time_whatever_the_clocks_said():
    """Two saves a moment apart, on clocks set to two time zones: the later one comes first."""
    folder = memory._conversations_dir(WORK)
    folder.mkdir(parents=True)
    paris = {"workdir": WORK, "saved_at": "2026-12-22T16:11:03.537840+01:00", "messages": said("saved first", "ok")}
    new_york = {"workdir": WORK, "saved_at": "2026-12-22T10:11:03.553843-05:00", "messages": said("saved second", "ok")}
    (folder / "aaaaaaaa.json").write_text(json.dumps(paris))
    (folder / "bbbbbbbb.json").write_text(json.dumps(new_york))

    listed = memory.list_conversations(WORK)
    assert [c["title"] for c in listed] == ["saved second", "saved first"]
    assert all(re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d", c["when"]) for c in listed)
    assert listed[0]["when"] == listed[1]["when"]  # the same minute, on this machine's clock
    # The real stamp carries its offset, and a time that cannot be read is the oldest, shown as unknown.
    assert re.search(r"T\d\d:\d\d:\d\d\.\d{6}[+-]\d\d:\d\d$", REAL_STAMP())
    (folder / "cccccccc.json").write_text(json.dumps(dict(paris, saved_at="[/x] not a time")))
    assert [(c["id"], c["when"]) for c in memory.list_conversations(WORK)][-1] == ("cccccccc", "unknown")


def test_only_the_most_recent_conversations_of_a_folder_are_kept():
    made = [f"{n:08x}" for n in range(memory.MAX_CONVERSATIONS + 2)]
    for conversation_id in made:
        memory.save_conversation(WORK, conversation_id, said(f"question {conversation_id}", "answer"))

    assert ids() == list(reversed(made))[:memory.MAX_CONVERSATIONS]
    assert not any(memory._conversation_file(WORK, conversation_id).exists() for conversation_id in made[:2])
    # Saving one that is already there removes nothing.
    memory.save_conversation(WORK, made[2], said("question", "answer", "more", "sure"))
    assert len(ids()) == memory.MAX_CONVERSATIONS and ids()[0] == made[2]


def test_the_conversation_being_saved_is_never_the_one_removed(monkeypatch):
    """Even when the clock went back and it looks like the oldest of all."""
    for n in range(memory.MAX_CONVERSATIONS):
        memory.save_conversation(WORK, f"{n:08x}", said("q", "a"))
    monkeypatch.setattr(memory, "_stamp", lambda: "2020-01-01T00:00:00.000000")
    new = said("said just now", "yes")
    memory.save_conversation(WORK, "aaaaaaaa", new)
    assert memory.load_conversation(WORK, "aaaaaaaa")[0] == new


def in_use(monkeypatch, *paths: Path) -> None:
    """These files cannot be removed: what Windows answers while another program has one open."""
    real = Path.unlink

    def unlink(self, missing_ok=False):
        if self in paths:
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)


def test_an_old_conversation_that_cannot_be_removed_stops_neither_a_save_nor_the_forgetting(monkeypatch):
    made = [f"{n:08x}" for n in range(memory.MAX_CONVERSATIONS)]
    for conversation_id in made:
        memory.save_conversation(WORK, conversation_id, said("q", "a"))
    in_use(monkeypatch, memory._conversation_file(WORK, made[0]))

    new = said("one more than is kept", "yes")
    memory.save_conversation(WORK, "aaaaaaaa", new)  # the oldest should go, and cannot
    assert memory.load_conversation(WORK, "aaaaaaaa")[0] == new
    assert len(ids()) == memory.MAX_CONVERSATIONS + 1 and ids()[-1] == made[0]
    # Forgetting removes what it can, and says how many it removed and how many stayed.
    assert memory.delete_conversations(WORK, keep="aaaaaaaa") == (memory.MAX_CONVERSATIONS - 1, 1)
    assert ids() == ["aaaaaaaa", made[0]]


def test_forgetting_takes_the_files_that_are_not_listed_too():
    """A damaged file holds a conversation all the same."""
    memory.save_conversation(WORK, "aaaaaaaa", said("kept", "yes"))
    memory.save_conversation(WORK, "bbbbbbbb", said("forgotten", "yes"))
    folder = memory._conversations_dir(WORK)
    (folder / "cccccccc.json").write_text('{"workdir": "/work/a", "messages": [{"role": "user", "content": [{"te')
    for left_by_a_save in ("dddddddd.tmp", "dddddddd.k3j2h1g0.tmp", "bbbbbbbb.k3j2h1g0.tmp", "aaaaaaaa.k3j2h1g0.tmp"):
        (folder / left_by_a_save).write_text("half a conversation")
    (folder / "notes.txt").write_text("not ours")
    (folder / "not-an-id.json").write_text("not ours either")
    (folder / "eeeeeeee.json").mkdir()  # a folder where a file is expected: left alone
    legacy = memory._legacy_file(WORK)
    legacy.write_text("{a damaged file of an older version")
    legacy.with_suffix(".tmp").write_text("what a save of that version left behind")

    assert memory.delete_conversations(WORK, keep="aaaaaaaa") == (1, 0)  # the one that was listed
    assert sorted(p.name for p in folder.iterdir()) == [
        "aaaaaaaa.json", "aaaaaaaa.k3j2h1g0.tmp", "eeeeeeee.json", "not-an-id.json", "notes.txt"]
    assert [p.name for p in legacy.parent.iterdir()] == [folder.name] and ids() == ["aaaaaaaa"]


def test_a_file_that_is_not_a_conversation_of_the_folder_is_ignored():
    memory.save_conversation(WORK, "aaaaaaaa", said("kept", "yes"))
    folder = memory._conversations_dir(WORK)
    usable = {"workdir": WORK, "saved_at": "2026-12-23T00:00:00", "messages": said("x", "y")}
    (folder / "bbbbbbbb.json").write_text("{not json")
    (folder / "cccccccc.json").write_text(json.dumps(dict(usable, workdir="/elsewhere")))
    another_role = [{"role": "system", "content": [{"text": "x"}]}]
    (folder / "dddddddd.json").write_text(json.dumps(dict(usable, messages=another_role)))
    (folder / "d0d0d0d0.json").write_text(json.dumps(dict(usable, messages=[{"role": "user", "content": []}])))
    (folder / "eeeeeeee.json").write_text(json.dumps(dict(usable, messages=[])))
    (folder / "ffffffff.json").write_bytes(b"\xff\xfe not text")
    (folder / "abababab.json").write_text("[" * 200_000)  # nested too deep to be parsed
    (folder / "not-an-id.json").write_text(json.dumps(usable))
    (folder / "12345678.tmp").write_text(json.dumps(usable))
    (folder / "cdcdcdcd.json").mkdir()  # a folder where a file is expected

    assert ids() == ["aaaaaaaa"]
    unusable = ("bbbbbbbb", "cccccccc", "dddddddd", "d0d0d0d0", "eeeeeeee", "ffffffff", "abababab", "cdcdcdcd")
    for conversation_id in unusable:
        assert memory.load_conversation(WORK, conversation_id) == ([], "")
    # A title written in a file by other means is shown as plain characters on one line, like any other.
    (folder / "99999999.json").write_text(json.dumps(dict(usable, title="\x1b[31mred\nsecond line")))
    assert memory.list_conversations(WORK)[0]["title"] == "[31mred"
    assert memory.load_conversation(WORK, "99999999")[1] == "[31mred"


@pytest.mark.parametrize("tool_input", [
    {"__bytes__": 5}, {"__bytes__": "abc"}, {"__bytes__": "aGk="}, {"path": "a.txt", "extra": {"__bytes__": None}},
])
def test_a_tool_input_shaped_like_stored_bytes_is_given_back_as_it_was(tool_input):
    """The input of a tool call is the model's own JSON: it may hold the very object used to write bytes."""
    messages = [
        {"role": "user", "content": [{"text": "go"}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "read_file", "input": tool_input}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "content": [{"text": "Error: no"}]}}]},
    ]
    memory.save_conversation(WORK, "aaaaaaaa", messages)
    assert memory.load_conversation(WORK, "aaaaaaaa")[0] == messages and ids() == ["aaaaaaaa"]


def test_a_file_whose_bytes_cannot_be_given_back_stops_nothing():
    memory.save_conversation(WORK, "aaaaaaaa", said("kept", "yes"))
    odd = [{"role": "user", "content": [{"text": "x"}, {"image": {"source": {"bytes": {"__bytes__": 5}}}}]}]
    path = memory._conversations_dir(WORK) / "bbbbbbbb.json"
    path.write_text(json.dumps({"workdir": WORK, "saved_at": "2026-12-23T00:00:00", "messages": odd}))
    assert ids() == ["bbbbbbbb", "aaaaaaaa"]  # read, with the odd value left as it is
    assert memory.load_conversation(WORK, "bbbbbbbb")[0] == odd
    assert memory.delete_conversations(WORK) == (2, 0)


def test_a_character_that_utf8_cannot_write_does_not_stop_the_save():
    messages = said("a lone surrogate \ud83d from a tool call, and accents: é 日本語", "ok")
    memory.save_conversation(WORK, "aaaaaaaa", messages)
    assert memory.load_conversation(WORK, "aaaaaaaa")[0] == messages


def test_a_save_that_fails_leaves_the_copy_saved_before_and_nothing_half_written(monkeypatch):
    memory.save_conversation(WORK, "aaaaaaaa", said("first", "ok"))
    path = memory._conversation_file(WORK, "aaaaaaaa")
    before = path.read_bytes()

    def breaks(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(memory.json, "dump", breaks)
    with pytest.raises(OSError):
        memory.save_conversation(WORK, "aaaaaaaa", said("first", "ok", "more", "sure"))
    assert path.read_bytes() == before and [p.name for p in path.parent.iterdir()] == ["aaaaaaaa.json"]


def test_two_saves_of_one_conversation_at_the_same_moment_leave_a_readable_copy(monkeypatch):
    """Each save writes a temporary file of its own: neither writes into the other's."""
    shorter = said("q", "a")
    longer = said("q", "a", "a question long enough for the two texts to differ in length by far", "sure")
    real, calls = memory.json.dump, []

    def dump(payload, file, **options):
        calls.append(1)
        if len(calls) == 1:  # in the middle of this save, another session saves the same conversation
            memory.save_conversation(WORK, "aaaaaaaa", longer)
        real(payload, file, **options)

    monkeypatch.setattr(memory.json, "dump", dump)
    memory.save_conversation(WORK, "aaaaaaaa", shorter)
    assert memory.load_conversation(WORK, "aaaaaaaa")[0] == shorter  # the last one put in place, whole
    assert [p.name for p in memory._conversations_dir(WORK).iterdir()] == ["aaaaaaaa.json"]


def test_what_an_interrupted_save_left_behind_goes_with_the_conversation():
    folder = memory._conversations_dir(WORK)
    for conversation_id in ("aaaaaaaa", "bbbbbbbb"):
        memory.save_conversation(WORK, conversation_id, said("q", "a"))
        (folder / f"{conversation_id}.k3j2h1g0.tmp").write_text("half a conversation")
    (folder / "cccccccc.tmp").write_text("half a conversation that was never finished")

    memory.save_conversation(WORK, "aaaaaaaa", [])  # what /clear does
    assert sorted(p.name for p in folder.iterdir()) == ["bbbbbbbb.json", "bbbbbbbb.k3j2h1g0.tmp", "cccccccc.tmp"]
    assert memory.delete_conversations(WORK, keep="bbbbbbbb") == (0, 0)  # what /resume clear does
    assert sorted(p.name for p in folder.iterdir()) == ["bbbbbbbb.json", "bbbbbbbb.k3j2h1g0.tmp"]
    assert memory.delete_conversations(WORK) == (1, 0) and list(folder.iterdir()) == []


def test_what_an_interrupted_save_left_long_ago_goes_at_the_next_save():
    """Nothing else writes over such a file: without this it would stay for good."""
    folder = memory._conversations_dir(WORK)
    made = [f"{n:08x}" for n in range(memory.MAX_CONVERSATIONS)]
    for conversation_id in made:
        memory.save_conversation(WORK, conversation_id, said("q", "a"))
    by_an_older_version = memory._legacy_file(WORK).with_suffix(".tmp")
    long_ago = time.time() - memory.STALE_AFTER - 60
    for old in (folder / "eeeeeeee.old00000.tmp", folder / f"{made[5]}.old00000.tmp", by_an_older_version):
        old.write_text("half a conversation")
        os.utime(old, (long_ago, long_ago))
    (folder / f"{made[5]}.new00000.tmp").write_text("a save that may still be going on")
    (folder / f"{made[0]}.new00000.tmp").write_text("left a moment ago by a save of the oldest conversation")

    memory.save_conversation(WORK, made[5], said("q", "a", "more", "sure"))
    assert sorted(p.name for p in folder.glob("*.tmp")) == [f"{made[0]}.new00000.tmp", f"{made[5]}.new00000.tmp"]
    assert not by_an_older_version.exists()
    # One that is recent stays, a save of an older version may be writing it too...
    by_an_older_version.write_text("a save of an older version that may still be going on")
    memory.save_conversation(WORK, "aaaaaaaa", said("one more than is kept", "yes"))
    assert by_an_older_version.exists()
    # ...but what was left of the oldest conversation went with it.
    assert [p.name for p in folder.glob("*.tmp")] == [f"{made[5]}.new00000.tmp"]
    assert made[0] not in ids() and len(ids()) == memory.MAX_CONVERSATIONS


def test_the_temporary_file_of_a_save_is_one_that_the_sweeps_know(monkeypatch):
    """What a save leaves when it is cut short is found again by its name."""
    put_in_place = []

    def cut_short(source, target):
        put_in_place.append(Path(source))
        raise KeyboardInterrupt

    monkeypatch.setattr(memory.os, "replace", cut_short)
    monkeypatch.setattr(memory, "_remove", lambda path: False)  # and nothing could be cleaned up
    with pytest.raises(KeyboardInterrupt):
        memory.save_conversation(WORK, "aaaaaaaa", said("q", "a"))
    assert len(put_in_place) == 1 and memory._temporary_files(WORK) == [("aaaaaaaa", put_in_place[0])]


def test_each_written_copy_of_a_conversation_has_its_own_mark():
    assert memory.conversation_mark(WORK, "aaaaaaaa") is None
    memory.save_conversation(WORK, "aaaaaaaa", said("q", "a"))
    first = memory.conversation_mark(WORK, "aaaaaaaa")
    assert first is not None and first == memory.conversation_mark(WORK, "aaaaaaaa")
    memory.save_conversation(WORK, "aaaaaaaa", said("q", "a", "more", "sure"))
    assert memory.conversation_mark(WORK, "aaaaaaaa") != first


def test_a_copy_written_again_with_the_same_content_has_another_mark():
    """Coming to a conversation with /resume writes it again as it is: its size alone would not show it."""
    path = memory._conversation_file(WORK, "aaaaaaaa")
    memory.save_conversation(WORK, "aaaaaaaa", said("q", "a"))
    first, size = memory.conversation_mark(WORK, "aaaaaaaa"), path.stat().st_size
    memory.save_conversation(WORK, "aaaaaaaa", said("q", "a"))
    assert path.stat().st_size == size and memory.conversation_mark(WORK, "aaaaaaaa") != first


@pytest.mark.parametrize(
    "conversation_id", ["", "../../x", "aaaaaaa", "aaaaaaaaa", "AAAAAAAA", "aaaa/aaa", "aaaaaaa\n"],
)
def test_an_id_is_never_anything_but_eight_hexadecimal_digits(conversation_id):
    """It becomes a file name."""
    with pytest.raises(ValueError):
        memory.save_conversation(WORK, conversation_id, said("x", "y"))
    with pytest.raises(ValueError):
        memory.load_conversation(WORK, conversation_id)


def test_the_single_file_of_an_older_version_becomes_a_conversation():
    legacy = memory._legacy_file(WORK)
    legacy.parent.mkdir(parents=True)
    old = said("Read data.txt and tell me the value of beta.", "It is 4.")
    legacy.write_text(json.dumps({"workdir": WORK, "saved_at": "2026-12-19T10:13:29", "messages": old}))

    listed = memory.list_conversations(WORK)
    assert [(c["saved_at"], c["when"], c["title"], c["messages"]) for c in listed] == [
        ("2026-12-19T10:13:29", "2026-12-19 10:13", "Read data.txt and tell me the value of beta.", 2)]
    assert not legacy.exists() and memory.load_conversation(WORK, listed[0]["id"])[0] == old
    # The old file comes back (a restored backup, say) after the conversation went on:
    # still one conversation, and what was said since is not replaced by the old content.
    longer = old + said("And alpha?", "It is 3.")
    memory.save_conversation(WORK, listed[0]["id"], longer)
    legacy.write_text(json.dumps({"workdir": WORK, "saved_at": "2026-12-19T10:13:29", "messages": old}))
    assert len(memory.list_conversations(WORK)) == 1 and not legacy.exists()
    assert memory.load_conversation(WORK, listed[0]["id"])[0] == longer
    # It is older than anything saved since.
    memory.save_conversation(WORK, "aaaaaaaa", said("new", "yes"))
    assert ids() == ["aaaaaaaa", listed[0]["id"]]


def test_a_file_of_an_older_version_is_taken_over_whatever_its_date_says():
    legacy = memory._legacy_file(WORK)
    legacy.parent.mkdir(parents=True)
    first = {"workdir": WORK, "saved_at": "2026-12-19T10:13:\ud83d", "messages": said("first old", "yes")}
    legacy.write_text(json.dumps(first))  # a date no clock wrote, with a character that cannot be encoded
    assert [(c["title"], c["when"]) for c in memory.list_conversations(WORK)] == [("first old", "unknown")]
    # A file with the same date, or with none, and other messages is another conversation:
    # what tells them apart is all that the file holds.
    undated = {"workdir": WORK, "messages": said("third old", "yes")}
    for other in (dict(first, messages=said("second old", "yes")), undated):
        legacy.write_text(json.dumps(other))
        memory.list_conversations(WORK)
    assert sorted(c["title"] for c in memory.list_conversations(WORK)) == ["first old", "second old", "third old"]
    assert not legacy.exists()


def test_a_file_of_an_older_version_saved_again_while_it_is_taken_over_is_not_lost(monkeypatch):
    """A session of the older version may still be at work in the folder."""
    legacy = memory._legacy_file(WORK)
    legacy.parent.mkdir(parents=True)
    first = {"workdir": WORK, "saved_at": "2026-12-19T10:13:29", "messages": said("first question", "first answer")}
    second = dict(first, saved_at="2026-12-19T10:14:02",
                  messages=said("first question", "first answer", "second question", "second answer"))
    legacy.write_text(json.dumps(first))
    real = memory._write

    def write_then_the_older_version_saves(*args, **kwargs):
        real(*args, **kwargs)
        legacy.write_text(json.dumps(second))

    with monkeypatch.context() as for_now:
        for_now.setattr(memory, "_write", write_then_the_older_version_saves)
        assert [c["messages"] for c in memory.list_conversations(WORK)] == [2]
    assert json.loads(legacy.read_text()) == second  # not removed: it is not what was taken over
    assert [c["messages"] for c in memory.list_conversations(WORK)] == [4, 2] and not legacy.exists()


def test_a_file_of_an_older_version_saved_again_right_after_it_was_read_is_not_lost(monkeypatch):
    """What is taken over, and under which id, comes from one reading of the file."""
    legacy = memory._legacy_file(WORK)
    legacy.parent.mkdir(parents=True)
    first = {"workdir": WORK, "saved_at": "2026-12-19T10:13:29", "messages": said("first question", "first answer")}
    second = dict(first, saved_at="2026-12-19T10:14:02",
                  messages=said("first question", "first answer", "second question", "second answer"))
    legacy.write_text(json.dumps(first))
    real = memory._parse

    def parse_then_the_older_version_saves(raw, workdir):
        legacy.write_text(json.dumps(second))
        return real(raw, workdir)

    with monkeypatch.context() as for_now:
        for_now.setattr(memory, "_parse", parse_then_the_older_version_saves)
        memory._adopt_legacy(WORK)
    assert json.loads(legacy.read_text()) == second
    assert [c["messages"] for c in memory.list_conversations(WORK)] == [4, 2] and not legacy.exists()


def test_a_file_of_an_older_version_removed_while_it_is_taken_over_stops_nothing(monkeypatch):
    legacy = memory._legacy_file(WORK)
    legacy.parent.mkdir(parents=True)
    legacy.write_text(json.dumps({"workdir": WORK, "saved_at": "2026-12-19T10:13:29", "messages": said("q", "a")}))
    real = memory._write

    def write_then_the_older_version_clears(*args, **kwargs):
        real(*args, **kwargs)
        legacy.unlink()

    monkeypatch.setattr(memory, "_write", write_then_the_older_version_clears)
    assert [c["messages"] for c in memory.list_conversations(WORK)] == [2]  # and nothing raised


def test_a_folder_whose_name_is_not_valid_text_keeps_its_conversations():
    odd = "/work/caf\udce9"  # how a name that is not UTF-8 reaches the program on Linux
    memory.save_conversation(odd, "aaaaaaaa", said("q", "a"))
    assert ids(odd) == ["aaaaaaaa"] and memory.load_conversation(odd, "aaaaaaaa")[0] == said("q", "a")
    assert memory.conversation_mark(odd, "aaaaaaaa") is not None and ids("/work/cafe") == []
    assert memory.delete_conversations(odd) == (1, 0)


@pytest.mark.parametrize("failure", [OSError(28, "No space left on device"), RecursionError("too deep")])
def test_a_file_of_an_older_version_that_cannot_be_taken_over_stays_where_it_is(monkeypatch, failure):
    legacy = memory._legacy_file(WORK)
    legacy.parent.mkdir(parents=True)
    kept = json.dumps({"workdir": WORK, "saved_at": "2026-12-19T10:13:29", "messages": said("old", "yes")})
    legacy.write_text(kept)

    def breaks(*args, **kwargs):
        raise failure

    with monkeypatch.context() as for_now:
        for_now.setattr(memory.json, "dump", breaks)
        assert memory.list_conversations(WORK) == [] and legacy.read_text() == kept
    # The next time, it is taken over.
    assert [c["title"] for c in memory.list_conversations(WORK)] == ["old"] and not legacy.exists()


def test_a_damaged_file_of_an_older_version_is_left_alone():
    legacy = memory._legacy_file(WORK)
    legacy.parent.mkdir(parents=True)
    legacy.write_text("{not json")
    assert memory.list_conversations(WORK) == [] and legacy.read_text() == "{not json"


def test_a_conversation_is_known_by_the_first_thing_the_user_wrote():
    image = {"image": {"format": "png", "source": {"bytes": b"x"}}}
    assert memory.conversation_title(said("  Fix   the\tparser \n\nand keep the tests green", "ok")) == "Fix the parser"
    assert memory.conversation_title([{"role": "user", "content": [image, {"text": "What colour?"}]}]) == "What colour?"
    # Pasted text may hold codes that drive a terminal: none of them reaches the list.
    assert memory.conversation_title(said("\x1b[2J\x1b[31mred\x07 alert\x00", "ok")) == "[2J [31mred alert"
    long = memory.conversation_title(said("word " * 40, "ok"))
    assert len(long) == memory.TITLE_LENGTH + 3 and long.endswith("...")
    summary = memory.conversation_title(said(COMPACT_PREFIX + "The user asked for a parser.", "ok"))
    assert summary == "(a conversation already compacted into a summary)"
    for nothing_typed in ([{"role": "assistant", "content": [{"text": "hello"}]}],
                          [{"role": "user", "content": None}, {"role": "user", "content": ["junk"]}]):
        assert memory.conversation_title(nothing_typed) == "(no message from the user)"


def test_forgetting_the_conversations_of_a_folder_can_spare_one():
    for conversation_id in ("aaaaaaaa", "bbbbbbbb", "cccccccc"):
        memory.save_conversation(WORK, conversation_id, said("q", "a"))
    memory.save_conversation("/work/elsewhere", "dddddddd", said("q", "a"))

    assert memory.delete_conversations(WORK, keep="bbbbbbbb") == (2, 0)
    assert ids() == ["bbbbbbbb"] and ids("/work/elsewhere") == ["dddddddd"]
    assert memory.delete_conversations(WORK) == (1, 0) and ids() == []


# ── A session ────────────────────────────────────────────────────────────────

def state_in(folder, make_client, script, permissions=None, **settings):
    """A session in `folder` whose model answers from `script`. `resume=True` is --continue."""
    options = {name: settings.pop(name) for name in ("resume", "persist_resume") if name in settings}
    client, runtime = make_client(script)
    state = AppState(dict(DEFAULT_CONFIG, **settings), {}, folder, permissions or Permissions(mode="deny"), **options)
    state.agent.client = state.client = client
    return state, runtime


ANSWERS = [([{"text": f"answer {n}"}], "end_turn") for n in range(1, 9)]
EVENTS = cli.PrintEvents()


def test_each_session_has_its_own_conversation_and_continue_goes_on_with_the_last(make_client, tmp_path):
    workdir = str(tmp_path.resolve())
    first, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("first subject", first, EVENTS)
    second, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("second subject", second, EVENTS)

    # The second session did not take the place of the first.
    assert [c["title"] for c in memory.list_conversations(workdir)] == ["second subject", "first subject"]
    assert first.conversation_id != second.conversation_id

    again, runtime = state_in(tmp_path, make_client, ANSWERS, resume=True)
    assert again.resumed == 2 and again.conversation_id == second.conversation_id
    cli.send("and then?", again, EVENTS)
    assert texts(runtime.requests[0]["messages"]) == ["second subject", "answer 1", "and then?"]
    # Still two conversations: the one continued was saved in place, under its first title.
    listed = memory.list_conversations(workdir)
    assert [(c["title"], c["messages"]) for c in listed] == [("second subject", 4), ("first subject", 2)]
    assert_valid_history(again.agent.messages)


def test_a_session_that_says_nothing_saves_nothing(make_client, tmp_path):
    state, _ = state_in(tmp_path, make_client, ANSWERS)
    state.checkpoint()
    assert memory.list_conversations(str(tmp_path.resolve())) == []
    # And --continue with nothing saved starts an empty conversation.
    again, _ = state_in(tmp_path, make_client, ANSWERS, resume=True)
    assert again.resumed == 0 and again.agent.messages == []


def test_a_first_message_that_fails_leaves_no_trace_and_the_next_one_names_the_conversation(make_client, tmp_path):
    refused = ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "ConverseStream")
    state, _ = state_in(tmp_path, make_client, [refused, *ANSWERS])
    assert cli.send("a start that never happened", state, EVENTS) is None
    assert state.conversation_title == "" and state.said_here is False
    assert memory.list_conversations(str(tmp_path.resolve())) == []

    cli.send("the real start\nwith details below", state, EVENTS)
    assert [c["title"] for c in memory.list_conversations(str(tmp_path.resolve()))] == ["the real start"]


def test_a_first_turn_long_enough_to_be_compacted_keeps_its_name(make_client, tmp_path):
    """Between two model calls of the first turn the history becomes a summary: the title is not taken from it."""
    script = [
        ([tool_use("list_dir", {"path": "."})], "tool_use", {"inputTokens": 900, "outputTokens": 5}),
        ([{"text": "the summary"}], "end_turn"),
        ([{"text": "done"}], "end_turn"),
        ([{"text": "still here"}], "end_turn"),
    ]
    state, _ = state_in(tmp_path, make_client, script, compact_threshold=500)
    cli.send("Refactor the billing module", state, EVENTS)
    assert state.agent.messages[0]["content"][0]["text"].startswith(COMPACT_PREFIX)
    workdir = str(tmp_path.resolve())
    assert [c["title"] for c in memory.list_conversations(workdir)] == ["Refactor the billing module"]

    # And the title stays when the conversation is continued by another session.
    again, _ = state_in(tmp_path, make_client, ANSWERS, resume=True)
    cli.send("go on", again, EVENTS)
    assert [c["title"] for c in memory.list_conversations(workdir)] == ["Refactor the billing module"]
    assert_valid_history(again.agent.messages)


def test_clear_removes_the_saved_copy_and_what_follows_is_another_conversation(make_client, tmp_path):
    workdir = str(tmp_path.resolve())
    earlier, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("kept from an earlier session", earlier, EVENTS)
    state, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("to be cleared", state, EVENTS)
    cleared = state.conversation_id

    cli.handle_command("/clear", state, EVENTS)
    assert [c["title"] for c in memory.list_conversations(workdir)] == ["kept from an earlier session"]
    cli.send("a new subject", state, EVENTS)
    assert state.conversation_id != cleared
    assert [c["title"] for c in memory.list_conversations(workdir)] == ["a new subject", "kept from an earlier session"]


def test_the_same_conversation_continued_in_two_sessions_becomes_two(make_client, tmp_path, capsys):
    """Each save writes the whole conversation: without this, the last one to save would erase the other."""
    workdir = str(tmp_path.resolve())
    start, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("shared start", start, EVENTS)
    before = memory.list_conversations(workdir)
    one, _ = state_in(tmp_path, make_client, ANSWERS, resume=True)
    two, _ = state_in(tmp_path, make_client, ANSWERS, resume=True)
    assert one.conversation_id == two.conversation_id == start.conversation_id
    assert memory.list_conversations(workdir) == before  # opening it wrote nothing: only what is said does
    shown(capsys)

    # The first to say something goes on in place; the other, which finds that copy, is told.
    cli.send("said in the first terminal", one, EVENTS)
    assert "continued in another session" not in shown(capsys)
    cli.send("said in the second terminal", two, EVENTS)
    assert shown(capsys).count("continued in another session") == 1  # told once, and its id changed once

    kept = {c["id"]: texts(memory.load_conversation(workdir, c["id"])[0]) for c in memory.list_conversations(workdir)}
    assert one.conversation_id == start.conversation_id != two.conversation_id
    assert set(kept) == {one.conversation_id, two.conversation_id}
    assert kept[one.conversation_id] == ["shared start", "answer 1", "said in the first terminal", "answer 1"]
    assert kept[two.conversation_id] == ["shared start", "answer 1", "said in the second terminal", "answer 1"]


def test_two_answers_saved_at_the_same_moment_are_both_kept(make_client, tmp_path, monkeypatch, capsys):
    """The copy on disk is looked at again when the new one is ready: what another
    session saved while it was being written is not replaced without a word."""
    workdir = str(tmp_path.resolve())
    start, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("shared start", start, EVENTS)
    one, _ = state_in(tmp_path, make_client, ANSWERS, resume=True)
    two, _ = state_in(tmp_path, make_client, ANSWERS, resume=True)
    shown(capsys)
    real, calls = memory.json.dump, []

    def dump(payload, file, **options):
        calls.append(1)
        if len(calls) == 1:  # while the first terminal writes its copy, the second gets its answer and saves
            cli.send("said in the second terminal", two, EVENTS)
        real(payload, file, **options)

    monkeypatch.setattr(memory.json, "dump", dump)
    cli.send("said in the first terminal", one, EVENTS)
    assert shown(capsys).count("continued in another session") == 1
    kept = {c["id"]: texts(memory.load_conversation(workdir, c["id"])[0]) for c in memory.list_conversations(workdir)}
    assert two.conversation_id == start.conversation_id != one.conversation_id
    assert kept == {
        one.conversation_id: ["shared start", "answer 1", "said in the first terminal", "answer 1"],
        two.conversation_id: ["shared start", "answer 1", "said in the second terminal", "answer 1"],
    }
    assert [p.suffix for p in memory._conversations_dir(workdir).iterdir()] == [".json", ".json"]
    assert one.unsaved is False and memory.conversation_mark(workdir, one.conversation_id) == one.conversation_mark


def test_a_terminal_that_chooses_an_older_conversation_goes_on_in_place_and_the_one_that_had_it_open_is_told(
    make_client, tmp_path, capsys,
):
    """Choosing it writes it again, with nothing said: the terminal that had it open finds another copy."""
    first, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("subject X", first, EVENTS)
    other, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("subject Y", other, EVENTS)  # X is now the second of the list
    had_it_open, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.handle_command("/resume 2", had_it_open, EVENTS)
    cli.send("more on Y", other, EVENTS)  # X is the second of the list again
    cli.handle_command("/resume 2", other, EVENTS)  # the same conversation, chosen in another terminal
    shown(capsys)

    cli.send("said where it was open", had_it_open, EVENTS)
    assert "continued in another session" in shown(capsys) and had_it_open.conversation_id != first.conversation_id
    cli.send("said where it was chosen", other, EVENTS)
    assert "continued in another session" not in shown(capsys) and other.conversation_id == first.conversation_id


def test_a_message_taken_back_changes_nothing_on_disk(make_client, tmp_path, capsys):
    """Not even when another session has saved the conversation since: nothing was said here."""
    workdir = str(tmp_path.resolve())
    refused = ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "ConverseStream")
    for n in range(memory.MAX_CONVERSATIONS - 1):
        memory.save_conversation(workdir, f"{n:08x}", said(f"subject {n}", "answer"))
    start, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("shared start", start, EVENTS)  # the tenth conversation of the folder
    one, _ = state_in(tmp_path, make_client, [refused, KeyboardInterrupt(), *ANSWERS], resume=True)
    two, _ = state_in(tmp_path, make_client, ANSWERS, resume=True)
    cli.send("said in the second terminal", two, EVENTS)
    before = memory.list_conversations(workdir)
    shown(capsys)

    for message in ("refused by the service", "interrupted before any answer"):
        assert cli.send(message, one, EVENTS) is None
        said_ = shown(capsys)
        assert "another session" not in said_ and "Could not save" not in said_
        assert one.conversation_id == start.conversation_id and one.said_here is False
        assert memory.list_conversations(workdir) == before  # none added, and so none removed to make room
    # What is then said for real is kept, as a conversation of its own.
    cli.send("said in the first terminal", one, EVENTS)
    assert "continued in another session" in shown(capsys) and one.conversation_id != start.conversation_id


def test_continuing_the_most_recent_conversation_does_not_write_it_again(make_client, tmp_path):
    """Looking is not saving: another session that has it open is not told that it was continued."""
    workdir = str(tmp_path.resolve())
    for subject in ("one", "two"):
        earlier, _ = state_in(tmp_path, make_client, ANSWERS)
        cli.send(subject, earlier, EVENTS)
    before = memory.list_conversations(workdir)
    marks = [memory.conversation_mark(workdir, c["id"]) for c in before]

    continued, _ = state_in(tmp_path, make_client, ANSWERS, resume=True)  # terminallm --continue
    fresh, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.handle_command("/resume 1", fresh, EVENTS)  # the same one, chosen in the list
    assert texts(continued.agent.messages) == texts(fresh.agent.messages) == ["two", "answer 1"]
    assert memory.list_conversations(workdir) == before
    assert [memory.conversation_mark(workdir, c["id"]) for c in before] == marks
    # An older one that is chosen becomes the most recent: the one --continue goes on with.
    cli.handle_command("/resume 2", fresh, EVENTS)
    assert [c["title"] for c in memory.list_conversations(workdir)] == ["one", "two"]


def test_a_conversation_that_another_session_went_on_with_can_be_taken_from_the_list(
    make_client, tmp_path, monkeypatch, capsys,
):
    """Its row shows that other copy: it is not what is on this screen, and it can be chosen."""
    workdir = str(tmp_path.resolve())
    start, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("shared start", start, EVENTS)
    one, _ = state_in(tmp_path, make_client, ANSWERS, resume=True)
    two, _ = state_in(tmp_path, make_client, ANSWERS, resume=True)
    cli.send("said in the second terminal", two, EVENTS)
    shown(capsys)

    monkeypatch.setattr(ui, "ask_conversation", lambda: None)
    cli.handle_command("/resume", one, EVENTS)
    said_ = shown(capsys)
    assert "shared start (continued in another session)" in said_ and "(in progress)" not in said_
    cli.handle_command("/resume 1", one, EVENTS)
    assert "Continuing: shared start (4 messages)." in shown(capsys)
    assert texts(one.agent.messages) == ["shared start", "answer 1", "said in the second terminal", "answer 1"]
    # It is the one in progress here from now on, and the next to speak goes on in place.
    cli.handle_command("/resume 1", one, EVENTS)
    assert "That is the conversation in progress." in shown(capsys)
    cli.send("and from the first terminal", one, EVENTS)
    assert "another session" not in shown(capsys) and len(memory.list_conversations(workdir)) == 1


def test_clear_leaves_what_another_session_saved_under_the_same_conversation(make_client, tmp_path, capsys):
    """Once another session has saved it, the copy on disk is no longer this session's to remove."""
    workdir = str(tmp_path.resolve())
    start, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("shared start", start, EVENTS)
    one, _ = state_in(tmp_path, make_client, ANSWERS, resume=True)
    two, _ = state_in(tmp_path, make_client, ANSWERS, resume=True)
    cli.send("said in the second terminal", two, EVENTS)
    shown(capsys)

    cli.handle_command("/clear", one, EVENTS)
    said_ = shown(capsys)
    assert "Conversation cleared." in said_ and "another session" not in said_ and one.agent.messages == []
    kept, _ = memory.load_conversation(workdir, two.conversation_id)
    assert texts(kept) == ["shared start", "answer 1", "said in the second terminal", "answer 1"]
    # What the first terminal says next is a conversation of its own, and the second goes on in place.
    cli.send("a new subject", one, EVENTS)
    cli.send("more in the second terminal", two, EVENTS)
    assert "continued in another session" not in shown(capsys)
    listed = memory.list_conversations(workdir)
    assert [(c["title"], c["messages"]) for c in listed] == [("shared start", 6), ("a new subject", 2)]


def test_an_old_conversation_in_use_elsewhere_gives_no_false_alarm(make_client, tmp_path, monkeypatch, capsys):
    """The save was made: neither a warning that it was not, nor a conversation taken for another session's."""
    workdir = str(tmp_path.resolve())
    made = [f"{n:08x}" for n in range(memory.MAX_CONVERSATIONS)]
    for conversation_id in made:
        memory.save_conversation(workdir, conversation_id, said("q", "a"))
    state, _ = state_in(tmp_path, make_client, ANSWERS)

    with monkeypatch.context() as for_now:
        in_use(for_now, memory._conversation_file(workdir, made[0]))
        cli.send("one more than is kept", state, EVENTS)
        first_id = state.conversation_id
        cli.send("and then?", state, EVENTS)
        said_ = shown(capsys)
        assert "Could not save" not in said_ and "continued in another session" not in said_
        assert state.conversation_id == first_id
        assert memory.list_conversations(workdir)[0]["messages"] == 4
        # /resume clear says what it could not remove instead of saying that nothing is left.
        cli.handle_command("/resume clear", state, EVENTS)
        said_ = shown(capsys)
        assert f"forgotten: {memory.MAX_CONVERSATIONS - 1}. Still there: 1" in said_
        assert "/resume clear tries again" in said_
        cli.handle_command("/resume clear", state, EVENTS)  # nothing removed this time, and one is still there
        assert "forgotten: 0. Still there: 1" in shown(capsys)
    cli.handle_command("/resume clear", state, EVENTS)
    assert "forgotten: 1. The one in progress is kept." in shown(capsys)
    assert [c["id"] for c in memory.list_conversations(workdir)] == [first_id]


def test_resume_lists_the_conversations_and_continues_the_one_chosen(make_client, tmp_path, monkeypatch, capsys):
    workdir = str(tmp_path.resolve())
    older, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("the parser\nwith details on a second line", older, EVENTS)
    state, runtime = state_in(tmp_path, make_client, ANSWERS)
    cli.send("the release notes", state, EVENTS)
    in_progress = state.conversation_id
    state.agent.context_tokens = 5_000
    before = memory.list_conversations(workdir)
    shown(capsys)

    asked = []
    monkeypatch.setattr(ui, "ask_conversation", lambda: asked.append(1) or 2)
    assert cli.handle_command("/resume", state, EVENTS) is True
    said_ = shown(capsys)
    assert asked == [1]
    assert "the release notes (in progress)" in said_ and "the parser" in said_ and "2026-12-22 10:00" in said_
    assert "Continuing: the parser (2 messages)." in said_

    assert state.conversation_id == older.conversation_id
    assert texts(state.agent.messages) == ["the parser\nwith details on a second line", "answer 1"]
    # The size of the conversation that was left says nothing about this one.
    assert state.agent.context_tokens == 0 and "conversation continued (2 messages)" in cli.status_bar(state)
    # The conversation that was left is as it was, and the one chosen is now the most recent:
    # it is the one --continue will go on with.
    after = memory.list_conversations(workdir)
    assert [c["id"] for c in after] == [older.conversation_id, in_progress]
    assert after[1] == before[0]
    cli.send("go on", state, EVENTS)
    assert texts(runtime.requests[-1]["messages"])[-1] == "go on"
    listed = memory.list_conversations(workdir)
    assert [(c["id"], c["title"], c["messages"]) for c in listed] == [
        (older.conversation_id, "the parser", 4), (in_progress, "the release notes", 2)]
    assert_valid_history(state.agent.messages)


def test_the_status_line_says_continued_only_for_a_conversation_that_was(make_client, tmp_path, capsys):
    """Its size is not known before the next answer; any other conversation is described as before."""
    refused = ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "ConverseStream")
    script = [ANSWERS[0], ([{"text": "the summary"}], "end_turn")]
    state, _ = state_in(tmp_path, make_client, script)
    assert "new conversation" in cli.status_bar(state)
    cli.send("the parser", state, EVENTS)
    assert "context 15 tokens" in cli.status_bar(state)
    cli.handle_command("/compact", state, EVENTS)
    assert state.agent.context_tokens == 0 and len(state.agent.messages) == 1
    assert "continued" not in cli.status_bar(state)  # nothing was continued in this session

    again, _ = state_in(tmp_path, make_client, [refused, *ANSWERS], resume=True)
    assert "conversation continued (1 message)" in cli.status_bar(again)
    assert ui.count_messages(1) == "1 message" and ui.count_messages(2) == "2 messages"
    assert cli.send("go on", again, EVENTS) is None  # refused before any answer: taken back, nothing changed
    assert "conversation continued (1 message)" in cli.status_bar(again)
    cli.send("go on", again, EVENTS)
    assert "context 15 tokens" in cli.status_bar(again) and "continued" not in cli.status_bar(again)
    again.agent.context_tokens = 0  # what a model that reports no usage leaves
    assert "continued" not in cli.status_bar(again)
    shown(capsys)

    third, _ = state_in(tmp_path, make_client, ANSWERS, resume=True)
    assert "Continuing" not in shown(capsys)  # that line is the caller's to print
    assert "conversation continued (2 messages)" in cli.status_bar(third)  # the summary and what follows it, the answer
    cli.handle_command("/clear", third, EVENTS)
    assert "new conversation" in cli.status_bar(third)


def test_looking_at_the_list_changes_nothing_on_disk(make_client, tmp_path, monkeypatch, capsys):
    """The numbers of a list stay true until a conversation is chosen or something is said."""
    workdir = str(tmp_path.resolve())
    for subject in ("one", "two"):
        earlier, _ = state_in(tmp_path, make_client, ANSWERS)
        cli.send(subject, earlier, EVENTS)
    state, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("three", state, EVENTS)
    before = memory.list_conversations(workdir)
    messages, in_progress = list(state.agent.messages), state.conversation_id

    for answer, told in ((None, "Nothing changed."), (0, "No conversation has that"), (9, "No conversation has that")):
        monkeypatch.setattr(ui, "ask_conversation", lambda answer=answer: answer)
        cli.handle_command("/resume", state, EVENTS)
        assert told in shown(capsys)
        assert state.agent.messages == messages and state.conversation_id == in_progress
        assert memory.list_conversations(workdir) == before
    # So the third of the list shown is still the third when its number is typed.
    cli.handle_command("/resume 3", state, EVENTS)
    assert "Continuing: one (2 messages)." in shown(capsys)


def test_resume_with_a_number_and_what_it_refuses(make_client, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ui, "ask_conversation", lambda: pytest.fail("a number was given: nothing to ask"))
    older, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("the parser", older, EVENTS)
    state, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("the release notes", state, EVENTS)
    before = list(state.agent.messages)
    shown(capsys)

    for argument, answer in (("1", "That is the conversation in progress."), ("3", "No conversation has that number"),
                             ("0", "No conversation has that number"), ("two", "No conversation has that number"),
                             ("-1", "No conversation has that number"), ("1.5", "No conversation has that number"),
                             ("9" * 5_000, "No conversation has that number")):
        cli.handle_command(f"/resume {argument}", state, EVENTS)
        assert answer in shown(capsys) and state.agent.messages == before

    cli.handle_command("/resume  2 ", state, EVENTS)
    assert "Continuing: the parser (2 messages)." in shown(capsys)
    assert state.conversation_id == older.conversation_id


def test_resume_clear_forgets_the_others(make_client, tmp_path, capsys):
    workdir = str(tmp_path.resolve())
    for subject in ("one", "two"):
        earlier, _ = state_in(tmp_path, make_client, ANSWERS)
        cli.send(subject, earlier, EVENTS)
    state, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("three", state, EVENTS)
    shown(capsys)

    cli.handle_command("/resume CLEAR", state, EVENTS)
    assert "forgotten: 2. The one in progress is kept." in shown(capsys)
    assert [c["title"] for c in memory.list_conversations(workdir)] == ["three"]
    cli.handle_command("/resume clear", state, EVENTS)
    assert "No other saved conversation in this folder." in shown(capsys)
    # In a session where nothing was said there is no conversation in progress to speak of.
    silent, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.handle_command("/resume clear", silent, EVENTS)
    assert shown(capsys) == "✓ Saved conversations of this folder forgotten: 1." and ids(workdir) == []


def test_with_the_memory_off_nothing_is_saved_but_what_was_can_be_continued_or_forgotten(
    make_client, tmp_path, monkeypatch, capsys,
):
    workdir = str(tmp_path.resolve())
    off, _ = state_in(tmp_path, make_client, ANSWERS, memory_enabled=False)
    monkeypatch.setattr(ui, "ask_conversation", lambda: pytest.fail("nothing to choose from"))
    cli.send("not kept", off, EVENTS)
    shown(capsys)
    cli.handle_command("/resume", off, EVENTS)
    assert 'No saved conversation in this folder, and none is being saved: "memory_enabled" is false' in shown(capsys)
    assert memory.list_conversations(workdir) == []

    # Conversations saved before the memory was turned off are still there.
    memory.save_conversation(workdir, "aaaaaaaa", said("from before", "yes"))
    memory.save_conversation(workdir, "bbbbbbbb", said("from before too", "yes"))
    before = memory.list_conversations(workdir)
    monkeypatch.setattr(ui, "ask_conversation", lambda: 2)
    cli.handle_command("/resume", off, EVENTS)
    said_ = shown(capsys)
    assert "these conversations were saved before, and nothing said now is being saved" in said_
    # The conversation on screen is kept nowhere: the list says what choosing does to it.
    assert "Continuing one of them drops the conversation in progress." in said_
    assert "Continuing: from before (2 messages)." in said_ and texts(off.agent.messages) == ["from before", "yes"]
    nothing_said, _ = state_in(tmp_path, make_client, ANSWERS, memory_enabled=False)
    cli.handle_command("/resume 9", nothing_said, EVENTS)
    said_ = shown(capsys)
    assert "nothing said now is being saved." in said_ and "drops the conversation" not in said_
    cli.send("said with the memory off", off, EVENTS)
    assert memory.list_conversations(workdir) == before  # neither written nor even dated again

    cli.handle_command("/resume clear", off, EVENTS)
    said_ = shown(capsys)
    assert "Saved conversations of this folder forgotten: 2." in said_ and "is kept" not in said_
    assert memory.list_conversations(workdir) == []


def test_resume_says_so_when_there_is_nothing(make_client, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ui, "ask_conversation", lambda: pytest.fail("nothing to choose from"))
    state, _ = state_in(tmp_path, make_client, ANSWERS)
    for command in ("/resume", "/resume 1"):
        cli.handle_command(command, state, EVENTS)
        assert shown(capsys) == "· No saved conversation in this folder."
    cli.handle_command("/resume clear", state, EVENTS)
    assert shown(capsys) == "· No other saved conversation in this folder."


def test_a_conversation_that_vanished_between_the_list_and_the_choice_is_reported(
    make_client, tmp_path, monkeypatch, capsys,
):
    older, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("the parser", older, EVENTS)
    state, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("the release notes", state, EVENTS)
    before = list(state.agent.messages)

    def chooses_then_it_goes():
        memory._conversation_file(str(tmp_path.resolve()), older.conversation_id).unlink()
        return 2

    monkeypatch.setattr(ui, "ask_conversation", chooses_then_it_goes)
    cli.handle_command("/resume", state, EVENTS)
    assert "can no longer be read" in shown(capsys) and state.agent.messages == before


@pytest.mark.parametrize("failure", [
    TypeError("Object of type set is not JSON serializable"),
    OSError(28, "No space left on device"),
    RecursionError("maximum recursion depth exceeded"),  # a tool input nested deeper than can be written
])
def test_a_save_that_cannot_be_made_is_a_warning_not_the_end_of_the_session(
    make_client, tmp_path, monkeypatch, capsys, failure,
):
    workdir = str(tmp_path.resolve())
    refused = ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "ConverseStream")
    state, _ = state_in(tmp_path, make_client, [ANSWERS[0], refused, *ANSWERS])

    def breaks(*args, **kwargs):
        raise failure

    with monkeypatch.context() as for_now:
        for_now.setattr(memory.json, "dump", breaks)
        assert cli.send("hello", state, EVENTS) is not None
        assert "Could not save the conversation" in shown(capsys)
        assert_valid_history(state.agent.messages)
    assert memory.list_conversations(workdir) == [] and state.unsaved is True
    # It is tried again at the next occasion, were it a message that is taken back.
    assert cli.send("refused by the service", state, EVENTS) is None
    assert [c["messages"] for c in memory.list_conversations(workdir)] == [2] and state.unsaved is False
    # And the conversation goes on, saved whole, with no false alarm.
    cli.send("and then?", state, EVENTS)
    assert "continued in another session" not in shown(capsys)
    assert [c["messages"] for c in memory.list_conversations(workdir)] == [4]


def test_what_a_failed_save_left_unsaved_is_saved_before_another_conversation_takes_its_place(
    make_client, tmp_path, monkeypatch, capsys,
):
    workdir = str(tmp_path.resolve())
    memory.save_conversation(workdir, "bbbbbbbb", said("another subject", "yes"))
    state, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("first", state, EVENTS)
    mine = state.conversation_id

    def breaks(*args, **kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as for_now:
        for_now.setattr(memory.json, "dump", breaks)
        cli.send("second, the important one", state, EVENTS)
        assert "Could not save the conversation" in shown(capsys) and state.unsaved is True
    cli.handle_command("/resume 2", state, EVENTS)
    assert "could not be saved" not in shown(capsys) and state.conversation_id == "bbbbbbbb"
    whole = ["first", "answer 1", "second, the important one", "answer 2"]
    assert texts(memory.load_conversation(workdir, mine)[0]) == whole
    cli.handle_command("/resume 2", state, EVENTS)
    assert state.conversation_id == mine and texts(state.agent.messages) == whole


def test_the_conversation_chosen_is_the_last_one_even_when_the_one_left_had_to_be_saved_first(
    make_client, tmp_path, monkeypatch, capsys,
):
    """The save that was owed to the one left makes it the most recent: the one chosen is written after it."""
    workdir = str(tmp_path.resolve())
    memory.save_conversation(workdir, "bbbbbbbb", said("the parser", "Done."))
    state, _ = state_in(tmp_path, make_client, ANSWERS)

    def breaks(*args, **kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as for_now:
        for_now.setattr(memory.json, "dump", breaks)
        cli.send("the release notes", state, EVENTS)
    cli.handle_command("/resume 1", state, EVENTS)  # row 1 of the list: the only conversation saved so far
    assert "Continuing: the parser (2 messages)." in shown(capsys)
    assert [c["title"] for c in memory.list_conversations(workdir)] == ["the parser", "the release notes"]
    again, _ = state_in(tmp_path, make_client, ANSWERS, resume=True)
    assert texts(again.agent.messages) == ["the parser", "Done."]


def test_a_save_that_failed_with_nothing_new_in_it_drops_nothing(make_client, tmp_path, monkeypatch, capsys):
    """Coming to a conversation writes it again; if that fails, everything said is on disk all the same."""
    workdir = str(tmp_path.resolve())
    memory.save_conversation(workdir, "bbbbbbbb", said("another subject", "yes"))
    (tmp_path / "a.py").write_text("x = 1\n")
    refused = ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "ConverseStream")
    script = [([WRITES], "tool_use"), ([{"text": "done"}], "end_turn"), refused, *ANSWERS]
    state, runtime = state_in(tmp_path, make_client, script, Permissions(mode="auto"))
    cli.send("set x to 2", state, EVENTS)
    mine = state.conversation_id
    cli.handle_command("/resume 2", state, EVENTS)
    shown(capsys)

    def breaks(*args, **kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as for_now:
        for_now.setattr(memory.json, "dump", breaks)
        cli.handle_command("/resume 2", state, EVENTS)  # back: the save on arrival fails
        assert "Could not save the conversation" in shown(capsys)
        assert state.conversation_id == mine and (state.unsaved, state.unsaved_words) == (True, False)
        assert cli.send("refused by the service", state, EVENTS) is None  # the save is tried again, and fails
        assert "Could not save the conversation" in shown(capsys)
        assert (state.unsaved, state.unsaved_words) == (True, False)
        cli.handle_command("/resume 1", state, EVENTS)  # and away again, the save still failing
        said_ = shown(capsys)
        assert "Could not save the conversation" in said_ and "is dropped" not in said_
        assert (state.unsaved, state.unsaved_words) == (False, False)
    # The conversation is whole on disk, and its model is still the one to tell about an undo.
    assert len(memory.load_conversation(workdir, mine)[0]) == 4
    cli.handle_command("/undo", state, EVENTS)
    assert list(state.undo_notes) == [mine] and "your file changes" in state.undo_notes[mine]


def test_forgetting_the_others_first_saves_the_one_in_progress_when_a_save_is_owed(
    make_client, tmp_path, monkeypatch, capsys,
):
    workdir = str(tmp_path.resolve())
    memory.save_conversation(workdir, "bbbbbbbb", said("another subject", "yes"))
    state, _ = state_in(tmp_path, make_client, ANSWERS)

    def breaks(*args, **kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as for_now:
        for_now.setattr(memory.json, "dump", breaks)
        cli.send("mine", state, EVENTS)
        shown(capsys)
        cli.handle_command("/resume clear", state, EVENTS)  # the disk still refuses
        said_ = shown(capsys)
        assert "forgotten: 1. The one in progress could not be saved." in said_ and "is kept" not in said_
        assert ids(workdir) == [] and state.unsaved is True
    memory.save_conversation(workdir, "cccccccc", said("yet another", "yes"))
    cli.handle_command("/resume clear", state, EVENTS)  # the disk works again
    assert "forgotten: 1. The one in progress is kept." in shown(capsys)
    assert [c["title"] for c in memory.list_conversations(workdir)] == ["mine"] and state.unsaved is False


def test_a_conversation_that_could_not_be_saved_is_said_to_be_dropped_and_no_note_waits_for_it(
    make_client, tmp_path, monkeypatch, capsys,
):
    workdir = str(tmp_path.resolve())
    memory.save_conversation(workdir, "bbbbbbbb", said("another subject", "yes"))
    (tmp_path / "a.py").write_text("x = 1\n")
    script = [([WRITES], "tool_use"), ([{"text": "done"}], "end_turn"), *ANSWERS]
    state, runtime = state_in(tmp_path, make_client, script, Permissions(mode="auto"))

    def breaks(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(memory.json, "dump", breaks)  # until the end: nothing can be written
    cli.send("set x to 2", state, EVENTS)
    shown(capsys)
    cli.handle_command("/resume 1", state, EVENTS)
    said_ = shown(capsys)
    assert "could not be saved: what was said in it since its last save is dropped" in said_
    assert "Continuing: another subject (2 messages)." in said_
    assert (state.unsaved, state.unsaved_words) == (False, False)  # nothing is owed to the one that came
    # Its model is gone with it: an undo of what it changed is told as someone else's, and no note waits.
    cli.handle_command("/undo", state, EVENTS)
    assert (tmp_path / "a.py").read_text() == "x = 1\n"
    assert "made in another conversation" in state.undo_note and state.undo_notes == {}
    cli.send("hello", state, EVENTS)
    assert "your file changes" not in runtime.requests[-1]["messages"][-1]["content"][0]["text"]


def test_clear_says_so_when_the_saved_copy_cannot_be_removed(make_client, tmp_path, monkeypatch, capsys):
    workdir = str(tmp_path.resolve())
    state, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("a subject I want gone", state, EVENTS)
    cleared = state.conversation_id
    shown(capsys)

    with monkeypatch.context() as for_now:
        in_use(for_now, memory._conversation_file(workdir, cleared))
        cli.handle_command("/clear", state, EVENTS)
    said_ = shown(capsys)
    assert "could not be removed" in said_ and "/resume still lists it" in said_ and "Could not save" not in said_
    assert "Conversation cleared." in said_ and state.agent.messages == [] and state.unsaved is False
    assert ids(workdir) == [cleared]
    # The way out that the message gives.
    cli.handle_command("/resume 1", state, EVENTS)
    cli.handle_command("/clear", state, EVENTS)
    assert ids(workdir) == [] and "could not be removed" not in shown(capsys)


def test_the_last_occasion_to_save_what_is_owed_is_on_leaving(make_client, tmp_path, monkeypatch, capsys):
    """And the line printed then does not promise what --continue would not find."""
    monkeypatch.chdir(tmp_path)
    workdir = str(tmp_path.resolve())
    real, failures = memory._write, [OSError(28, "No space left on device")]

    def fails_once(*args, **kwargs):
        if failures:
            raise failures.pop()
        real(*args, **kwargs)

    monkeypatch.setattr(memory, "_write", fails_once)
    script = [([{"text": "Hello."}], "end_turn"), ([{"text": "a summary"}], "end_turn")]
    assert interactive(monkeypatch, make_client, script, "hello", resume=False) == 0
    said_ = shown(capsys)
    assert "Could not save the conversation" in said_ and "Continue it later with: terminallm --continue" in said_
    assert [(c["title"], c["messages"]) for c in memory.list_conversations(workdir)] == [("hello", 2)]

    def always_fails(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(memory, "_write", always_fails)
    assert interactive(monkeypatch, make_client, script, "something else", resume=False) == 0
    said_ = shown(capsys)
    assert said_.count("Could not save the conversation") == 2 and said_.endswith("✓ Session saved.")
    assert len(memory.list_conversations(workdir)) == 1


def test_the_closing_line_promises_nothing_when_the_save_owed_on_leaving_held_nothing_new(
    make_client, tmp_path, monkeypatch, capsys,
):
    """A conversation chosen in the list, whose save on arrival failed, is not the one --continue would open."""
    monkeypatch.chdir(tmp_path)
    workdir = str(tmp_path.resolve())
    memory.save_conversation(workdir, "aaaaaaaa", said("the older subject", "yes"))
    memory.save_conversation(workdir, "bbbbbbbb", said("the most recent subject", "ok"))

    def always_fails(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(memory, "_write", always_fails)
    script = [([{"text": "a summary"}], "end_turn")]
    assert interactive(monkeypatch, make_client, script, "/resume 2", resume=False) == 0
    said_ = shown(capsys)
    assert "Continuing: the older subject (2 messages)." in said_ and said_.endswith("✓ Session saved.")
    assert ids(workdir) == ["bbbbbbbb", "aaaaaaaa"]  # what --continue opens is not what was on screen


# ── What goes with a conversation, and what does not ─────────────────────────

WRITES = {"toolUse": {"toolUseId": "t1", "name": "write_file", "input": {"path": "a.py", "content": "x = 2\n"}}}


def changing_session(tmp_path, make_client):
    """A session where the model changed a.py in one conversation, with another conversation saved beside it."""
    (tmp_path / "a.py").write_text("x = 1\n")
    script = [([WRITES], "tool_use"), ([{"text": "done"}], "end_turn"), *ANSWERS]
    state, runtime = state_in(tmp_path, make_client, script, Permissions(mode="auto"))
    cli.send("set x to 2", state, EVENTS)
    memory.save_conversation(str(tmp_path.resolve()), "bbbbbbbb", said("another subject", "yes"))
    return state, runtime


def test_a_note_about_an_undo_waits_for_the_conversation_it_is_about(make_client, tmp_path):
    state, runtime = changing_session(tmp_path, make_client)
    changed = state.conversation_id
    cli.handle_command("/undo", state, EVENTS)
    assert (tmp_path / "a.py").read_text() == "x = 1\n" and "undid your file changes" in state.undo_note

    cli.handle_command("/resume 1", state, EVENTS)  # the other conversation, saved last
    assert state.conversation_id == "bbbbbbbb" and state.undo_note == ""
    cli.send("hello", state, EVENTS)
    assert "undid" not in runtime.requests[-1]["messages"][-1]["content"][0]["text"]

    cli.handle_command("/resume 2", state, EVENTS)  # back to the conversation whose model wrote the file
    assert state.conversation_id == changed
    cli.send("thanks", state, EVENTS)
    told = runtime.requests[-1]["messages"][-1]["content"][0]["text"]
    assert "the user undid your file changes" in told and "a.py" in told and told.endswith("thanks")
    assert state.undo_note == "" and state.undo_notes == {}
    assert_valid_history(state.agent.messages)


def test_an_undo_made_from_another_conversation_tells_each_model_what_is_true_for_it(make_client, tmp_path):
    state, runtime = changing_session(tmp_path, make_client)
    changed = state.conversation_id
    cli.handle_command("/resume 1", state, EVENTS)
    cli.send("hello", state, EVENTS)  # a turn of this other conversation, which changes no file
    cli.handle_command("/undo", state, EVENTS)  # still possible: the history of changes is the session's
    assert (tmp_path / "a.py").read_text() == "x = 1\n"

    cli.send("and now?", state, EVENTS)
    told = runtime.requests[-1]["messages"][-1]["content"][0]["text"]
    assert "made in another conversation" in told and "your file changes" not in told and "a.py" in told

    cli.handle_command("/resume 2", state, EVENTS)
    assert state.conversation_id == changed
    cli.send("thanks", state, EVENTS)
    assert "the user undid your file changes" in runtime.requests[-1]["messages"][-1]["content"][0]["text"]
    assert state.undo_note == "" and state.undo_notes == {}


def test_a_change_belongs_to_the_conversation_of_the_turn_that_made_it(make_client, tmp_path):
    """Not to the conversation of an earlier turn that changed nothing."""
    memory.save_conversation(str(tmp_path.resolve()), "bbbbbbbb", said("another subject", "yes"))
    (tmp_path / "a.py").write_text("x = 1\n")
    script = [ANSWERS[0], ([WRITES], "tool_use"), ([{"text": "done"}], "end_turn"), *ANSWERS]
    state, runtime = state_in(tmp_path, make_client, script, Permissions(mode="auto"))
    cli.send("hello", state, EVENTS)  # nothing changed in this first conversation
    cli.handle_command("/resume 2", state, EVENTS)
    assert state.conversation_id == "bbbbbbbb"
    cli.send("set x to 2", state, EVENTS)
    cli.handle_command("/undo", state, EVENTS)
    assert (tmp_path / "a.py").read_text() == "x = 1\n"

    cli.send("thanks", state, EVENTS)
    told = runtime.requests[-1]["messages"][-1]["content"][0]["text"]
    assert "the user undid your file changes" in told and state.undo_notes == {}


def test_after_a_conversation_became_two_an_undo_is_still_about_the_one_in_progress(make_client, tmp_path, capsys):
    """The changes made in this session follow its conversation under its new id, and only those."""
    start, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("shared start", start, EVENTS)
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "b.py").write_text("y = 1\n")
    writes_b = {"toolUse": {"toolUseId": "t2", "name": "write_file", "input": {"path": "b.py", "content": "y = 2\n"}}}
    script = [([writes_b], "tool_use"), ([{"text": "done"}], "end_turn"),
              ([WRITES], "tool_use"), ([{"text": "done"}], "end_turn"), *ANSWERS]
    one, runtime = state_in(tmp_path, make_client, script, Permissions(mode="auto"))
    cli.send("set y to 2", one, EVENTS)  # a change in a conversation of its own
    other = one.conversation_id
    cli.handle_command("/resume 2", one, EVENTS)  # then the shared one, which a second terminal goes on with
    shared = one.conversation_id
    two, _ = state_in(tmp_path, make_client, ANSWERS, resume=True)
    cli.send("said in the second terminal", two, EVENTS)
    assert two.conversation_id == shared == start.conversation_id
    shown(capsys)

    cli.send("set x to 2", one, EVENTS)
    assert "continued in another session" in shown(capsys) and one.conversation_id not in (shared, other)
    cli.handle_command("/undo", one, EVENTS)
    assert (tmp_path / "a.py").read_text() == "x = 1\n"
    cli.send("thanks", one, EVENTS)
    told = runtime.requests[-1]["messages"][-1]["content"][0]["text"]
    assert "the user undid your file changes" in told and "another conversation" not in told
    assert one.undo_note == "" and one.undo_notes == {}
    assert_valid_history(one.agent.messages)
    # The change made before, in the other conversation, is still that conversation's.
    cli.handle_command("/undo", one, EVENTS)
    assert (tmp_path / "b.py").read_text() == "y = 1\n"
    assert "made in another conversation" in one.undo_note and list(one.undo_notes) == [other]


def test_a_note_that_went_with_a_message_is_not_sent_again(make_client, tmp_path):
    """Even when the turn it went with was interrupted after the model had read it.
    A message that is taken back takes the note back with it."""
    (tmp_path / "a.py").write_text("x = 1\n")
    refused = ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "ConverseStream")
    script = [([WRITES], "tool_use"), ([{"text": "done"}], "end_turn"), refused,
              ([tool_use("list_dir", {"path": "."})], "tool_use"), KeyboardInterrupt(), *ANSWERS]
    state, runtime = state_in(tmp_path, make_client, script, Permissions(mode="auto"))
    cli.send("set x to 2", state, EVENTS)
    cli.handle_command("/undo", state, EVENTS)
    assert "undid your file changes" in state.undo_note

    assert cli.send("hello?", state, EVENTS) is None  # refused before any answer: the model has not read the note
    assert "undid your file changes" in state.undo_note
    assert cli.send("what is in the folder?", state, EVENTS) is None  # interrupted, and the turn is kept
    assert state.undo_note == ""
    cli.send("go on", state, EVENTS)
    sent = [block.get("text", "") for message in runtime.requests[-1]["messages"] for block in message["content"]]
    assert sum("undid your file changes" in text for text in sent) == 1
    assert_valid_history(state.agent.messages)


@pytest.mark.parametrize("undo_before_leaving", [True, False])
def test_with_the_memory_off_no_note_waits_for_a_conversation_that_was_dropped(
    make_client, tmp_path, undo_before_leaving,
):
    """What was said in it is kept nowhere: the copy that comes back never made the change."""
    workdir = str(tmp_path.resolve())
    memory.save_conversation(workdir, "aaaaaaaa", said("the parser", "Done."))
    memory.save_conversation(workdir, "bbbbbbbb", said("another subject", "yes"))
    (tmp_path / "a.py").write_text("x = 1\n")
    script = [([WRITES], "tool_use"), ([{"text": "done"}], "end_turn"), *ANSWERS]
    state, runtime = state_in(tmp_path, make_client, script, Permissions(mode="auto"), memory_enabled=False)
    cli.handle_command("/resume 2", state, EVENTS)
    assert state.conversation_id == "aaaaaaaa"
    cli.send("set x to 2", state, EVENTS)
    if undo_before_leaving:
        cli.handle_command("/undo", state, EVENTS)
    cli.handle_command("/resume 1", state, EVENTS)
    if not undo_before_leaving:
        cli.handle_command("/undo", state, EVENTS)
        assert "made in another conversation" in state.undo_note
    assert (tmp_path / "a.py").read_text() == "x = 1\n" and state.undo_notes == {}

    # A note for a conversation left as it is on disk waits for it, as with the memory on.
    waiting = "made in another conversation" in state.undo_note
    cli.handle_command("/resume 2", state, EVENTS)  # the parser again, as it was saved: the change is not in it
    assert texts(state.agent.messages) == ["the parser", "Done."] and state.said_here is False
    parked = "made in another conversation" in state.undo_notes.get("bbbbbbbb", "")
    assert parked is waiting is (not undo_before_leaving)
    cli.send("thanks", state, EVENTS)
    assert runtime.requests[-1]["messages"][-1]["content"][0]["text"] == "thanks"


def test_after_clear_no_note_waits_for_a_conversation_that_can_no_longer_be_continued(make_client, tmp_path):
    """With the memory off the copy that can come back is the one from before the change."""
    workdir = str(tmp_path.resolve())
    memory.save_conversation(workdir, "aaaaaaaa", said("the parser", "Done."))
    (tmp_path / "a.py").write_text("x = 1\n")
    script = [([WRITES], "tool_use"), ([{"text": "done"}], "end_turn"), *ANSWERS]
    state, runtime = state_in(tmp_path, make_client, script, Permissions(mode="auto"), memory_enabled=False)
    cli.handle_command("/resume 1", state, EVENTS)
    cli.send("set x to 2", state, EVENTS)
    cli.handle_command("/clear", state, EVENTS)
    cli.handle_command("/resume 1", state, EVENTS)
    cli.handle_command("/undo", state, EVENTS)
    assert (tmp_path / "a.py").read_text() == "x = 1\n" and state.undo_notes == {}
    cli.send("thanks", state, EVENTS)
    told = runtime.requests[-1]["messages"][-1]["content"][0]["text"]
    assert "made in another conversation" in told and "your file changes" not in told


def test_after_clear_no_note_waits_even_when_another_session_saves_the_conversation_again(make_client, tmp_path):
    """The copy that comes back under the same id is the other terminal's, from before the change."""
    start, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("shared start", start, EVENTS)
    (tmp_path / "a.py").write_text("x = 1\n")
    script = [([WRITES], "tool_use"), ([{"text": "done"}], "end_turn"), *ANSWERS]
    one, runtime = state_in(tmp_path, make_client, script, Permissions(mode="auto"), resume=True)
    two, _ = state_in(tmp_path, make_client, ANSWERS, resume=True)
    cli.send("set x to 2", one, EVENTS)
    cli.handle_command("/clear", one, EVENTS)  # its own copy: removed
    cli.send("still here", two, EVENTS)  # the second terminal, which had it open, saves it again
    assert texts(memory.load_conversation(str(tmp_path.resolve()), start.conversation_id)[0]) == [
        "shared start", "answer 1", "still here", "answer 1"]

    cli.handle_command("/undo", one, EVENTS)
    assert (tmp_path / "a.py").read_text() == "x = 1\n" and one.undo_notes == {}
    cli.handle_command("/resume 1", one, EVENTS)
    cli.send("thanks", one, EVENTS)
    assert runtime.requests[-1]["messages"][-1]["content"][0]["text"] == "thanks"


def test_after_a_clear_that_left_the_saved_copy_its_model_is_still_told_of_an_undo(
    make_client, tmp_path, monkeypatch,
):
    """The copy that stayed holds the change: continued again, it is its own."""
    workdir = str(tmp_path.resolve())
    (tmp_path / "a.py").write_text("x = 1\n")
    script = [([WRITES], "tool_use"), ([{"text": "done"}], "end_turn"), *ANSWERS]
    state, runtime = state_in(tmp_path, make_client, script, Permissions(mode="auto"))
    cli.send("set x to 2", state, EVENTS)
    changed = state.conversation_id
    with monkeypatch.context() as for_now:
        in_use(for_now, memory._conversation_file(workdir, changed))
        cli.handle_command("/clear", state, EVENTS)
    cli.handle_command("/resume 1", state, EVENTS)
    assert state.conversation_id == changed
    cli.handle_command("/undo", state, EVENTS)
    cli.send("thanks", state, EVENTS)
    assert "the user undid your file changes" in runtime.requests[-1]["messages"][-1]["content"][0]["text"]


def test_what_was_said_in_a_conversation_left_during_the_session_is_part_of_the_session(make_client, tmp_path):
    workdir = str(tmp_path.resolve())
    memory.save_conversation(workdir, "bbbbbbbb", said("yesterday's subject", "yes"))
    state, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.send("today's work", state, EVENTS)
    today = state.conversation_id

    def recorded() -> list[str]:
        assert state.save_session(summarize=False) is None
        return [m["content"] for m in memory._load(memory._sessions_file())[-1]["messages"]]

    cli.handle_command("/resume 2", state, EVENTS)  # yesterday's conversation, looked at and left as it is
    assert recorded() == ["today's work", "answer 1"]
    # There and back with nothing more said, then on with today's: it is recorded once, whole.
    cli.handle_command("/resume 2", state, EVENTS)
    assert state.conversation_id == today and recorded() == ["today's work", "answer 1"]
    cli.send("more of today's work", state, EVENTS)
    assert recorded() == ["today's work", "answer 1", "more of today's work", "answer 2"]
    # A word in yesterday's as well, and back again: each conversation once, in the order they were left.
    cli.handle_command("/resume 2", state, EVENTS)
    cli.send("a word on yesterday's", state, EVENTS)
    cli.handle_command("/resume 2", state, EVENTS)
    assert state.conversation_id == today and recorded() == [
        "yesterday's subject", "yes", "a word on yesterday's", "answer 3",
        "today's work", "answer 1", "more of today's work", "answer 2",
    ]


def test_a_turn_kept_after_a_failure_is_part_of_the_session_whatever_the_length_of_the_history(make_client, tmp_path):
    """Compacted in the middle of the turn, the history can end as long as it began."""
    workdir = str(tmp_path.resolve())
    summary = [{"role": "user", "content": [{"text": COMPACT_PREFIX + "Earlier: the parser was fixed."}]}]
    memory.save_conversation(workdir, "aaaaaaaa", summary, "the parser")
    script = [
        ([tool_use("list_dir", {"path": "."})], "tool_use", {"inputTokens": 900, "outputTokens": 5}),
        ([{"text": "the summary of this turn"}], "end_turn"),
        KeyboardInterrupt(),
    ]
    state, _ = state_in(tmp_path, make_client, script, resume=True, compact_threshold=500)
    assert len(state.agent.messages) == 1 and state.said_here is False

    assert cli.send("list the files", state, EVENTS) is None
    assert len(state.agent.messages) == 1 and state.said_here is True
    assert "the summary of this turn" in state.agent.messages[0]["content"][0]["text"]
    assert_valid_history(state.agent.messages)
    assert state.save_session(summarize=False) is None
    assert "the summary of this turn" in memory._load(memory._sessions_file())[-1]["messages"][0]["content"]


def test_what_was_said_before_another_conversation_was_cleared_is_still_recorded_at_the_end(
    make_client, tmp_path, monkeypatch, capsys,
):
    monkeypatch.chdir(tmp_path)
    memory.save_conversation(str(tmp_path.resolve()), "bbbbbbbb", said("yesterday's subject", "yes"))
    script = [([{"text": "Done."}], "end_turn"), ([{"text": "a summary"}], "end_turn")]
    typed = ("today's work", "/resume 2", "/clear")  # the conversation on screen at the end is empty
    assert interactive(monkeypatch, make_client, script, *typed, resume=False) == 0

    assert "Session saved." in shown(capsys)
    recorded = memory._load(memory._sessions_file())[-1]
    assert [m["content"] for m in recorded["messages"]] == ["today's work", "Done."]
    assert recorded["summary"] == "a summary"


# ── What the user sees ───────────────────────────────────────────────────────

@pytest.mark.parametrize("typed, number", [
    ("\n", None), ("", None), ("2\n", 2), (" 3 \n", 3), ("abc\n", 0), ("-1\n", 0), ("\u00b2\n", 0), ("1.5\n", 0),
    ("9" * 5_000 + "\n", 0),
])
def test_the_answer_to_the_question_is_a_number_or_nothing(monkeypatch, typed, number):
    monkeypatch.setattr("sys.stdin", io.StringIO(typed))
    assert ui.ask_conversation() == number


def test_ctrl_c_at_the_question_is_no_answer(monkeypatch):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(Prompt, "ask", interrupted)
    assert ui.ask_conversation() is None


def test_the_list_shows_a_title_as_it_was_typed(monkeypatch):
    printed = io.StringIO()
    monkeypatch.setattr(ui, "console", Console(file=printed, width=100))
    rows = [
        {"id": "aaaaaaaa", "when": "[/x]", "title": "fix a:b:c and :tada: in [bold]x[/bold] [/red]", "messages": 2},
        {"id": "bbbbbbbb", "when": "2026-12-22 10:00", "title": "the other one", "messages": 14},
    ]
    ui.print_conversations(rows, current="aaaaaaaa")
    lines = printed.getvalue().splitlines()
    first = next(line for line in lines if "fix a:b:c" in line)
    assert "fix a:b:c and :tada: in [bold]x[/bold] [/red]  (in progress)" in first and "[/x]" in first
    assert any("the other one" in line and "(in progress)" not in line and " 14 " in line for line in lines)
    # The one on screen, saved since by another session: its row is that other copy, and says so.
    printed.truncate(0)
    ui.print_conversations(rows, elsewhere="bbbbbbbb")
    assert "the other one  (continued in another session)" in printed.getvalue()
    assert "(in progress)" not in printed.getvalue()

    # The lines that quote a title, or an error that quotes a path, show it as it is too.
    for number, say in enumerate((ui.print_success, ui.print_error, ui.print_warning, ui.print_info)):
        say(f"line {number}: a :tada: title [/red] (2 messages).")
        assert f"line {number}: a :tada: title [/red] (2 messages)." in printed.getvalue()


def test_the_help_fits_a_terminal_of_eighty_columns_where_it_names_these_commands(monkeypatch):
    printed = io.StringIO()
    monkeypatch.setattr(ui, "console", Console(file=printed, width=80))
    ui.print_help()
    lines = printed.getvalue().splitlines()
    for whole in ("/resume [number]    Continue another saved conversation of this folder",
                  "/resume clear       Forget the other saved conversations of this folder",
                  "`terminallm --continue` picks up the last conversation of this folder;",
                  "`terminallm --resume` lets you choose among the saved ones."):
        assert any(whole in line for line in lines), whole


# ── Starting with --resume ───────────────────────────────────────────────────

def test_the_flag_asks_for_a_choice_and_does_not_go_with_print(monkeypatch, capsys):
    monkeypatch.setattr(ui, "console", Console())  # on standard output: main has to move it itself
    assert parse_args(["--resume"]).pick is True and parse_args(["-c"]).pick is False
    assert parse_args(["--resume"]).resume is False  # --continue is the other one
    assert cli.main(["-p", "hello", "--resume"]) == 2
    refused = capsys.readouterr()
    assert refused.out == "" and "with --print, use --continue" in " ".join(refused.err.split())
    # With --json the answer is one JSON object, as for anything else that goes wrong in print mode.
    assert cli.main(["-p", "hello", "--resume", "--json"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False and "use --continue" in report["error"]


class Typed:
    """Stands in for the prompt: what the user types, line by line, then the end of input."""

    def __init__(self, *lines: str):
        self.lines = list(lines)

    def prompt(self, *args, **kwargs):
        if not self.lines:
            raise EOFError
        return self.lines.pop(0)


def interactive(monkeypatch, make_client, script, *typed: str, **options) -> int:
    """run_interactive in the current folder, with a model that answers from `script`."""
    client, _ = make_client(script)
    client.check_credentials = lambda: (True, "test credentials")
    monkeypatch.setattr(cli, "BedrockClient", lambda cfg: client)
    monkeypatch.setattr(ui, "get_prompt_session", lambda completer, **how: Typed(*typed))
    return cli.run_interactive(dict(DEFAULT_CONFIG), {}, **options)


def test_starting_with_resume_shows_the_list_and_continues_the_one_chosen(make_client, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    workdir = str(tmp_path.resolve())
    memory.save_conversation(workdir, "aaaaaaaa", said("the parser", "Done."))
    memory.save_conversation(workdir, "bbbbbbbb", said("the release notes", "Here."))
    monkeypatch.setattr(ui, "ask_conversation", lambda: 2)

    script = [([{"text": "They pass."}], "end_turn"), ([{"text": "a summary"}], "end_turn")]
    assert interactive(monkeypatch, make_client, script, "and the tests?", resume=False, pick=True) == 0

    said_ = shown(capsys)
    assert "the release notes" in said_ and "Continuing: the parser (2 messages)." in said_ and "They pass." in said_
    messages, title = memory.load_conversation(workdir, "aaaaaaaa")
    assert title == "the parser" and texts(messages) == ["the parser", "Done.", "and the tests?", "They pass."]
    assert memory.load_conversation(workdir, "bbbbbbbb")[0] == said("the release notes", "Here.")
    assert len(memory.list_conversations(workdir)) == 2


def test_a_conversation_chosen_and_left_without_a_word_is_the_one_continue_goes_on_with(
    make_client, tmp_path, monkeypatch, capsys,
):
    """The line printed at the end says "terminallm --continue": it must open what was on screen."""
    monkeypatch.chdir(tmp_path)
    workdir = str(tmp_path.resolve())
    memory.save_conversation(workdir, "aaaaaaaa", said("the parser", "Done."))
    memory.save_conversation(workdir, "bbbbbbbb", said("the release notes", "Here."))
    monkeypatch.setattr(ui, "ask_conversation", lambda: 2)

    assert interactive(monkeypatch, make_client, [([{"text": "a summary"}], "end_turn")], pick=True, resume=False) == 0
    assert "terminallm --continue" in shown(capsys)
    again, _ = state_in(tmp_path, make_client, ANSWERS, resume=True)
    assert again.conversation_id == "aaaaaaaa" and texts(again.agent.messages) == ["the parser", "Done."]
    # With nothing else said, it is what the session is recorded as, like after --continue.
    recorded = memory._load(memory._sessions_file())[-1]
    assert [m["content"] for m in recorded["messages"]] == ["the parser", "Done."]
    assert recorded["summary"] == "a summary"


def test_a_conversation_of_one_message_is_counted_in_the_singular(make_client, tmp_path, monkeypatch, capsys):
    """Compacted into a summary, a conversation holds a single message."""
    monkeypatch.chdir(tmp_path)
    workdir = str(tmp_path.resolve())
    summary = [{"role": "user", "content": [{"text": COMPACT_PREFIX + "Earlier: the parser was fixed."}]}]
    memory.save_conversation(workdir, "aaaaaaaa", summary, "the parser")
    assert interactive(monkeypatch, make_client, [([{"text": "a summary"}], "end_turn")], resume=True) == 0
    assert "Continuing the last conversation (1 message)." in shown(capsys)

    memory.save_conversation(workdir, "bbbbbbbb", said("another subject", "yes"))
    state, _ = state_in(tmp_path, make_client, ANSWERS)
    cli.handle_command("/resume 2", state, EVENTS)
    assert "Continuing: the parser (1 message)." in shown(capsys)


def test_starting_with_resume_and_choosing_nothing_starts_a_new_conversation(
    make_client, tmp_path, monkeypatch, capsys,
):
    monkeypatch.chdir(tmp_path)
    workdir = str(tmp_path.resolve())
    memory.save_conversation(workdir, "aaaaaaaa", said("the parser", "Done."))
    monkeypatch.setattr(ui, "ask_conversation", lambda: None)

    script = [([{"text": "Hello."}], "end_turn"), ([{"text": "a summary"}], "end_turn")]
    # Even with --continue beside it: asking wins, and no answer means a new conversation.
    assert interactive(monkeypatch, make_client, script, "hello", resume=True, pick=True) == 0

    assert "Nothing changed." in shown(capsys)
    listed = memory.list_conversations(workdir)
    assert [(c["title"], c["messages"]) for c in listed] == [("hello", 2), ("the parser", 2)]
