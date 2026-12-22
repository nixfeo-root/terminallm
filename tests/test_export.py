"""/export: the conversation as a Markdown file in the working directory."""
import copy
import errno
import os
from datetime import datetime

import pytest
from markdown_it import MarkdownIt

from terminallm import cli, export
from terminallm.agent import COMPACT_PREFIX, COMPACT_RESUME
from terminallm.cli import AppState
from terminallm.config import DEFAULT_CONFIG
from terminallm.tools import Permissions, ToolBox

from .conftest import tool_use

WHEN = datetime(2026, 12, 22, 14, 5)
NAME = "terminallm-conversation-20261222-1405.md"


def result(text: str, tool_id: str = "t1") -> dict:
    return {"toolResult": {"toolUseId": tool_id, "content": [{"text": text}]}}


def user(*blocks) -> dict:
    return {"role": "user", "content": [b if isinstance(b, dict) else {"text": b} for b in blocks]}


def assistant(*blocks) -> dict:
    return {"role": "assistant", "content": [b if isinstance(b, dict) else {"text": b} for b in blocks]}


def headings(doc: str) -> list[str]:
    return [line for line in doc.splitlines() if line.startswith("## ")]


CONVERSATION = [
    user("What is in data.txt?"),
    assistant("Let me look.", tool_use("read_file", {"path": "data.txt"})),
    user(result("# data.txt (2 lines)\nalpha=3\nbeta=4")),
    assistant("It holds two values: alpha and beta."),
    user("Thanks."),
    assistant("You are welcome."),
]


def shown(capsys) -> str:
    """What was printed, on one line: the terminal width must not decide where a sentence breaks."""
    captured = capsys.readouterr()
    return " ".join((captured.out + captured.err).split())


# ── The document ─────────────────────────────────────────────────────────────

def test_the_document_has_one_section_per_speaker_with_tools_inside_the_models():
    doc = export.to_markdown(CONVERSATION, model="test.model", folder="my-project", when=WHEN)

    assert doc.startswith("# TerminaLLM conversation\n\n- Exported: 2026-12-22 14:05\n")
    assert "- Model when exported: test.model\n- Folder: my-project\n" in doc
    # The tool result comes back in a "user" message, but it is not the user speaking.
    assert headings(doc) == ["## User", "## Assistant", "## User", "## Assistant"]
    assert '**Tool call:** `read_file`\n\n```json\n{"path": "data.txt"}\n```' in doc
    assert "**Result:**\n\n```\n# data.txt (2 lines)\nalpha=3\nbeta=4\n```" in doc
    order = [doc.index(s) for s in ("What is in data.txt?", "Let me look.", "alpha=3", "It holds two", "Thanks.")]
    assert order == sorted(order)
    assert doc.endswith("You are welcome.\n")


def test_hidden_reasoning_and_thinking_blocks_are_left_out():
    doc = export.to_markdown([
        user("hi"),
        assistant(
            {"reasoningContent": {"reasoningText": {"text": "secret plan", "signature": "s"}}},
            {"reasoningContent": {"redactedContent": b"\x00\x01"}},
            "<thinking>I should greet.</thinking>\n\nHello.",
        ),
        user("again"),
        assistant("<thinking>only a note</thinking>", tool_use("list_dir", {"path": "."})),
    ], when=WHEN)

    assert "secret plan" not in doc and "thinking" not in doc and "only a note" not in doc
    assert "Hello." in doc and "`list_dir`" in doc
    # A turn that starts with a tool call still opens the model's section.
    assert headings(doc) == ["## User", "## Assistant", "## User", "## Assistant"]
    assert doc.rindex("## Assistant") < doc.index("`list_dir`")


def test_an_answer_with_nothing_to_show_still_has_its_turn():
    doc = export.to_markdown([
        user("First question"),
        assistant("<thinking>Nothing to add.</thinking>"),
        user("Second question"),
        assistant("Here I am."),
    ], when=WHEN)

    # Without a trace of the silent answer, the two questions would read as one message.
    assert headings(doc) == ["## User", "## Assistant", "## User", "## Assistant"]
    assert "*(no visible answer)*" in doc and "Nothing to add" not in doc


def parsed_headings(doc: str) -> list[str]:
    """The section headings a Markdown reader sees, which is not always what was written."""
    tokens = MarkdownIt("commonmark").parse(doc)
    opened = [i for i, token in enumerate(tokens) if token.type == "heading_open" and token.tag == "h2"]
    return [tokens[i + 1].content for i in opened]


def test_an_answer_cut_inside_a_code_block_does_not_take_the_next_sections_with_it():
    doc = export.to_markdown([
        user("Write the parser"),
        assistant("Here it is:\n\n```python\ndef parse(text):"),  # stopped by the output limit
        user("It was cut off."),
        assistant("```\nbalanced\n```"),
    ], when=WHEN)

    # The block gets the closing fence it lacks, and text that ends cleanly is left as it is.
    assert "def parse(text):\n```\n\n## User\n\nIt was cut off." in doc
    assert doc.endswith("## Assistant\n\n```\nbalanced\n```\n")
    assert parsed_headings(doc) == ["User", "Assistant", "User", "Assistant"]


def test_text_left_open_in_other_ways_is_shown_literally():
    nested = "The README:\n\n```markdown\n# Title\n```bash\npip install x\n```\n```"  # its last fence opens a block
    comment = "Why is this hidden?\n<!-- a comment I never close"
    doc = export.to_markdown([
        user("Show me a README"), assistant(nested), user(comment), assistant("Because of the comment."),
    ], when=WHEN)

    assert "```\nWhy is this hidden?\n<!-- a comment I never close\n```" in doc
    assert parsed_headings(doc) == ["User", "Assistant", "User", "Assistant"]


def test_a_summary_cut_inside_a_code_block_is_closed_too():
    doc = export.to_markdown([
        user(COMPACT_PREFIX + "So far:\n\n```python\ndef parse(text):" + COMPACT_RESUME, "And the tests?"),
        assistant("They pass."),
    ], when=WHEN)
    assert parsed_headings(doc) == ["Summary of the earlier conversation", "User", "Assistant"]


def test_a_deeply_nested_list_is_left_as_written():
    """The parser stops reading at a depth of its own: that must not be taken for a block left open."""
    levels = "\n".join("  " * depth + f"- level {depth + 1}" for depth in range(10))
    outline = f"The tree:\n\n{levels}\n\nThat is all."
    doc = export.to_markdown([user("Show the tree"), assistant(outline), user("Thanks.")], when=WHEN)
    assert f"## Assistant\n\n{outline}\n\n## User\n\nThanks." in doc


def test_long_tool_calls_and_results_are_cut_and_say_so():
    doc = export.to_markdown([
        user("go"),
        assistant(tool_use("write_file", {"path": "big.txt", "content": "A" * 5_000})),
        user(result("B" * 10_000)),
    ], when=WHEN)

    # The numbers the README gives: the first 2,000 characters.
    assert "B" * 2_000 in doc and "B" * 2_001 not in doc
    assert "... [8,000 more characters not shown]" in doc
    assert "A" * 3_000 not in doc and "more characters not shown]" in doc.split("**Result:**")[0]


def test_a_result_with_backticks_gets_a_longer_fence():
    doc = export.to_markdown([
        user("show the readme"),
        assistant(tool_use("read_file", {"path": "README.md"})),
        user(result("Install:\n```bash\npip install x\n```\nand ````four````")),
    ], when=WHEN)

    assert "`````\nInstall:\n```bash\npip install x\n```\nand ````four````\n`````" in doc


def test_a_compacted_conversation_shows_the_summary_under_its_own_heading():
    doc = export.to_markdown([
        user(COMPACT_PREFIX + "The user asked for a parser; parser.py was written." + COMPACT_RESUME, "And the tests?"),
        assistant("They pass."),
    ], when=WHEN)

    assert headings(doc) == ["## Summary of the earlier conversation", "## User", "## Assistant"]
    assert "replaced by this summary" in doc and "parser.py was written." in doc
    # The notes written for the model are not part of what happened.
    assert "compacted to save context" not in doc and "do not start over" not in doc


def test_an_image_is_named_not_written():
    image = {"image": {"format": "png", "source": {"bytes": b"\x89PNG-not-really"}}}
    doc = export.to_markdown([user(image, "What colour is it?"), assistant("Red.")], when=WHEN)

    assert "*[image: png]*" in doc and "PNG-not-really" not in doc
    assert doc.index("## User") < doc.index("*[image: png]*") < doc.index("What colour is it?")


def test_files_attached_with_at_or_with_the_file_command_are_shown_as_attachments(tmp_path):
    (tmp_path / "notes.md").write_text("first line\n" + "x" * 5_000 + "\n")
    (tmp_path / "small.txt").write_text("tiny\n")
    box = ToolBox(tmp_path, Permissions(mode="auto"))
    with_at, attached, _ = box.expand_mentions("Compare @notes.md and @small.txt please")
    assert attached == ["notes.md", "small.txt"]
    with_file = cli.ui.format_file_message("/abs/code.py", "print('hi')\n", "py")

    doc = export.to_markdown([user(with_at), assistant("Done."), user(with_file)], when=WHEN)

    assert "Compare @notes.md and @small.txt please\n\n**Attached file:** `notes.md`" in doc
    assert "**Attached file:** `small.txt`\n\n```\n# small.txt (1 line)\ntiny\n```" in doc
    assert "first line" in doc and "x" * 3_000 not in doc and "more characters not shown]" in doc
    assert "**Attached file:** `/abs/code.py`\n\n```\nprint('hi')\n```" in doc
    assert "<file" not in doc and "</file>" not in doc


def test_an_attached_file_that_holds_file_tags_is_still_one_attachment(tmp_path):
    """A Checkstyle report is made of <file name="..."> lines: they belong to the file, not to the message."""
    report = "<checkstyle>\n" + '<file name="/src/A.java">\n<error line="1"/>\n</file>\n' * 200 + "</checkstyle>\n"
    (tmp_path / "report.xml").write_text(report)
    box = ToolBox(tmp_path, Permissions(mode="auto"))
    with_at, attached, _ = box.expand_mentions("Fix what @report.xml says")
    assert attached == ["report.xml"]
    with_file = cli.ui.format_file_message("/abs/report.xml", report, "xml")

    for message, name in ((with_at, "report.xml"), (with_file, "/abs/report.xml")):
        doc = export.to_markdown([user(message), assistant("Done.")], when=WHEN)
        assert doc.count("**Attached file:**") == 1 and f"**Attached file:** `{name}`" in doc
        assert "more characters not shown]" in doc and len(doc) < 3_000
        assert doc.endswith("```\n\n## Assistant\n\nDone.\n")


def test_a_message_that_only_looks_like_an_attachment_is_kept_as_typed():
    typed = 'In XML I write:\n<file path="a.txt">\nand I never close it'
    doc = export.to_markdown([user(typed)], when=WHEN)
    assert typed in doc and "Attached file" not in doc


def test_blocks_damaged_in_a_saved_conversation_do_not_stop_the_export():
    """A file saved for --continue and edited by hand can hold anything where a block is expected."""
    doc = export.to_markdown([
        {"role": "user", "content": [{"text": "hi"}, {"toolResult": None}, None, 5, "some text"]},
        {"role": "assistant", "content": [
            {"toolUse": None}, {"toolUse": "read_file"}, {"image": None}, {"image": "png"}, {"text": "Still here."},
        ]},
        {"role": "user", "content": [
            {"toolResult": ["text"]},
            {"toolResult": {"content": 0.5}},
            {"toolResult": {"content": [None, "text", {"text": "kept"}]}},
        ]},
        {"role": "user", "content": None},
    ], when=WHEN)
    assert "Still here." in doc and "kept" in doc and "**Tool call:** `?`" in doc


# ── The file ─────────────────────────────────────────────────────────────────

def box_in(folder) -> ToolBox:
    return ToolBox(folder, Permissions(mode="deny"))


def home_and_work(tmp_path, monkeypatch):
    """An empty home folder and an empty working directory, side by side."""
    home, work = tmp_path / "home", tmp_path / "work"
    home.mkdir()
    work.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("USERNAME", raising=False)  # Windows guesses "~name" from it
    return home, work


def test_the_default_name_carries_the_date_and_a_second_export_gets_a_number(tmp_path):
    box = box_in(tmp_path)
    first = export.save(CONVERSATION, box, when=WHEN)
    second = export.save(CONVERSATION, box, when=WHEN)
    third = export.save(CONVERSATION, box, when=WHEN)

    assert first == tmp_path.resolve() / NAME
    assert [p.name for p in (second, third)] == [NAME.replace(".md", "-2.md"), NAME.replace(".md", "-3.md")]
    assert first.read_text(encoding="utf-8") == export.to_markdown(
        CONVERSATION, folder=tmp_path.resolve().name, when=WHEN
    )


def test_a_given_name_is_used_gets_md_when_it_has_no_extension_and_folders_are_made(tmp_path):
    box = box_in(tmp_path)
    assert export.save(CONVERSATION, box, "notes/review", when=WHEN) == tmp_path.resolve() / "notes" / "review.md"
    assert export.save(CONVERSATION, box, "talk.txt", when=WHEN).name == "talk.txt"
    # A folder, existing or written with a trailing slash, gets the default name inside it.
    assert export.save(CONVERSATION, box, "notes", when=WHEN) == tmp_path.resolve() / "notes" / NAME
    assert export.save(CONVERSATION, box, "archive/", when=WHEN) == tmp_path.resolve() / "archive" / NAME


@pytest.mark.parametrize("name", [
    "review-0.15.0", "review-0.15.0rc1", "notes 22.12", "notes v1.2beta", "meeting.2026-12-22", "talk with Dr. Martin",
])
def test_a_dot_inside_a_name_is_not_an_extension(tmp_path, name):
    assert export.save(CONVERSATION, box_in(tmp_path), name, when=WHEN).name == name + ".md"


def test_quotes_around_a_name_are_not_part_of_it(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    box = box_in(work)
    assert export.save(CONVERSATION, box, '"my notes"', when=WHEN) == work.resolve() / "my notes.md"
    assert export.save(CONVERSATION, box, "'two words.md'", when=WHEN) == work.resolve() / "two words.md"
    with pytest.raises(export.ExportError, match="already exists"):
        export.save(CONVERSATION, box, '"my notes.md"', when=WHEN)
    with pytest.raises(export.ExportError, match="outside the working directory"):
        export.save(CONVERSATION, box, '"../out.md"', when=WHEN)
    assert sorted(p.name for p in work.iterdir()) == ["my notes.md", "two words.md"]
    assert not (tmp_path / "out.md").exists()


def test_an_existing_file_is_never_replaced(tmp_path):
    (tmp_path / "keep.md").write_text("mine\n")
    with pytest.raises(export.ExportError, match="keep.md already exists"):
        export.save(CONVERSATION, box_in(tmp_path), "keep.md", when=WHEN)
    assert (tmp_path / "keep.md").read_text() == "mine\n"


@pytest.mark.parametrize("name", ["../out.md", "~", "~/out.md", "<absolute>", "a/../../out.md"])
def test_nothing_is_written_outside_the_working_directory(tmp_path, name, monkeypatch):
    home, work = home_and_work(tmp_path, monkeypatch)
    if name == "<absolute>":  # inside pytest's folder: a broken check must not write anywhere else
        name = str(tmp_path / "elsewhere" / "out.md")

    with pytest.raises(export.ExportError, match="outside the working directory"):
        export.save(CONVERSATION, box_in(work), name, when=WHEN)
    assert list(work.iterdir()) == [] and list(home.iterdir()) == []
    assert not (tmp_path / "out.md").exists() and not (tmp_path / "elsewhere").exists()


def test_a_symbolic_link_does_not_lead_the_export_outside(tmp_path):
    work, outside = tmp_path / "work", tmp_path / "outside"
    work.mkdir()
    outside.mkdir()
    try:
        os.symlink(outside, work / "link", target_is_directory=True)
        os.symlink(outside / "target.md", work / "review.md")  # leads nowhere yet
        os.symlink(outside / "default-target.md", work / NAME)
    except OSError:
        pytest.skip("symbolic links are not permitted for this user")
    box = box_in(work)

    for name in ("link/out.md", "link/", "link"):
        with pytest.raises(export.ExportError, match="outside the working directory"):
            export.save(CONVERSATION, box, name, when=WHEN)
    # A link counts as an existing file, whatever it points to.
    with pytest.raises(export.ExportError, match="already exists"):
        export.save(CONVERSATION, box, "review", when=WHEN)
    assert export.save(CONVERSATION, box, when=WHEN) == work.resolve() / NAME.replace(".md", "-2.md")
    assert list(outside.iterdir()) == []


def test_a_name_that_only_starts_with_a_tilde_is_a_file_name(tmp_path, monkeypatch):
    home, work = home_and_work(tmp_path, monkeypatch)
    box = box_in(work)
    assert export.save(CONVERSATION, box, "~draft.md", when=WHEN) == work.resolve() / "~draft.md"
    assert export.save(CONVERSATION, box, "./~other", when=WHEN) == work.resolve() / "~other.md"
    assert list(home.iterdir()) == []


@pytest.mark.parametrize("name", ["~no-such-user-here/x.md", "~no-such-user-here/"])
def test_a_user_that_does_not_exist_is_not_reported_as_outside_and_makes_no_folder(tmp_path, monkeypatch, name):
    _, work = home_and_work(tmp_path, monkeypatch)
    with pytest.raises(export.ExportError, match="cannot be used as a file name") as refused:
        export.save(CONVERSATION, box_in(work), name, when=WHEN)
    assert "outside the working directory" not in str(refused.value)
    assert list(work.iterdir()) == []


@pytest.mark.parametrize("how", ["removed", "renamed", "replaced by a file"])
def test_the_working_directory_itself_is_a_folder_even_when_it_is_gone(tmp_path, how):
    work = tmp_path / "work"
    work.mkdir()
    box = box_in(work)
    if how == "renamed":
        work.rename(tmp_path / "elsewhere")
    else:
        work.rmdir()
    if how == "replaced by a file":
        work.write_text("now a file\n")
        with pytest.raises(export.ExportError, match="Not exported"):
            export.save(CONVERSATION, box, ".", when=WHEN)
    else:
        assert export.save(CONVERSATION, box, ".", when=WHEN) == box.workdir / NAME
    # "work" must never become "work.md" beside the working directory.
    assert not (tmp_path / "work.md").exists()


@pytest.mark.parametrize("name", ["", '""', ".", "x.md", "sub/"])
def test_a_working_directory_that_became_a_link_is_refused_in_every_form(tmp_path, name):
    work, other = tmp_path / "work", tmp_path / "other"
    work.mkdir()
    other.mkdir()
    box = box_in(work)
    work.rmdir()
    try:
        os.symlink(other, work, target_is_directory=True)
    except OSError:
        pytest.skip("symbolic links are not permitted for this user")

    with pytest.raises(export.ExportError, match="outside the working directory"):
        export.save(CONVERSATION, box, name, when=WHEN)
    assert list(other.iterdir()) == []


def test_a_name_that_cannot_be_written_is_reported_not_raised(tmp_path):
    (tmp_path / "taken").write_text("a file, not a folder\n")
    with pytest.raises(export.ExportError, match="Not exported"):
        export.save(CONVERSATION, box_in(tmp_path), "taken/inside.md", when=WHEN)


TOO_LONG = "x" * 300  # longer than a file or folder name may be


@pytest.mark.parametrize("name", [
    f"new/deep/{TOO_LONG}", f"new/{TOO_LONG}/out.md", f"new/{TOO_LONG}/", f"one/two/{TOO_LONG}/three/out.md",
])
def test_a_failed_export_leaves_no_new_folder(tmp_path, name):
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(export.ExportError, match="Not exported"):
        export.save(CONVERSATION, box_in(work), name, when=WHEN)
    assert list(work.iterdir()) == []


class WriteThatFails:
    """A file whose write stops part-way, as on a full disk."""

    def __init__(self, real):
        self.real = real

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.real.close()
        return False

    def write(self, text):
        self.real.write(text[:10])
        raise OSError(errno.ENOSPC, "No space left on device")


def test_a_write_that_fails_leaves_no_partial_file(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    real_open = open
    monkeypatch.setattr(export, "open", lambda *a, **k: WriteThatFails(real_open(*a, **k)), raising=False)

    with pytest.raises(export.ExportError, match="No space left"):
        export.save(CONVERSATION, box_in(work), "new/talk.md", when=WHEN)
    assert list(work.iterdir()) == []  # neither the file nor the folder made for it


def test_a_name_refused_only_when_the_file_is_opened_is_reported_too(tmp_path, monkeypatch):
    """Where the path resolution lets a NUL through, opening the file raises ValueError, not OSError."""
    work = tmp_path / "work"
    work.mkdir()

    def refuses(*args, **kwargs):
        raise ValueError("embedded null byte")

    monkeypatch.setattr(export, "open", refuses, raising=False)
    with pytest.raises(export.ExportError, match="embedded null byte"):
        export.save(CONVERSATION, box_in(work), "new/talk.md", when=WHEN)
    assert list(work.iterdir()) == []


def test_a_character_that_cannot_be_encoded_does_not_stop_the_export(tmp_path):
    """A tool call can carry a lone surrogate (JSON allows the escape); UTF-8 cannot write it."""
    messages = [user("go"), assistant(tool_use("write_file", {"path": "a.txt", "content": "bad \ud83d char"}))]
    path = export.save(messages, box_in(tmp_path), "odd.md", when=WHEN)
    assert "bad ? char" in path.read_text(encoding="utf-8")


def test_the_file_is_utf8_and_written_exactly_as_built(tmp_path):
    spoken = "Résumé du café → 日本語 😀 “guillemets”"
    messages = [
        user(spoken),
        assistant("Voilà.", tool_use("read_file", {"path": "données.txt"})),
        user(result("ligne 1\r\nligne 2 — fin")),
    ]
    path = export.save(messages, box_in(tmp_path), "accents.md", when=WHEN)

    expected = export.to_markdown(messages, folder=tmp_path.resolve().name, when=WHEN)
    assert spoken in expected and "ligne 1\r\nligne 2" in expected and "données.txt" in expected
    # The bytes, not the text read back: neither the platform's encoding nor its line endings may show.
    assert path.read_bytes() == expected.encode("utf-8")


# ── The command ──────────────────────────────────────────────────────────────

def test_export_command_writes_the_file_and_leaves_the_conversation_alone(make_client, tmp_path, capsys):
    (tmp_path / "data.txt").write_text("alpha=3\nbeta=4\n")
    client, _ = make_client([
        ([{"text": "Let me look."}, tool_use("read_file", {"path": "data.txt"})], "tool_use"),
        ([{"text": "beta is 4."}], "end_turn"),
    ])
    state = AppState(dict(DEFAULT_CONFIG, memory_enabled=False), {}, tmp_path, Permissions(mode="deny"))
    state.agent.client = state.client = client
    events = cli.PrintEvents()

    assert cli.handle_command("/export", state, events) is True
    assert "Nothing to export yet" in shown(capsys)
    assert list(tmp_path.glob("*.md")) == []

    cli.send("What is beta in data.txt?", state, events)
    before = copy.deepcopy(state.agent.messages)
    shown(capsys)

    assert cli.handle_command("/export talk", state, events) is True
    said = shown(capsys)
    assert "Conversation exported to talk.md" in said and "before you share or commit it" in said
    doc = (tmp_path / "talk.md").read_text(encoding="utf-8")
    assert "- Model when exported: test.model" in doc and f"- Folder: {tmp_path.resolve().name}" in doc
    assert "What is beta in data.txt?" in doc and "`read_file`" in doc and "beta=4" in doc and "beta is 4." in doc
    # Exporting is not a change made by the model: nothing to undo, nothing added to the conversation.
    assert state.agent.messages == before
    assert state.toolbox.changes.undo_last() == []

    cli.handle_command("/export talk.md", state, events)
    assert "already exists" in shown(capsys)
    cli.handle_command("/export ../elsewhere.md", state, events)
    assert "outside the working directory" in shown(capsys)
    assert not (tmp_path.parent / "elsewhere.md").exists()
    # A name of several words, with or without quotes.
    cli.handle_command('/export "second talk"', state, events)
    assert "Conversation exported to second talk.md" in shown(capsys)
    assert (tmp_path / "second talk.md").is_file()
