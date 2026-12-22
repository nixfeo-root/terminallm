"""`terminallm update`: what PyPI has, how this copy was installed, what to type. No network here."""
import http.client
import json
import socket
import ssl
import threading
import urllib.error

import pytest

from terminallm import __version__, cli, update
from terminallm.config import DEFAULT_CONFIG


def record(version: str = "9.9.9") -> bytes:
    """What pypi.org answers, reduced to what is read."""
    return json.dumps({"info": {"name": "terminallm", "version": version}, "releases": {version: []}}).encode()


def shown(capsys) -> str:
    """What was printed, on one line: the terminal width must not decide where a sentence breaks."""
    captured = capsys.readouterr()
    return " ".join((captured.out + captured.err).split())


# ── What PyPI has ────────────────────────────────────────────────────────────

def test_the_latest_version_is_read_from_the_public_record():
    assert update.latest_version(lambda: record("1.2.3")) == "1.2.3"
    assert update.latest_version(lambda: record(" 1.2.3\n")) == "1.2.3"


def failing(error):
    def fetch():
        raise error
    return fetch


@pytest.mark.parametrize("error, said", [
    (urllib.error.URLError(socket.gaierror(8, "nodename nor servname provided")), "could not be reached"),
    (urllib.error.URLError(TimeoutError("timed out")), "^no answer came in time$"),
    (TimeoutError("The read operation timed out"), "^no answer came in time$"),
    (urllib.error.URLError(ssl.SSLCertVerificationError(1, "certificate verify failed")), "certificate of pypi.org"),
    (urllib.error.HTTPError(update.PYPI_URL, 503, "Service Unavailable", None, None), "503 Service Unavailable"),
    (urllib.error.URLError("unknown url type"), "^unknown url type$"),
    (urllib.error.URLError(None), "^the request failed$"),
    (ConnectionResetError(54, "Connection reset by peer"), "^connection reset by peer$"),
    (urllib.error.URLError(ConnectionRefusedError(61, "Connection refused")), "^connection refused$"),
    (OSError("something without a number"), "something without a number"),
    (http.client.IncompleteRead(b"{"), r"^the request failed \(IncompleteRead\)$"),
    # What urllib and http.client say about a proxy setting they cannot read quotes it, password included.
    (ValueError("proxy URL with no authority: 'http:/someone:s3cr3t@proxy.example:8080'"), "^the request could not be"),
    (http.client.InvalidURL("nonnumeric port: 's3cr3t'"), "check the proxy settings"),
    (UnicodeError("encoding with 'idna' codec failed (label empty or too long)"), "check the proxy settings"),
    (RuntimeError("anything else, with s3cr3t in it"), r"^the request failed \(RuntimeError\)$"),
])
def test_a_request_that_fails_is_told_in_plain_words(error, said):
    with pytest.raises(update.UpdateError, match=said) as told:
        update.latest_version(failing(error))
    assert "s3cr3t" not in str(told.value)


@pytest.mark.parametrize("answer", [
    b"", b"<html>maintenance</html>", b"[]", b'{"info": null}', b'{"info": {}}', b'{"info": {"version": 3}}',
    b'{"info": {"version": "  "}}', b"\xff\xfe not text",
    pytest.param(record() + b" " * update.MAX_BYTES, id="a readable record, larger than the limit"),
    pytest.param(b"[" * 200_000, id="nested too deep to be parsed"),
    pytest.param(record("9" * 65), id="a version too long to be one"),
])
def test_an_answer_that_is_not_the_record_is_refused(answer):
    with pytest.raises(update.UpdateError, match="could not be read"):
        update.latest_version(lambda: answer)


@pytest.mark.parametrize("current, latest, state", [
    ("0.16.0", "0.16.0", "same"),
    ("0.16.0", "0.17.0", "newer"),
    ("0.9.0", "0.10.0", "newer"),  # numbers, not letters: 10 comes after 9
    ("0.16.0", "1.0", "newer"),
    ("0.17.0", "0.16.0", "ahead"),
    ("1.0", "1.0.0", "same"),
    ("1.0.0.1", "1.0", "ahead"),
    ("0.16.0", "0.17.0rc1", "unknown"),
    ("0.16.0.dev1", "0.16.0", "unknown"),
    ("0.16.0rc1", "0.16.0rc1", "same"),
    ("", "0.16.0", "unknown"),
    ("٣.0", "3.0", "unknown"),  # digits of another script are not version numbers
    ("1.0", "9" * 5_000, "unknown"),  # nor a number Python itself refuses to convert
])
def test_versions_are_compared_as_numbers(current, latest, state):
    assert update.compare(current, latest) == state


class Answer:
    """Stands in for the response urlopen returns."""

    def __init__(self, body: bytes):
        self.body = body
        self.asked_for = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, amount=None):
        self.asked_for = amount
        return self.body


def test_the_request_goes_to_pypi_once_and_says_nothing_about_the_user():
    calls, answer = [], Answer(record("1.2.3"))

    def opener(request, timeout=None, context=None):
        calls.append((request, timeout, context))
        return answer

    assert update.fetch_pypi(opener) == record("1.2.3")
    (request, timeout, context), = calls
    assert request.full_url == "https://pypi.org/pypi/terminallm/json" and request.get_method() == "GET"
    assert request.data is None and timeout == update.TIMEOUT and context is None
    # Two headers of its own, neither of them about the machine, the user or the version in use.
    assert dict(request.header_items()) == {"Accept": "application/json", "User-agent": "terminallm-update-check"}
    assert answer.asked_for == update.MAX_BYTES + 1  # never an answer of unbounded size


def test_a_python_that_finds_no_certificates_tries_again_with_those_of_the_aws_calls():
    contexts = []

    def opener(request, timeout=None, context=None):
        contexts.append(context)
        if context is None:
            raise urllib.error.URLError(ssl.SSLCertVerificationError(1, "unable to get local issuer certificate"))
        return Answer(record("1.2.3"))

    assert update.fetch_pypi(opener) == record("1.2.3")
    assert contexts[0] is None and isinstance(contexts[1], ssl.SSLContext)
    # The second try still verifies the certificate and the name of the server.
    assert contexts[1].verify_mode == ssl.CERT_REQUIRED and contexts[1].check_hostname is True


def test_any_other_failure_is_not_tried_again(monkeypatch):
    calls = []

    def opener(request, timeout=None, context=None):
        calls.append(context)
        raise urllib.error.URLError(socket.gaierror(8, "no address"))

    with pytest.raises(urllib.error.URLError):
        update.fetch_pypi(opener)
    assert calls == [None]

    # Nor a certificate failure when the second set of certificates cannot be used.
    monkeypatch.setattr(update, "_second_context", lambda: None)

    def refuses(request, timeout=None, context=None):
        calls.append(context)
        raise urllib.error.URLError(ssl.SSLCertVerificationError(1, "certificate verify failed"))

    with pytest.raises(urllib.error.URLError):
        update.fetch_pypi(refuses)
    assert calls == [None, None]


def test_the_second_set_of_certificates_is_the_one_of_the_aws_calls(tmp_path, monkeypatch):
    monkeypatch.delenv("AWS_CA_BUNDLE", raising=False)
    assert isinstance(update._second_context(), ssl.SSLContext)  # the file botocore ships

    not_certificates = tmp_path / "bundle.pem"
    not_certificates.write_text("this is not a certificate\n")
    monkeypatch.setenv("AWS_CA_BUNDLE", str(not_certificates))
    assert update._second_context() is None  # a file that cannot be loaded: no second try, and no traceback

    monkeypatch.setenv("AWS_CA_BUNDLE", str(tmp_path / "missing.pem"))
    assert isinstance(update._second_context(), ssl.SSLContext)  # not a file: the one of botocore again


# ── How this copy was installed ──────────────────────────────────────────────

def environment(tmp_path, marker: str = ""):
    """A Python environment with the package in it, as an installer leaves it."""
    prefix = tmp_path / "env"
    package_dir = prefix / "lib" / "site-packages" / "terminallm"
    package_dir.mkdir(parents=True)
    if marker:
        (prefix / marker).write_text("")
    return prefix, package_dir


def test_each_installer_is_recognised_by_what_it_leaves(tmp_path):
    for marker, expected in (("uv-receipt.toml", "uv"), ("pipx_metadata.json", "pipx"), ("", "pip")):
        prefix, package_dir = environment(tmp_path / (expected or "none"), marker)
        assert update.how_installed(prefix, package_dir, None) == (expected, "")
    # An environment made by uv has no pip: the installer says who put the copy there.
    prefix, package_dir = environment(tmp_path / "uv-pip")
    assert update.how_installed(prefix, package_dir, None, "uv") == ("uv pip", "")
    assert update.how_installed(prefix, package_dir, None, "pip") == ("pip", "")
    assert update.Report("1.0", "2.0", "newer", "uv pip").command == "uv pip install --upgrade terminallm"
    assert update.Report("1.0", "2.0", "newer", "uv").command == "uv tool upgrade terminallm"
    assert update.Report("1.0", "2.0", "newer", "pipx").command == "pipx upgrade terminallm"
    assert update.Report("1.0", "2.0", "newer", "pip").command == "python -m pip install --upgrade terminallm"
    assert update.Report("1.0", "2.0", "newer", "source", "/somewhere").command == ""


def test_a_copy_that_runs_from_its_source_folder_is_not_from_pypi(tmp_path):
    checkout = tmp_path / "checkout"
    (checkout / "terminallm").mkdir(parents=True)
    (checkout / "pyproject.toml").write_text("[project]\n")
    # Even inside an environment made by pipx, as an editable install is.
    prefix, _ = environment(tmp_path, "pipx_metadata.json")
    assert update.how_installed(prefix, checkout / "terminallm", None) == ("source", str(checkout))


def test_a_project_file_left_in_an_environment_by_another_package_changes_nothing(tmp_path):
    prefix, package_dir = environment(tmp_path, "uv-receipt.toml")
    (package_dir.parent / "pyproject.toml").write_text("[project]\nname = 'something-else'\n")
    (package_dir.parent / "terminallm-1.0.dist-info").mkdir()  # what every installed copy has beside it
    assert update.how_installed(prefix, package_dir, None) == ("uv", "")


def test_a_copy_installed_from_a_folder_or_an_address_is_not_from_pypi(tmp_path):
    prefix, package_dir = environment(tmp_path, "uv-receipt.toml")
    folder = tmp_path / "my project"
    folder.mkdir()

    from_folder = json.dumps({"url": folder.as_uri(), "dir_info": {"editable": True}})
    kind, origin = update.how_installed(prefix, package_dir, from_folder)
    assert kind == "source" and update.Path(origin) == folder

    from_git = json.dumps({"url": "https://someone:s3cr3t-t0ken@example.com:8443/team/terminallm.git?x=1#frag",
                           "vcs_info": {"vcs": "git", "commit_id": "abc"}})
    kind, origin = update.how_installed(prefix, package_dir, from_git)
    assert (kind, origin) == ("source", "https://example.com:8443/team/terminallm.git")
    assert "someone" not in origin and "s3cr3t" not in origin  # a name or a token in the address is never shown

    ipv6 = json.dumps({"url": "https://someone:s3cr3t-t0ken@[2001:db8::1]:8443/x.whl"})
    assert update.how_installed(prefix, package_dir, ipv6) == ("source", "https://[2001:db8::1]:8443/x.whl")

    # A folder on another machine keeps the name of that machine, whatever the system.
    shared = json.dumps({"url": "file://someone:s3cr3t-t0ken@server/share/my%20project"})
    kind, origin = update.how_installed(prefix, package_dir, shared)
    assert kind == "source" and "server" in origin and "my project" in origin and "s3cr3t" not in origin


@pytest.mark.parametrize("direct_url", ["", "not json", "[]", "{}", '{"url": 5}', '{"url": ""}', '{"url": "no-scheme"}',
                                        '{"url": "https://host:notaport/x"}', '{"url": "file://"}'])
def test_an_unreadable_origin_falls_back_on_the_installer(tmp_path, direct_url):
    prefix, package_dir = environment(tmp_path, "uv-receipt.toml")
    assert update.how_installed(prefix, package_dir, direct_url) == ("uv", "")


def test_this_copy_is_seen_as_what_it_is():
    """The tests run from the repository: a source folder, whatever environment holds it."""
    kind, origin = update.this_install()
    assert kind == "source" and (update.Path(origin) / "terminallm" / "update.py").is_file()


def test_the_installer_of_this_copy_is_read_from_its_metadata(monkeypatch):
    class Installed:
        def read_text(self, name):
            return {"INSTALLER": "uv\n"}.get(name)

    seen = []
    monkeypatch.setattr(update.metadata, "distribution", lambda name: Installed())
    monkeypatch.setattr(update, "how_installed", lambda *args: seen.append(args) or ("uv pip", ""))
    assert update.this_install() == ("uv pip", "")
    assert seen[0][2:] == (None, "uv")  # no direct_url.json, and the name without its end of line


def test_telling_how_to_update_never_stops_the_answer(monkeypatch):
    def breaks(*args, **kwargs):
        raise OSError("an address the system cannot turn into a path")

    # A file address written the way recent Pythons refuse to convert is still a folder,
    # and "localhost" is this machine, not another one.
    assert update._origin('{"url": "file:////tmp/x"}').replace("\\", "/").endswith("/tmp/x")
    assert update._origin('{"url": "file://localhost/tmp/x"}').replace("\\", "/") == "/tmp/x"

    monkeypatch.setattr(update, "how_installed", breaks)
    assert update.this_install() == ("pip", "")
    # An address the system refuses to convert is "cannot be told", not an error.
    monkeypatch.setattr(update.urllib.request, "url2pathname", breaks)
    monkeypatch.setattr(update.urllib.parse, "unquote", breaks)
    assert update._origin('{"url": "file:///tmp/x"}') == ""


# ── The command ──────────────────────────────────────────────────────────────

def installed(monkeypatch, version: str, how: tuple[str, str]) -> None:
    monkeypatch.setattr(update, "__version__", version)
    monkeypatch.setattr(update, "this_install", lambda: how)


@pytest.mark.parametrize("how, expected", [
    (("uv", ""), "To update: uv tool upgrade terminallm"),
    (("pipx", ""), "To update: pipx upgrade terminallm"),
    (("pip", ""), "To update: python -m pip install --upgrade terminallm (in the environment where it is installed)"),
    (("uv pip", ""), "To update: uv pip install --upgrade terminallm (in the environment where it is installed)"),
    (("source", "/home/me/terminallm"), "This copy comes from /home/me/terminallm, not from PyPI: update it there."),
])
def test_a_newer_version_is_announced_with_the_way_to_get_it(monkeypatch, capsys, how, expected):
    installed(monkeypatch, "0.16.0", how)
    assert cli.run_update(lambda: record("0.17.0")) == 0
    said = shown(capsys)
    assert "TerminaLLM 0.17.0 is available; you have 0.16.0." in said and expected in said


def test_nothing_to_do_is_said_in_one_line(monkeypatch, capsys):
    installed(monkeypatch, "0.16.0", ("uv", ""))
    assert cli.run_update(lambda: record("0.16.0")) == 0
    assert shown(capsys) == "✓ TerminaLLM 0.16.0 is the latest version."

    installed(monkeypatch, "0.17.0", ("source", "/home/me/terminallm"))
    assert cli.run_update(lambda: record("0.16.0")) == 0
    assert shown(capsys) == "✓ TerminaLLM 0.17.0 is newer than the latest version on PyPI (0.16.0)."


def test_versions_that_cannot_be_ordered_are_both_shown(monkeypatch, capsys):
    installed(monkeypatch, "0.16.0.dev1", ("pipx", ""))
    assert cli.run_update(lambda: record("0.16.0")) == 0
    said = shown(capsys)
    assert "PyPI has TerminaLLM 0.16.0; you have 0.16.0.dev1." in said and "pipx upgrade terminallm" in said


def test_a_failed_check_says_why_and_which_version_is_in_use(capsys):
    assert cli.run_update(failing(urllib.error.URLError(socket.gaierror(8, "no address")))) == 1
    said = shown(capsys)
    assert "Could not ask pypi.org for the latest version: pypi.org could not be reached" in said
    assert f"You have TerminaLLM {__version__}." in said

    assert cli.run_update(failing(KeyboardInterrupt())) == 1
    assert "Cancelled." in shown(capsys)


def test_the_command_line_runs_the_check(monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(update, "fetch_pypi", lambda: asked.append(1) or record(__version__))
    assert cli.parse_args(["update"]).command == "update"
    assert cli.main(["update"]) == 0
    assert asked == [1] and f"TerminaLLM {__version__} is the latest version." in shown(capsys)


def test_pypi_is_never_asked_unless_the_command_is_typed(
    make_client, tmp_path, monkeypatch, capsys, pypi_is_never_asked,
):
    """The guard of tests/conftest.py records every request made without an opener of the test's own,
    even one whose failure is swallowed or that runs on a thread."""
    monkeypatch.chdir(tmp_path)
    client, _ = make_client([([{"text": "hello"}], "end_turn")])
    settings = dict(DEFAULT_CONFIG, model_id="test.model", memory_enabled=False)
    assert cli.run_print("hi", settings, {}, False, False, client=client) == 0
    assert "hello" in capsys.readouterr().out
    for thread in threading.enumerate():
        if thread is not threading.current_thread() and not thread.daemon:
            thread.join(5)
    assert pypi_is_never_asked == []
