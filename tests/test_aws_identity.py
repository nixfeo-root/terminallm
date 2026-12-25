"""What is said when the AWS side stands in the way: a profile that does not exist, a profile
that needs one more component or a new sign-in, an account AWS refuses. And /setup, which names
the profile."""
import ast
import base64
import functools
import importlib.util
import io
import json
import os
import shutil
import string
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import boto3
import botocore.credentials
import botocore.session
import pytest
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    MissingDependencyException,
    ProfileNotFound,
    SSOTokenLoadError,
    TokenRetrievalError,
    UnauthorizedSSOTokenError,
)
from rich.console import Console
from rich.prompt import Prompt

from terminallm import bedrock, cli, doctor, ui, update
from terminallm.agent import Agent, AgentEvents
from terminallm.bedrock import BedrockClient, describe_error, profile_names
from terminallm.config import DEFAULT_CONFIG, load_config
from terminallm.tools import Permissions

from .conftest import REAL_AWS_SESSION, FakeRuntime, tool_use
from .test_agent import SPECS, echo

EVERY_MODEL = "Access to Bedrock models is not allowed for this account"
ERROR_002 = f"Error 002: {EVERY_MODEL}"
ONE_PROVIDER = "Access to Anthropic models is not allowed for this account."
NOT_FOR_THIS_ACCOUNT = (
    "some.model is not available for this account. You can explore other available models on "
    "Amazon Bedrock. For additional access options, contact AWS Sales."
)
LOGIN_NEEDS_A_COMPONENT = (
    "Using the login credential provider requires an additional dependency. "
    'You will need to pip install "botocore[crt]" before proceeding.'
)
TWO_PROFILES = "[default]\nregion = us-east-1\n\n[profile work]\nregion = eu-west-1\n"
THE_CASE = "AWS Support (Account and billing > Account Activation > Bedrock Allowlisting)"


def aws_error(code: str, message: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": message}}, "Converse")


def aws_files(monkeypatch, tmp_path, config: str = "", credentials: str = "") -> None:
    """The AWS files of the machine, for the AWS library: the two given here, or none at all."""
    for variable, name, text in (
        ("AWS_CONFIG_FILE", "config", config), ("AWS_SHARED_CREDENTIALS_FILE", "credentials", credentials),
    ):
        path = tmp_path / "aws" / name
        if text:
            path.parent.mkdir(exist_ok=True)
            path.write_text(text, encoding="utf-8")
        monkeypatch.setenv(variable, str(path))
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_PROFILE", raising=False)
    # With it, even empty, the AWS library makes a session for a profile that does not exist,
    # and only refuses it when credentials are asked.
    monkeypatch.delenv("AWS_DATA_PATH", raising=False)


def many_profiles(count: int) -> str:
    return "".join(f"[profile team-{number:03}]\nregion = us-east-1\n" for number in range(1, count + 1))


class NoCredentials:
    """Stands in for the AWS session of a client: asking it for credentials fails as given."""

    def __init__(self, error: BotoCoreError):
        self.error = error

    def get_credentials(self):
        raise self.error


def installed(monkeypatch, holder: str, source: bool = False) -> None:
    """The copy that runs sits in an environment held by `holder`, and comes from a source folder
    or from PyPI."""
    monkeypatch.setattr(update, "this_environment", lambda: holder)
    monkeypatch.setattr(update, "this_install", lambda: ("source", "/somewhere") if source else (holder, ""))


@pytest.fixture
def screen():
    """What the tool prints, on a screen wide enough for its longest line (a list of 20 profiles)."""
    before, out = ui.console, io.StringIO()
    ui.set_console(Console(file=out, width=1000, force_terminal=False))
    yield out
    ui.set_console(before)


def test_loading_conftest_sets_aside_the_aws_files_the_profiles_and_the_key_of_the_environment(tmp_path):
    """What tests/conftest.py does when it is loaded, from a script too: tried in a process of its
    own, started with a key, a profile and two AWS files named by the environment."""
    (tmp_path / "config").write_text("[profile of-the-developer]\n", encoding="utf-8")
    named = {
        "AWS_BEARER_TOKEN_BEDROCK": "made-up", "AWS_PROFILE": "made-up", "AWS_DEFAULT_PROFILE": "made-up",
        "AWS_CONFIG_FILE": str(tmp_path / "config"), "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "credentials"),
    }
    script = (
        "import os, sys\n"
        "sys.path.insert(0, os.getcwd())  # the repository, also where Python leaves the current folder out\n"
        "import tests.conftest as conftest\n"
        "from terminallm.bedrock import profile_names\n"
        "removed = ('AWS_BEARER_TOKEN_BEDROCK', 'AWS_PROFILE', 'AWS_DEFAULT_PROFILE')\n"
        "left = [name for name in removed if name in os.environ]\n"
        "files = ('AWS_CONFIG_FILE', 'AWS_SHARED_CREDENTIALS_FILE')\n"
        "print(left, all(os.environ[name].startswith(conftest.RUN_HOME) for name in files), profile_names())\n"
    )

    done = subprocess.run(
        [sys.executable, "-c", script], cwd=Path(__file__).resolve().parent.parent, env={**os.environ, **named},
        capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120,
    )

    assert done.stdout.strip() == "[] True []", done.stderr


# ── An account AWS refuses ───────────────────────────────────────────────────

@pytest.mark.parametrize("message", [ERROR_002, f"{EVERY_MODEL}.", ERROR_002.upper()])
def test_an_account_that_aws_refuses_is_said_to_be_refused_as_a_whole(message):
    said = describe_error(aws_error("ValidationException", message), "some.model", "us-east-1")

    assert said.startswith(f"Bedrock refused the request: {message}\n")  # AWS's own words stay
    assert "AWS refuses model calls for this whole AWS account, whatever the identity, the model or the region" in said
    assert "nothing in TerminaLLM or in IAM changes it" in said
    assert f"Only AWS lifts it: open a case with {THE_CASE}" in said
    assert "try credentials of another AWS account (--profile)" in said
    assert "/compact" not in said and "/tools off" not in said  # the advice for a request that is too long


@pytest.mark.parametrize("message", [
    "Operation not allowed", "operation not allowed.", " Operation not allowed \n",  # what AWS documents
    ONE_PROVIDER,  # the same ending about the models of one provider
])
def test_the_other_answers_about_the_account_say_no_more_than_is_known_of_them(message):
    said = describe_error(aws_error("ValidationException", message), "some.model", "us-east-1")

    assert said.startswith(f"Bedrock refused the request: {message}\n")
    assert "a restriction on the AWS account itself, not on your identity" in said
    assert "its advice for such a restriction is to contact AWS Support" in said
    assert "To see whether every model is refused, try another one with /model <id>" in said
    assert "try credentials of another AWS account (--profile)" in said
    # What is said of the other sentence only is not said of these.
    assert "whole AWS account" not in said and "the model or the region" not in said
    assert "Bedrock Allowlisting" not in said and "/compact" not in said


@pytest.mark.parametrize("message", [
    "Operation not allowed: this model does not take a tool list",  # more than those words: another refusal
    "Tool use with this model: operation not allowed",  # those words at the end of another refusal
    "This operation is not allowed for the model",
    "Provisioned throughput is not supported for this account.",  # about the account, not a refusal of it
    "Malformed input request: extraneous key [x] is not permitted, please reformat your input and try again.",
    "Input is too long for requested model.",
    "",
])
def test_any_other_rejected_request_keeps_the_general_advice(message):
    said = describe_error(aws_error("ValidationException", message))

    assert "AWS account" not in said and "AWS Support" not in said
    assert "/compact" in said and "/tools off" in said


@pytest.mark.parametrize("message", [ERROR_002, "Operation not allowed"])
def test_the_words_of_a_refused_account_under_another_error_code_are_not_read_as_one(message):
    said = describe_error(aws_error("InternalServerException", message))

    assert said == f"AWS error (InternalServerException): {message}"


@pytest.mark.parametrize("message", [NOT_FOR_THIS_ACCOUNT, NOT_FOR_THIS_ACCOUNT.upper()])
def test_a_model_aws_does_not_offer_to_the_account_is_not_a_matter_of_permissions(message):
    said = describe_error(aws_error("AccessDeniedException", message), "some.model", "us-east-1")

    assert message in said
    assert "AWS does not offer 'some.model' to this AWS account" in said
    assert "IAM permissions and the model access settings do not change it" in said
    assert "/model <id>" in said and "AWS Sales contact form" in said
    assert "Check that your identity" not in said


def test_those_words_under_another_error_code_are_not_read_as_a_model_that_is_not_offered():
    said = describe_error(aws_error("ResourceNotFoundException", NOT_FOR_THIS_ACCOUNT), "some.model", "us-east-1")

    assert said.startswith("Model 'some.model' was not found in region 'us-east-1'.")
    assert "restriction on the account" not in said


@pytest.mark.parametrize("message", [
    "not authorized to perform: bedrock:InvokeModel",
    "The account 123456789012 is not authorized to perform: bedrock:InvokeModel",  # names the account, not a model
])
def test_any_other_denied_access_is_still_about_permissions(message):
    said = describe_error(aws_error("AccessDeniedException", message), "m")

    assert "Check that your identity can call" in said and "restriction on the account" not in said


def test_doctor_says_the_account_is_refused_and_tries_no_other_model_call(tmp_path):
    class Control:
        def list_foundation_models(self, **_):
            return {"modelSummaries": []}

        def list_inference_profiles(self, **_):
            return {"inferenceProfileSummaries": []}

    runtime = FakeRuntime([aws_error("ValidationException", ERROR_002)])
    client = BedrockClient({"model_id": "test.model"}, client=runtime, control_client=Control())
    client.check_credentials = lambda: (True, "test credentials")
    cfg = dict(DEFAULT_CONFIG, model_id="test.model", region="us-east-1")
    checks = {check.label: check for check in doctor.run(cfg, tmp_path, client)}

    assert checks["Model answers"].status == doctor.FAIL
    assert "whole AWS account" in checks["Model answers"].advice
    assert "Bedrock Allowlisting" in checks["Model answers"].advice
    assert checks["Streaming"].status == checks["Tools"].status == doctor.SKIP
    assert len(runtime.requests) == 1
    assert checks["Model list"].status == doctor.OK  # listing models is still allowed to such an account
    assert doctor.failed(list(checks.values()))


# ── A profile that does not exist ────────────────────────────────────────────

def test_a_profile_that_does_not_exist_comes_with_the_ones_that_do_and_how_to_make_it(monkeypatch, tmp_path):
    aws_files(monkeypatch, tmp_path, TWO_PROFILES, "[from-the-other-file]\n")
    with pytest.raises(ProfileNotFound) as raised:  # the AWS library itself, reading those two files
        boto3.Session(profile_name="ghost").get_credentials()

    said = describe_error(raised.value)

    assert said.startswith("The config profile (ghost) could not be found.\n")
    assert "A profile is a name in the AWS files of this machine, not the name of an IAM user." in said
    assert "Profiles found here: default, from-the-other-file, work.\n" in said
    assert "`aws configure --profile ghost` (access keys)" in said
    assert "`aws configure sso --profile ghost` (single sign-on)" in said
    assert "or pick an existing one with --profile or /setup" in said


def test_a_machine_without_any_profile_is_told_so(monkeypatch, tmp_path):
    aws_files(monkeypatch, tmp_path)

    said = describe_error(ProfileNotFound(profile="ghost"))

    assert profile_names() == []
    assert "No profile was found here." in said and "Profiles found here" not in said
    assert "`aws configure --profile ghost`" in said


def test_the_profiles_are_listed_when_the_missing_one_is_named_by_the_environment(monkeypatch, tmp_path):
    """AWS_PROFILE=ghost: no session of the AWS library can be made then, and the names are still found."""
    monkeypatch.setenv("AWS_DATA_PATH", "")  # as a developer may have it: aws_files takes it away
    aws_files(monkeypatch, tmp_path, TWO_PROFILES)
    monkeypatch.setenv("AWS_PROFILE", "ghost")
    with pytest.raises(ProfileNotFound) as raised:
        boto3.Session()

    said = describe_error(raised.value)

    assert profile_names() == ["default", "work"]
    assert "Profiles found here: default, work." in said and "`aws configure --profile ghost`" in said


@pytest.mark.parametrize("count, end", [
    (20, "team-019, team-020."),
    (21, "team-019, team-020, and 1 more (`aws configure list-profiles` lists them all)."),
    (300, "team-019, team-020, and 280 more (`aws configure list-profiles` lists them all)."),
])
def test_a_machine_with_many_profiles_gets_the_first_ones_and_a_count(monkeypatch, tmp_path, count, end):
    aws_files(monkeypatch, tmp_path, many_profiles(count))

    said = describe_error(ProfileNotFound(profile="ghost"))

    assert len(profile_names()) == count
    assert f"Profiles found here: team-001, team-002, {'team-003, ' * (count > 2)}" in said
    assert f"{end}\nCreate it with" in said and "team-021" not in said


def test_nothing_but_the_names_comes_out_of_the_aws_files(monkeypatch, tmp_path, screen):
    """Rule 5: what the files hold beside the names of their profiles stays there."""
    aws_files(
        monkeypatch, tmp_path,
        "[profile work]\nregion = eu-west-9\nsso_start_url = https://made-up.example/start\n",
        "[work]\naws_access_key_id = MADE-UP-KEY-ID\naws_secret_access_key = made-up-secret-value\n",
    )
    state = a_session(monkeypatch, tmp_path)
    answering(monkeypatch, None, None, None)

    cli.run_setup(state)
    said = describe_error(ProfileNotFound(profile="ghost")) + screen.getvalue()

    assert "Profiles found here: work." in said
    for kept_there in ("MADE-UP-KEY-ID", "made-up-secret-value", "made-up.example", "eu-west-9"):
        assert kept_there not in said


def test_doctor_draws_the_names_of_the_profiles_as_they_are(monkeypatch, screen):
    """Names that hold the code of a picture between two colons (:1234:, :key:, :new:, :id:):
    the list is there to pick a name from, and the command to be typed as it is."""
    monkeypatch.setattr(bedrock, "profile_names", lambda: ["acct:1234:admin", "default", "dev:key:prod"])
    said = describe_error(ProfileNotFound(profile="corp:new:dev"))

    ui.print_check(doctor.Check(doctor.FAIL, "AWS credentials", "", said))
    ui.print_check(doctor.Check(doctor.OK, "Model answers", "corp:id:model in us-east-1"))

    shown = screen.getvalue()
    assert "The config profile (corp:new:dev) could not be found." in shown
    assert "Profiles found here: acct:1234:admin, default, dev:key:prod." in shown
    assert "`aws configure --profile corp:new:dev`" in shown
    assert "corp:id:model in us-east-1" in shown


def test_a_profile_name_that_a_shell_would_split_is_quoted_in_the_command(monkeypatch, tmp_path):
    aws_files(monkeypatch, tmp_path)
    quoted = '"my profile"' if os.name == "nt" else "'my profile'"

    said = describe_error(ProfileNotFound(profile="my profile"))

    assert "The config profile (my profile) could not be found." in said
    assert f"`aws configure --profile {quoted}`" in said
    assert f"`aws configure sso --profile {quoted}`" in said


@pytest.mark.parametrize("word, on_windows, elsewhere", [
    ("work", "work", "work"),
    ("team-2.eu_west@corp", "team-2.eu_west@corp", "team-2.eu_west@corp"),
    ("soci\u00e9t\u00e9", "soci\u00e9t\u00e9", "'soci\u00e9t\u00e9'"),  # letters of any alphabet
    ("\u00e9quipe", "\u00e9quipe", "'\u00e9quipe'"),  # as the first sign too
    ("my profile", '"my profile"', "'my profile'"),
    ("ma soci\u00e9t\u00e9", '"ma soci\u00e9t\u00e9"', "'ma soci\u00e9t\u00e9'"),  # and between quotes
    ("a,b", '"a,b"', "a,b"),  # PowerShell would make two words of it
    ("@corp", '"@corp"', "@corp"),  # a variable of this one
    ("-a.b", '"-a.b"', "-a.b"),  # and two words of this one
    (".hidden", '".hidden"', ".hidden"),  # any word that begins with a mark is given its quotes
    ("+a", '"+a"', "+a"),
    ("=a", '"=a"', "=a"),
    (":a", '":a"', ":a"),
    # No spelling on Windows: a sign one of its shells acts on even between double quotes...
    ("%PATH%", "", "%PATH%"),
    ("$(id)", "", "'$(id)'"),
    ('say "hi"', "", "'say \"hi\"'"),
    ("a`b", "", "'a`b'"),
    ("wow!", "", "'wow!'"),
    ("a^b", "", "'a^b'"),
    ("two\nlines", "", "'two\nlines'"),
    ("a\u201db", "", "'a\u201db'"),  # PowerShell takes the typographic quotation marks for a double quote
    ("my \u201cfirst\u201d profile", "", "'my \u201cfirst\u201d profile'"),
    ("\u201elow", "", "'\u201elow'"),
    # ... or a sign that is not known to mean itself there in every case.
    ("back\\", "", "'back\\'"),  # the bash that comes with Git reads a backslash
    ("a b\\", "", "'a b\\'"),  # and between quotes the last one would take the closing quote with it
    ("corp\\someone", "", "'corp\\someone'"),
    ("team/dev", "", "team/dev"),  # that bash may take a slash for a path of its own
    ("a&b|c", "", "'a&b|c'"),  # cmd.exe reads these again when `aws` is a batch file
    ("it's", "", "'it'\"'\"'s'"),
    ("a;b", "", "'a;b'"),
    ("(x)", "", "'(x)'"),
    ("it\u2019s", "", "'it\u2019s'"),
    ("a\u00a0b", "", "'a\u00a0b'"),  # a no-break space
    ("", "", "''"),  # and no word at all is not a word between quotes
])
def test_a_word_is_quoted_the_way_the_shells_of_each_system_read_it(word, on_windows, elsewhere):
    assert bedrock._for_a_shell(word, windows=True) == on_windows
    assert bedrock._for_a_shell(word, windows=False) == elsewhere


FIRST_ON_WINDOWS = set(string.ascii_letters + string.digits + "_")  # what a word may begin with, as it is
LATER_ON_WINDOWS = FIRST_ON_WINDOWS | set("@+=:.-")  # and go on with
BETWEEN_QUOTES_ON_WINDOWS = LATER_ON_WINDOWS | set(" ,")


def test_on_windows_every_ascii_sign_gets_the_spelling_it_is_known_to_need_and_no_other():
    """One sign at a time and in each place: a word with two signs hides one that was wrongly
    taken for plain, and the first sign of a word is read by a part of its own."""
    for sign in map(chr, range(128)):
        for word, as_it_is in (
            (sign, FIRST_ON_WINDOWS),  # a word of one sign
            (f"a{sign}b", LATER_ON_WINDOWS), (f"{sign}a", FIRST_ON_WINDOWS), (f"a{sign}", LATER_ON_WINDOWS),
        ):
            spelled = word if sign in as_it_is else f'"{word}"' if sign in BETWEEN_QUOTES_ON_WINDOWS else ""
            assert bedrock._for_a_shell(word, windows=True) == spelled, (sign, word)
        # Three words that need their quotes for a space: the sign first, among the others, and last.
        for word in (f"{sign}a b", f"a {sign}b", f"a b{sign}"):
            spelled = f'"{word}"' if sign in BETWEEN_QUOTES_ON_WINDOWS else ""
            assert bedrock._for_a_shell(word, windows=True) == spelled, (sign, word)


@pytest.mark.parametrize("sign", [
    "\u201c", "\u201d", "\u201e",  # the three that PowerShell takes for a double quote
    "\u2018", "\u2019", "\u201a", "\u201b",  # the four it takes for a single quote
    "\u2013", "\u2014", "\u2015",  # the three it takes for a dash
    "\uff02", "\u00a0", "\u2028", "\x85", "\U0001f511",
])
def test_on_windows_a_sign_from_outside_ascii_that_is_no_letter_gets_no_spelling(sign):
    for word in (f"a{sign}b", f"{sign}a", f"a{sign}", f"{sign}a b", f"a {sign}b", f"a b{sign}"):
        assert bedrock._for_a_shell(word, windows=True) == ""


def test_on_windows_only_a_letter_or_a_digit_from_outside_ascii_gets_a_spelling():
    """Every sign there is, first, after the first and between quotes: a list of signs, in a
    pattern or in a test, can only hold the ones somebody thought of."""
    for sign in map(chr, range(128, sys.maxunicode + 1)):
        for word, spelled in ((f"{sign}a", f"{sign}a"), (f"a{sign}", f"a{sign}"), (f"a {sign}", f'"a {sign}"')):
            assert bedrock._for_a_shell(word, windows=True) == (spelled if sign.isalnum() else ""), ascii(word)


def words_with_a_spelling_on_windows() -> list[str]:
    """Words made with each ASCII mark in each place, and a few names: those that are given a spelling."""
    words = ["work", "my profile", "team-2.eu_west@corp", "-a.b", "@corp"]
    words += ["soci\u00e9t\u00e9", "\u00e9quipe", "ma soci\u00e9t\u00e9"]  # a letter from outside ASCII in each place
    for sign in string.punctuation + " ":
        words += [f"a{sign}b", f"{sign}a", f"a{sign}", f"{sign}a b", f"a {sign}b", f"a b{sign}"]
    return [word for word in dict.fromkeys(words) if bedrock._for_a_shell(word, windows=True)]


def test_the_words_tried_in_the_shells_of_windows_hold_every_sign_that_has_a_spelling():
    """What the test below hands to cmd.exe and PowerShell, checked on every system."""
    words = words_with_a_spelling_on_windows()
    tried = set("".join(words))

    assert set("_+=:.@-, ") <= tried and not tried & set("\"%$`!^&|<>;'()[]{}#*~?/\\")
    assert {"a,b", ",a", "a,", "a ", " a", "@a", "a@", "-a", "a-", "@a b", "-a b", "a b@", "a b-"} <= set(words)
    assert {"a @b", "a -b", "a ,b", "+a", "=a", ":a", ".a", "_a"} <= set(words)
    assert {"soci\u00e9t\u00e9", "\u00e9quipe", "ma soci\u00e9t\u00e9"} <= set(words)
    assert len(words) > 50


@pytest.mark.skipif(os.name != "nt", reason="the shells of Windows read the words: there is none here")
@pytest.mark.parametrize("through", ["a program", "a batch file"])
@pytest.mark.parametrize("shell", ["cmd", "powershell", "pwsh"])
def test_on_windows_each_shell_hands_a_program_the_word_that_was_spelled(tmp_path, shell, through):
    """The spellings typed in a real command line, as the command of the message would be: the
    program at the end, started directly or by a batch file as some `aws` commands are, says
    which words it was given."""
    found = shutil.which(shell)
    if found is None:
        pytest.skip(f"{shell} is not installed here")
    words = words_with_a_spelling_on_windows()
    spelled = " ".join(bedrock._for_a_shell(word, windows=True) for word in words)
    echo = tmp_path / "echo.py"
    echo.write_text("import sys\nprint(ascii(sys.argv[1:]))\n", encoding="utf-8")
    command = f'"{sys.executable}" "{echo}"'
    if through == "a batch file":  # in ASCII whatever the folders are called: it finds the two by itself
        batch = tmp_path / "echo.cmd"
        batch.write_bytes(b'@"%PYTHON_OF_THE_TEST%" "%~dp0echo.py" %*\r\n')
        command = f'"{batch}"'

    if shell == "cmd":  # /s: the line between the outer quotes is read as it would be typed
        asked = f'"{found}" /d /s /c "{command} {spelled}"'
    else:  # the line as it is, in the encoding these two take: nothing stands between it and their reader
        typed = base64.b64encode(f"& {command} {spelled}".encode("utf-16-le")).decode("ascii")
        asked = [found, "-NoProfile", "-NonInteractive", "-EncodedCommand", typed]
    done = subprocess.run(
        asked, env={**os.environ, "PYTHON_OF_THE_TEST": sys.executable},
        capture_output=True, stdin=subprocess.DEVNULL, timeout=300,
    )

    # One line is printed; should a shell fold it on the way, its pieces are put back together.
    said = "".join(done.stdout.decode("ascii", "replace").splitlines()).strip()
    assert said.startswith("[") and said.endswith("]"), (said, done.stderr.decode("ascii", "replace"))
    assert ast.literal_eval(said) == words


def test_a_name_with_no_safe_spelling_on_windows_leaves_the_command_its_placeholder(monkeypatch, tmp_path):
    aws_files(monkeypatch, tmp_path)
    monkeypatch.setattr(bedrock, "_for_a_shell", functools.partial(bedrock._for_a_shell, windows=True))

    said = describe_error(ProfileNotFound(profile="%PATH%"))

    assert "The config profile (%PATH%) could not be found." in said  # the name itself is still said
    assert "`aws configure --profile <name>`" in said and "--profile %PATH%" not in said


def test_an_error_without_the_name_of_the_profile_still_says_how_one_is_made(monkeypatch, tmp_path):
    aws_files(monkeypatch, tmp_path)

    said = describe_error(ProfileNotFound(profile=""))

    assert "`aws configure --profile <name>`" in said and "`aws configure sso --profile <name>`" in said


def test_the_names_of_the_profiles_are_never_what_stops_a_message(monkeypatch):
    def unreadable():
        raise OSError("the AWS files cannot be read")

    monkeypatch.setattr(botocore.session, "Session", unreadable)

    assert profile_names() == []
    assert "No profile was found here." in describe_error(ProfileNotFound(profile="ghost"))


@pytest.mark.parametrize("config", [
    b"[profile work\nregion = eu-west-1\n",  # a section never closed
    b"region = eu-west-1\n[default]\n",  # a line above any section
    b"[profile work]\nregion = a\n[profile work]\nregion = b\n",  # the same profile twice
])
def test_an_aws_file_the_library_cannot_read_does_not_stop_a_message(monkeypatch, tmp_path, config):
    """The AWS library itself, on a file it refuses: its error is not an OSError."""
    aws_files(monkeypatch, tmp_path)
    (tmp_path / "aws").mkdir()
    (tmp_path / "aws" / "config").write_bytes(config)
    with pytest.raises(BotoCoreError):
        botocore.session.Session().available_profiles  # noqa: B018 - the library does refuse this file

    assert profile_names() == []
    assert "No profile was found here." in describe_error(ProfileNotFound(profile="ghost"))


def test_the_credential_check_explains_a_missing_profile(monkeypatch, tmp_path):
    aws_files(monkeypatch, tmp_path, TWO_PROFILES)
    client = BedrockClient({"profile": "ghost"})
    client._get_session = lambda: NoCredentials(ProfileNotFound(profile="ghost"))

    ok, said = client.check_credentials()

    assert not ok
    assert "Profiles found here: default, work." in said and "`aws configure --profile ghost`" in said


def test_the_credential_check_explains_a_profile_the_aws_library_refuses(monkeypatch, tmp_path):
    """The AWS library itself, which refuses such a profile when the session is made, before any
    credentials are asked. The files are the two of this test and the profile is in neither."""
    aws_files(monkeypatch, tmp_path, TWO_PROFILES)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")  # should the code ever go on to ask for credentials
    monkeypatch.setattr(BedrockClient, "_get_session", REAL_AWS_SESSION)

    ok, said = BedrockClient({"profile": "ghost"}).check_credentials()

    assert not ok
    assert said.startswith("The config profile (ghost) could not be found.\n")
    assert "Profiles found here: default, work." in said


# ── A profile that needs one more component ──────────────────────────────────

@pytest.mark.parametrize("holder, source, command, in_its_environment", [
    ("uv", False, 'uv tool install terminallm --with "botocore[crt]"', False),
    ("uv", True, 'uv tool install <what this copy was installed from> --with "botocore[crt]"', False),
    ("pipx", False, 'pipx runpip terminallm install "botocore[crt]"', False),
    ("pipx", True, 'pipx runpip terminallm install "botocore[crt]"', False),
    ("uv pip", False, 'uv pip install "botocore[crt]"', True),
    ("uv pip", True, 'uv pip install "botocore[crt]"', True),
    ("pip", False, 'python -m pip install "botocore[crt]"', True),
    ("pip", True, 'python -m pip install "botocore[crt]"', True),
])
def test_a_profile_made_with_aws_login_says_which_component_to_add_and_how(
    monkeypatch, holder, source, command, in_its_environment,
):
    installed(monkeypatch, holder, source)
    client = BedrockClient({"profile": "signed"})
    client._get_session = lambda: NoCredentials(MissingDependencyException(msg=LOGIN_NEEDS_A_COMPONENT))

    ok, said = client.check_credentials()

    assert not ok
    assert said.startswith("This AWS profile signs in with `aws login`") and "(botocore[crt])" in said
    assert f"\n  {command}\n" in said
    assert ("in the Python environment that runs TerminaLLM" in said) is in_its_environment
    assert "then start TerminaLLM again" in said and "--profile or /setup" in said
    assert "before proceeding" not in said  # the library's own advice, which names pip alone
    # pipx's own way to add a package leaves botocore alone, and with --force may add nothing.
    assert "pipx inject" not in said and "--force" not in said


@pytest.mark.parametrize("words", [
    LOGIN_NEEDS_A_COMPONENT,
    LOGIN_NEEDS_A_COMPONENT.replace("Using the login", "Login"),  # the same, with a capital
])
def test_the_same_need_met_outside_the_credential_check_is_explained_too(monkeypatch, words):
    installed(monkeypatch, "uv")

    said = describe_error(MissingDependencyException(msg=words), "some.model", "us-east-1")

    assert "aws login" in said and 'uv tool install terminallm --with "botocore[crt]"' in said


def test_that_component_asked_for_another_reason_does_not_speak_of_aws_login(monkeypatch):
    installed(monkeypatch, "pipx")
    other = 'Using asymmetric signature version 4 requires an additional dependency. Install "botocore[crt]".'

    said = describe_error(MissingDependencyException(msg=other))

    assert said.startswith("The AWS library needs one more component for this (botocore[crt]).")
    assert "aws login" not in said and 'pipx runpip terminallm install "botocore[crt]"' in said


def test_another_missing_component_is_left_in_the_words_of_the_library():
    said = describe_error(MissingDependencyException(msg="something else is missing"))

    assert said == "AWS client error: Missing Dependency: something else is missing"


def test_the_aws_library_asks_for_that_component_in_the_words_this_relies_on(monkeypatch, tmp_path):
    """The explanation is chosen from what the AWS library says: this is that library, on a
    profile made with `aws login`, with no file of a signed-in session behind it."""
    if not hasattr(botocore.credentials, "LoginProvider"):
        pytest.skip("this version of the AWS library does not know profiles made with `aws login`")
    if importlib.util.find_spec("awscrt") is not None:
        pytest.skip("the component is installed here: the library does not ask for it")
    aws_files(monkeypatch, tmp_path, "[profile signed]\nlogin_session = arn:aws:iam::123456789012:user/someone\n")
    installed(monkeypatch, "uv")

    with pytest.raises(MissingDependencyException) as raised:
        boto3.Session(profile_name="signed").get_credentials()
    said = describe_error(raised.value)

    assert said.startswith("This AWS profile signs in with `aws login`")
    assert 'uv tool install terminallm --with "botocore[crt]"' in said


# ── The command that adds a package next to this copy ────────────────────────

@pytest.mark.parametrize("holder, command, in_its_environment", [
    ("uv", 'uv tool install terminallm --with "a[b]"', False),
    ("pipx", 'pipx runpip terminallm install "a[b]"', False),  # the installer, run inside the copy
    ("uv pip", 'uv pip install "a[b]"', True),
    ("pip", 'python -m pip install "a[b]"', True),
    ("something else", 'python -m pip install "a[b]"', True),
])
def test_the_command_that_adds_a_package_is_the_one_of_the_tool_that_holds_the_copy(
    monkeypatch, holder, command, in_its_environment,
):
    installed(monkeypatch, holder)

    assert update.how_to_add("a[b]") == (command, in_its_environment)


@pytest.mark.parametrize("marker, installer, holder", [
    ("uv-receipt.toml", "uv", "uv"),
    ("pipx_metadata.json", "pip", "pipx"),
    ("pipx_metadata.json", "uv", "pipx"),  # pipx may use uv to install: the environment is still its own
    ("", "uv", "uv pip"),
    ("", "pip", "pip"),
    ("", "", "pip"),
])
def test_the_tool_that_holds_an_environment_is_told_from_its_marker_then_from_the_installer(
    tmp_path, marker, installer, holder,
):
    if marker:
        (tmp_path / marker).write_text("", encoding="utf-8")

    assert update.who_holds(tmp_path, installer) == holder


def test_a_copy_from_a_source_folder_is_still_told_which_tool_holds_its_environment(monkeypatch, tmp_path):
    """Where a copy comes from and where it sits are two things: a checkout installed with pipx
    is added to with pipx."""
    (tmp_path / "pipx_metadata.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(update.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(update, "this_install", lambda: ("source", "/a/checkout"))

    assert update.this_environment() == "pipx"
    assert update.how_to_add("botocore[crt]") == ('pipx runpip terminallm install "botocore[crt]"', False)


@pytest.mark.parametrize("written, command", [
    ("uv\n", 'uv pip install "botocore[crt]"'),  # an environment made by uv has no pip
    ("pip\n", 'python -m pip install "botocore[crt]"'),
    (None, 'python -m pip install "botocore[crt]"'),  # a copy whose installer wrote nothing
])
def test_an_environment_without_a_marker_is_told_from_what_the_installer_of_this_copy_wrote(
    monkeypatch, tmp_path, written, command,
):
    """The INSTALLER file of the copy that runs, read with its end of line, through this_environment."""
    class Installed:
        def read_text(self, name):
            return {"INSTALLER": written}.get(name)

    monkeypatch.setattr(update.metadata, "distribution", lambda name: Installed())
    monkeypatch.setattr(update.sys, "prefix", str(tmp_path))  # no marker of uv or pipx at its root

    assert update.how_to_add("botocore[crt]") == (command, True)


def test_a_copy_without_metadata_is_still_told_from_the_marker_of_its_environment(monkeypatch, tmp_path):
    def not_installed(name):
        raise metadata.PackageNotFoundError(name)

    (tmp_path / "uv-receipt.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr(update.metadata, "distribution", not_installed)
    monkeypatch.setattr(update.sys, "prefix", str(tmp_path))

    assert update.this_environment() == "uv"


def test_the_tool_that_holds_the_environment_is_never_what_stops_a_message(monkeypatch):
    def breaks(*args):
        raise RuntimeError("the metadata of this copy cannot be read")

    monkeypatch.setattr(update.metadata, "distribution", breaks)

    assert update.this_environment() == "pip"


# ── /setup ───────────────────────────────────────────────────────────────────

def a_session(monkeypatch, tmp_path, credentials=lambda cfg: (True, "test credentials"), **saved):
    """The state of a session whose clients never reach AWS: `credentials` is what their check finds."""
    def client_for(cfg):
        client = BedrockClient(cfg, client=FakeRuntime([]))
        client.check_credentials = lambda: credentials(cfg)
        return client

    monkeypatch.setattr(cli, "BedrockClient", client_for)
    return cli.AppState(dict(DEFAULT_CONFIG, memory_enabled=False, **saved), {}, tmp_path, Permissions(mode="deny"))


def answering(monkeypatch, *answers) -> list:
    """What is typed at each question of /setup in turn, None for Enter alone. Returns the
    questions as they were asked: (the words, whether the saved value is shown behind them)."""
    questions, left = [], list(answers)

    def ask(prompt, *args, default="", show_default=True, **kwargs):
        questions.append((getattr(prompt, "plain", prompt), show_default))
        answer = left.pop(0)
        return default if answer is None else answer

    monkeypatch.setattr(Prompt, "ask", ask)
    return questions


def test_setup_says_what_a_profile_is_and_which_ones_this_machine_has(monkeypatch, tmp_path, screen):
    aws_files(monkeypatch, tmp_path, TWO_PROFILES)
    state = a_session(monkeypatch, tmp_path)
    answering(monkeypatch, None, None, None)

    cli.run_setup(state)

    said = screen.getvalue()
    assert "A profile is a name in the AWS files of this machine, not the name of an IAM user." in said
    assert "Profiles found here: default, work." in said


def test_setup_says_it_above_the_first_question(monkeypatch, tmp_path, screen):
    aws_files(monkeypatch, tmp_path, TWO_PROFILES)
    state = a_session(monkeypatch, tmp_path)
    shown = []  # what the screen held when each question was asked

    def ask(prompt, *args, default="", **kwargs):
        shown.append(screen.getvalue())
        return default

    monkeypatch.setattr(Prompt, "ask", ask)

    cli.run_setup(state)

    assert "not the name of an IAM user. Profiles found here: default, work." in shown[0]


def test_setup_on_a_machine_without_a_profile_says_how_one_is_made(monkeypatch, tmp_path, screen):
    aws_files(monkeypatch, tmp_path)
    state = a_session(monkeypatch, tmp_path)
    answering(monkeypatch, None, None, None)

    cli.run_setup(state)

    assert "No profile was found here: `aws configure --profile <name>` makes one." in screen.getvalue()


def test_setup_on_a_machine_with_many_profiles_names_the_first_ones_and_counts_the_others(
    monkeypatch, tmp_path, screen,
):
    aws_files(monkeypatch, tmp_path, many_profiles(45))
    state = a_session(monkeypatch, tmp_path)
    answering(monkeypatch, None, None, None)

    cli.run_setup(state)

    said = screen.getvalue()
    assert "team-020, and 25 more (`aws configure list-profiles` lists them all)." in said
    assert "team-021" not in said


def test_setup_keeps_the_saved_profile_on_enter_and_says_how_to_have_none(monkeypatch, tmp_path, screen):
    aws_files(monkeypatch, tmp_path, TWO_PROFILES)
    state = a_session(monkeypatch, tmp_path, profile="work")
    questions = answering(monkeypatch, None, None, None)

    cli.run_setup(state)

    assert questions[0] == ("AWS profile (Enter keeps work, - for none: the default credential chain)", False)
    assert state.cfg["profile"] == "work" and load_config()["profile"] == "work"


@pytest.mark.parametrize("typed", ["-", " - "])
@pytest.mark.parametrize("saved", [{"profile": "work"}, {}], ids=["a profile saved", "none saved"])
def test_setup_goes_back_to_no_profile_with_a_dash(monkeypatch, tmp_path, screen, typed, saved):
    aws_files(monkeypatch, tmp_path, TWO_PROFILES)
    state = a_session(monkeypatch, tmp_path, **saved)
    answering(monkeypatch, typed, None, None)

    cli.run_setup(state)

    assert state.cfg["profile"] is None and load_config()["profile"] is None
    assert state.client.profile is None  # the client of the session is the one without a profile


@pytest.mark.parametrize("typed, kept", [(None, "-"), ("-", "-"), (" ", None), ("work", "work")])
def test_a_saved_profile_that_is_itself_a_dash_is_kept_by_enter_as_the_question_says(
    monkeypatch, tmp_path, screen, typed, kept,
):
    aws_files(monkeypatch, tmp_path, TWO_PROFILES)
    state = a_session(monkeypatch, tmp_path, profile="-")
    questions = answering(monkeypatch, typed, None, None)

    cli.run_setup(state)

    assert questions[0] == ("AWS profile (Enter keeps -, a space for none: the default credential chain)", False)
    assert state.cfg["profile"] == kept and load_config()["profile"] == kept


def test_setup_without_a_saved_profile_takes_enter_for_none_and_a_name_for_a_profile(monkeypatch, tmp_path, screen):
    aws_files(monkeypatch, tmp_path, TWO_PROFILES)
    state = a_session(monkeypatch, tmp_path)
    questions = answering(monkeypatch, None, None, None, " work ", None, None)

    cli.run_setup(state)
    assert questions[0] == ("AWS profile (Enter for none: the default credential chain)", False)
    assert state.cfg["profile"] is None

    cli.run_setup(state)
    assert state.cfg["profile"] == "work" and load_config()["profile"] == "work"
    assert state.client.profile == "work"


@pytest.mark.parametrize("name", ["[red]team", "a:smile:b", "dev:key:prod", "back\\", "[/]"])
def test_a_saved_profile_name_is_drawn_as_it_is_in_the_question(monkeypatch, tmp_path, name):
    """Square brackets, the name of a picture between colons, a backslash: a name, not a style."""
    aws_files(monkeypatch, tmp_path)
    state = a_session(monkeypatch, tmp_path, profile=name)
    asked = []

    def ask(prompt, *args, default="", **kwargs):
        asked.append(prompt)
        return default

    monkeypatch.setattr(Prompt, "ask", ask)
    before, quiet = ui.console, io.StringIO()
    ui.set_console(Console(file=quiet, width=400, force_terminal=False))
    try:
        cli.run_setup(state)
    finally:
        ui.set_console(before)

    drawn = io.StringIO()
    Console(file=drawn, width=400, force_terminal=False).print(asked[0])  # as Rich draws a question
    assert f"AWS profile (Enter keeps {name}, - for none: the default credential chain)" in drawn.getvalue()
    assert state.cfg["profile"] == name


@pytest.mark.parametrize("name", ["[red]team", "a:smile:b", "dev:key:prod", "back\\", "[/]"])
def test_a_saved_profile_name_is_drawn_as_it_is_by_config(screen, name):
    """/config, where the checklist sends whoever has just answered /setup."""
    ui.print_config_table(dict(DEFAULT_CONFIG, profile=name))

    assert f" {name} " in screen.getvalue()


def test_setup_saves_a_profile_that_does_not_exist_yet_and_says_how_to_make_it(monkeypatch, tmp_path, screen):
    """The name of an IAM user given as a profile: it is kept, with what is missing and how to make it."""
    aws_files(monkeypatch, tmp_path, TWO_PROFILES)

    def not_found(cfg):
        client = BedrockClient(cfg)
        client._get_session = lambda: NoCredentials(ProfileNotFound(profile=cfg.get("profile")))
        return client.check_credentials()

    state = a_session(monkeypatch, tmp_path, credentials=not_found)
    answering(monkeypatch, "new-user", None, None)

    cli.run_setup(state)

    said = screen.getvalue()
    assert state.cfg["profile"] == "new-user" and load_config()["profile"] == "new-user"
    assert "The config profile (new-user) could not be found." in said
    assert "Profiles found here: default, work." in said
    assert "`aws configure --profile new-user`" in said


# ── A single sign-on profile without a session ───────────────────────────────

SSO_PROFILES = (
    "[profile portal]\nsso_start_url = https://made-up.example/start\nsso_region = us-east-1\n"
    "sso_account_id = 123456789012\nsso_role_name = Someone\nregion = us-east-1\n\n"
    "[profile portal-new]\nsso_session = made-up-session\nsso_account_id = 123456789012\n"
    "sso_role_name = Someone\nregion = us-east-1\n\n"
    "[sso-session made-up-session]\nsso_start_url = https://made-up.example/start\nsso_region = us-east-1\n\n"
    # Profiles that take a role, and their credentials from another profile.
    "[profile role]\nrole_arn = arn:aws:iam::123456789012:role/Made-Up\nsource_profile = portal\n\n"
    "[profile role-new]\nrole_arn = arn:aws:iam::123456789012:role/Made-Up\nsource_profile = portal-new\n\n"
    "[profile role-of-a-role]\nrole_arn = arn:aws:iam::123456789012:role/Other\nsource_profile = role\n\n"
    "[profile round]\nrole_arn = arn:aws:iam::123456789012:role/Made-Up\nsource_profile = and-round\n\n"
    "[profile and-round]\nrole_arn = arn:aws:iam::123456789012:role/Made-Up\nsource_profile = round\n\n"
    "[profile role-of-nobody]\nrole_arn = arn:aws:iam::123456789012:role/Made-Up\nsource_profile = not-there\n\n"
    "[profile role-with-a-portal]\nrole_arn = arn:aws:iam::123456789012:role/Made-Up\nsource_profile = portal-new\n"
    "sso_start_url = https://other.example/start\nsso_region = us-east-1\n\n"
    # A source without a role is not followed by the AWS library: this profile signs in itself.
    "[profile portal-with-a-source]\nsso_start_url = https://made-up.example/start\nsso_region = us-east-1\n"
    "sso_account_id = 123456789012\nsso_role_name = Someone\nsource_profile = portal-new\n\n"
    "[profile keys]\nregion = us-east-1\n\n"
    "[profile role-of-keys]\nrole_arn = arn:aws:iam::123456789012:role/Made-Up\nsource_profile = keys\n\n"
    # As a source, a profile that holds access keys gives its own credentials, whatever role it names.
    "[profile keys-and-a-portal]\naws_access_key_id = MADE-UP-KEY-ID\naws_secret_access_key = made-up-secret-value\n"
    "role_arn = arn:aws:iam::123456789012:role/Made-Up\nsource_profile = portal-new\n"
    "sso_start_url = https://other.example/start\nsso_region = us-east-1\n"
    "sso_account_id = 123456789012\nsso_role_name = Someone\n\n"
    "[profile role-of-keys-and-a-portal]\nrole_arn = arn:aws:iam::123456789012:role/Other\n"
    "source_profile = keys-and-a-portal\n"
)
NO_TOKEN = SSOTokenLoadError(error_msg="Token for https://made-up.example/start does not exist")
NO_SESSION = [
    NO_TOKEN,
    SSOTokenLoadError(error_msg="Token for made-up-session does not exist"),
    UnauthorizedSSOTokenError(),
    type("DerivedByTheLibrary", (UnauthorizedSSOTokenError,), {})(),  # what recent versions raise for one that ran out
    TokenRetrievalError(provider="sso", error_msg="Token has expired and refresh failed"),
]
ANSWER = ([{"text": "an answer"}], "end_turn")


def a_client_of_work(*script) -> BedrockClient:
    """A client of the profile `work` whose model calls go as `script` says."""
    return BedrockClient({"model_id": "test.model", "profile": "work"}, client=FakeRuntime(script))


@pytest.mark.parametrize(
    "error", NO_SESSION, ids=["no session", "no session, named", "ran out", "ran out, a derived class", "not renewed"],
)
def test_a_single_sign_on_profile_without_a_session_is_told_how_to_sign_in(error):
    said = describe_error(error, "some.model", "us-east-1", "work")

    assert said.startswith(f"AWS client error: {error}\n")  # the words of the AWS library stay, as before
    assert "This AWS profile signs in with single sign-on" in said
    assert "its session is missing on this machine or has run out" in said
    assert said.endswith("Sign in with `aws sso login --profile work`, then try again.")


def test_without_any_profile_the_sign_in_command_names_the_default_one(monkeypatch, tmp_path):
    """The terminal the command is typed in may name another profile in its environment."""
    aws_files(monkeypatch, tmp_path, SSO_PROFILES)

    said = describe_error(NO_TOKEN)

    assert "This AWS profile signs in with single sign-on, and its session is missing" in said
    assert said.endswith("Sign in with `aws sso login --profile default`, then try again.")


@pytest.mark.parametrize("variable", ["AWS_PROFILE", "AWS_DEFAULT_PROFILE"])
def test_the_profile_the_environment_names_is_the_one_to_sign_in_with(monkeypatch, tmp_path, variable):
    """No profile given to TerminaLLM: the AWS library takes the one of the environment, and the
    command typed in another terminal has to name it."""
    aws_files(monkeypatch, tmp_path, SSO_PROFILES)
    monkeypatch.setenv(variable, "portal")

    said = describe_error(NO_TOKEN)

    assert "This AWS profile signs in with single sign-on, and its session is missing" in said
    assert "`aws sso login --profile portal`" in said


def test_with_both_variables_the_sign_in_command_names_the_one_the_aws_library_takes(monkeypatch, tmp_path):
    aws_files(monkeypatch, tmp_path, SSO_PROFILES)
    monkeypatch.setenv("AWS_PROFILE", "portal")
    monkeypatch.setenv("AWS_DEFAULT_PROFILE", "portal-new")
    taken = boto3.Session().profile_name

    assert taken in ("portal", "portal-new")
    assert f"`aws sso login --profile {taken}`" in describe_error(NO_TOKEN)


def test_a_profile_of_the_environment_is_spelled_for_the_shell_too(monkeypatch, tmp_path):
    aws_files(monkeypatch, tmp_path, SSO_PROFILES)
    monkeypatch.setenv("AWS_PROFILE", "my portal")
    quoted = '"my portal"' if os.name == "nt" else "'my portal'"

    assert f"`aws sso login --profile {quoted}`" in describe_error(NO_TOKEN)


def test_the_profile_given_goes_before_the_one_of_the_environment(monkeypatch, tmp_path):
    aws_files(monkeypatch, tmp_path, SSO_PROFILES)
    monkeypatch.setenv("AWS_PROFILE", "portal")

    assert "`aws sso login --profile work`" in describe_error(NO_TOKEN, profile="work")


def test_the_profile_is_spelled_for_the_shell_in_the_sign_in_command():
    quoted = '"my profile"' if os.name == "nt" else "'my profile'"

    assert f"`aws sso login --profile {quoted}`" in describe_error(NO_TOKEN, profile="my profile")


def test_a_profile_with_no_spelling_on_windows_leaves_the_sign_in_command_its_placeholder(monkeypatch):
    monkeypatch.setattr(bedrock, "_for_a_shell", functools.partial(bedrock._for_a_shell, windows=True))

    said = describe_error(NO_TOKEN, profile="%PATH%")

    assert "`aws sso login --profile <name>`" in said and "%PATH%" not in said


@pytest.mark.parametrize("in_use, signs_in", [
    ("role", "portal"),  # a role taken from a profile that holds the address of its portal
    ("role-new", "portal-new"),  # or from one that points to a session
    ("role-of-a-role", "portal"),  # however many steps away
    ("role-with-a-portal", "portal-new"),  # the profile the AWS library takes the credentials from
    ("role-of-keys-and-a-portal", "keys-and-a-portal"),  # a source with keys is asked for its own
    ("keys-and-a-portal", "portal-new"),  # the same profile in use takes its role, keys or not
])
def test_a_role_taken_from_a_single_sign_on_profile_signs_in_with_that_profile(monkeypatch, tmp_path, in_use, signs_in):
    """`aws sso login` reads the single sign-on settings of the profile it is given, and a
    profile that only takes a role has none."""
    aws_files(monkeypatch, tmp_path, SSO_PROFILES)

    said = describe_error(NO_TOKEN, profile=in_use)

    assert f"This AWS profile takes its credentials from the profile {signs_in}, which signs in with" in said
    assert "single sign-on, and that session is missing on this machine or has run out." in said
    assert said.endswith(f"Sign in with `aws sso login --profile {signs_in}`, then try again.")


def test_a_role_named_by_the_environment_signs_in_with_its_source_too(monkeypatch, tmp_path):
    aws_files(monkeypatch, tmp_path, SSO_PROFILES)
    monkeypatch.setenv("AWS_PROFILE", "role")

    said = describe_error(NO_TOKEN)

    assert "This AWS profile takes its credentials from the profile portal, which signs in with" in said
    assert "`aws sso login --profile portal`" in said


@pytest.mark.parametrize("in_use", [
    "portal", "portal-new", "portal-with-a-source",  # a profile that signs in itself
    "round",  # two profiles that name each other
    "role-of-nobody",  # a source that is in no file
    "role-of-keys",  # a source that signs in with nothing
    "keys", "not-in-the-files",
])
def test_any_other_profile_keeps_its_own_name_in_the_sign_in_command(monkeypatch, tmp_path, in_use):
    aws_files(monkeypatch, tmp_path, SSO_PROFILES)

    said = describe_error(NO_TOKEN, profile=in_use)

    assert "This AWS profile signs in with single sign-on, and its session is missing" in said
    assert said.endswith(f"Sign in with `aws sso login --profile {in_use}`, then try again.")


def test_the_profile_in_use_is_never_what_stops_a_message(monkeypatch):
    def unreadable():
        raise OSError("the AWS files cannot be read")

    monkeypatch.setattr(botocore.session, "Session", unreadable)

    assert describe_error(NO_TOKEN).endswith("Sign in with `aws sso login`, then try again.")


@pytest.mark.parametrize("error", [
    TokenRetrievalError(provider="env", error_msg="made up"),  # a token of another kind
    BotoCoreError(),
])
def test_any_other_error_of_the_aws_library_keeps_its_own_words(error):
    assert describe_error(error, "some.model", "us-east-1", "work") == f"AWS client error: {error}"


@pytest.mark.parametrize("profile, named, signs_in", [
    ("portal", "https://made-up.example/start", "portal"),  # the address of the portal, for a profile that holds it
    ("portal-new", "made-up-session", "portal-new"),  # the name of the session, for a profile that points to one
    ("role", "https://made-up.example/start", "portal"),  # a role: the session wanted is the one of its source
    ("role-of-a-role", "https://made-up.example/start", "portal"),
    ("role-of-keys-and-a-portal", "https://other.example/start", "keys-and-a-portal"),
    ("keys-and-a-portal", "made-up-session", "portal-new"),
])
def test_the_aws_library_refuses_a_profile_without_a_session_in_the_words_this_relies_on(
    monkeypatch, tmp_path, profile, named, signs_in,
):
    """The AWS library itself, on made-up profiles: the home folder of the tests holds no session,
    and the library looks for one before it asks anything of anyone."""
    aws_files(monkeypatch, tmp_path, SSO_PROFILES)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    with pytest.raises(SSOTokenLoadError) as raised:
        boto3.Session(profile_name=profile).get_credentials().get_frozen_credentials()

    said = describe_error(raised.value, profile=profile)

    assert said.startswith(f"AWS client error: Error loading SSO Token: Token for {named} does not exist\n")
    assert f"`aws sso login --profile {signs_in}`" in said


def test_doctor_gives_the_sign_in_command_with_the_profile_of_the_client(tmp_path):
    client = a_client_of_work(NO_TOKEN)
    client.check_credentials = lambda: (True, "sso")
    client.list_models = lambda: []

    checks = {check.label: check for check in doctor.run(dict(DEFAULT_CONFIG, profile="work"), tmp_path, client)}

    assert checks["Model answers"].status == doctor.FAIL
    assert "`aws sso login --profile work`" in checks["Model answers"].advice


def test_doctor_names_the_profile_whichever_of_its_requests_finds_the_session_gone(tmp_path):
    """Should the session run out between two requests of the same check-up."""
    ran_out = UnauthorizedSSOTokenError()
    client = a_client_of_work(ANSWER, ran_out, ran_out)
    client.check_credentials = lambda: (True, "sso")
    client.list_models = lambda: []

    checks = {check.label: check for check in doctor.run(dict(DEFAULT_CONFIG, profile="work"), tmp_path, client)}

    assert checks["Model answers"].status == doctor.OK
    for label in ("Streaming", "Tools"):
        assert checks[label].status == doctor.WARN
        assert "`aws sso login --profile work`" in checks[label].advice


def test_print_mode_gives_the_sign_in_command_also_as_json(monkeypatch, tmp_path, capsys, screen):
    """(`screen` puts back the console that print mode replaces with its own.)"""
    monkeypatch.chdir(tmp_path)
    settings = dict(DEFAULT_CONFIG, model_id="test.model", profile="work", memory_enabled=False)

    code = cli.run_print("hello", settings, {}, False, False, as_json=True, client=a_client_of_work(NO_TOKEN))

    report = json.loads(capsys.readouterr().out)
    assert code == 1 and report["ok"] is False
    assert "`aws sso login --profile work`" in report["error"]


def test_a_session_gives_the_sign_in_command_and_takes_the_message_back(tmp_path, screen):
    state = cli.AppState(
        dict(DEFAULT_CONFIG, profile="work", memory_enabled=False), {}, tmp_path, Permissions(mode="deny"),
    )
    state.agent.client = state.client = a_client_of_work(NO_TOKEN)

    assert cli.send("hello", state, cli.PrintEvents()) is None

    assert "Sign in with `aws sso login --profile work`, then try again." in screen.getvalue()
    assert state.agent.messages == []  # nothing was answered: the message can be sent again as it is


def test_a_session_saved_without_its_summary_says_how_to_sign_in(tmp_path, capsys):
    state = cli.AppState(dict(DEFAULT_CONFIG, profile="work"), {}, tmp_path, Permissions(mode="deny"))
    state.agent.client = state.client = a_client_of_work(ANSWER, NO_TOKEN)
    cli.send("hello", state, cli.PrintEvents())
    capsys.readouterr()

    warning = state.save_session(summarize=True)

    assert warning.startswith("Session saved without a summary: AWS client error: Error loading SSO Token")
    assert "`aws sso login --profile work`" in warning


def test_a_compaction_that_fails_for_want_of_a_session_says_how_to_sign_in():
    """Inside a long turn: the summary request is the one that meets the missing session."""
    large = ([tool_use("echo", {"v": "one"})], "tool_use", {"inputTokens": 900, "outputTokens": 5})
    agent = Agent(a_client_of_work(large, NO_TOKEN, ([{"text": "done anyway"}], "end_turn")), SPECS, echo)
    agent.compact_threshold = 500
    seen = []

    class Events(AgentEvents):
        def on_compact(self, tokens_before, done, reason=""):
            seen.append((done, reason))

    assert agent.send("go", events=Events()).text == "done anyway"

    assert seen[0][0] is False and "`aws sso login --profile work`" in seen[0][1]
