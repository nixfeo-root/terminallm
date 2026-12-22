"""`terminallm doctor`: each check, and what it says when something is wrong."""
import json

import pytest
from botocore.exceptions import ClientError

from terminallm import cli, doctor
from terminallm.bedrock import BedrockClient
from terminallm.config import DEFAULT_CONFIG, config_dir

from .conftest import FakeRuntime

OK_REPLY = ([{"text": "OK"}], "end_turn")
TOOL_REPLY = ([{"toolUse": {"toolUseId": "t1", "name": "ping", "input": {}}}], "tool_use")


def aws_error(code: str, message: str = "nope") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": message}}, "Converse")


class Control:
    def __init__(self, error=None):
        self.error = error

    def list_foundation_models(self, **_):
        if self.error:
            raise self.error
        return {"modelSummaries": [{"modelId": "a.model", "inferenceTypesSupported": ["ON_DEMAND"]}]}

    def list_inference_profiles(self, **_):
        return {"inferenceProfileSummaries": [{"inferenceProfileId": "us.a.model"}]}


def client_with(script, control=None):
    runtime = FakeRuntime(script)
    client = BedrockClient({"model_id": "test.model"}, client=runtime, control_client=control or Control())
    client.check_credentials = lambda: (True, "test credentials")
    return client, runtime


def checks_for(script, tmp_path, control=None) -> tuple[dict, FakeRuntime]:
    client, runtime = client_with(script, control)
    cfg = dict(DEFAULT_CONFIG, model_id="test.model", region="us-east-1")
    found = list(doctor.run(cfg, tmp_path, client))
    return {c.label: c for c in found}, runtime


def test_everything_fine(tmp_path):
    checks, runtime = checks_for([OK_REPLY, OK_REPLY, TOOL_REPLY], tmp_path)

    assert [c.status for c in checks.values()] == [doctor.OK] * 8
    assert list(checks) == [
        "Settings", "Hooks", "MCP servers", "AWS credentials",
        "Model answers", "Streaming", "Tools", "Model list",
    ]
    assert "test.model in us-east-1" in checks["Model answers"].detail
    assert "2 models" in checks["Model list"].detail
    # Three small requests; only the last one offers a tool.
    assert len(runtime.requests) == 3
    assert runtime.requests[0]["inferenceConfig"]["maxTokens"] == doctor.MAX_TOKENS
    assert ["toolConfig" in r for r in runtime.requests] == [False, False, True]
    assert runtime.requests[2]["inferenceConfig"]["maxTokens"] == doctor.TOOL_MAX_TOKENS
    assert "called a tool" in checks["Tools"].detail


def test_a_model_that_takes_tools_but_never_calls_one_is_a_warning(tmp_path):
    described = ([{"text": "Sure, I will call the ping tool."}], "end_turn")
    checks, _ = checks_for([OK_REPLY, OK_REPLY, described], tmp_path)

    assert checks["Tools"].status == doctor.WARN
    assert "did not call one" in checks["Tools"].detail
    assert "--no-tools" in checks["Tools"].advice
    assert not doctor.failed(list(checks.values()))


def test_no_credentials_stops_before_any_model_call(tmp_path):
    client, runtime = client_with([])
    client.check_credentials = lambda: (False, "No AWS credentials found.")
    checks = {c.label: c for c in doctor.run(dict(DEFAULT_CONFIG), tmp_path, client)}

    assert checks["AWS credentials"].status == doctor.FAIL
    assert "No AWS credentials" in checks["AWS credentials"].advice
    assert [checks[k].status for k in ("Model answers", "Streaming", "Tools", "Model list")] == [doctor.SKIP] * 4
    assert runtime.requests == []
    assert doctor.failed(list(checks.values()))


def test_model_access_denied_is_explained_and_the_rest_is_skipped(tmp_path):
    checks, runtime = checks_for([aws_error("AccessDeniedException", "not authorized")], tmp_path)

    assert checks["Model answers"].status == doctor.FAIL
    assert "model access is enabled" in checks["Model answers"].advice
    assert checks["Streaming"].status == checks["Tools"].status == doctor.SKIP
    assert len(runtime.requests) == 1
    assert checks["Model list"].status == doctor.OK  # still tried: it is a separate permission


def test_streaming_and_tools_refusals_are_warnings_with_a_way_out(tmp_path):
    script = [OK_REPLY, aws_error("AccessDeniedException"), aws_error("ValidationException", "no tools")]
    checks, _ = checks_for(script, tmp_path)

    assert checks["Streaming"].status == doctor.WARN
    assert '"streaming": false' in checks["Streaming"].advice
    assert checks["Tools"].status == doctor.WARN
    assert "--no-tools" in checks["Tools"].advice
    assert not doctor.failed(list(checks.values()))


def test_model_list_not_allowed_is_not_a_problem(tmp_path):
    denied = aws_error("AccessDeniedException", "not authorized to perform: bedrock:ListFoundationModels")
    checks, _ = checks_for([OK_REPLY, OK_REPLY, TOOL_REPLY], tmp_path, Control(denied))

    assert checks["Model list"].status == doctor.SKIP
    assert "/models" in checks["Model list"].detail
    assert not doctor.failed(list(checks.values()))


def test_broken_settings_hooks_and_mcp_files_are_reported(tmp_path):
    home = config_dir()
    home.mkdir(parents=True)
    (home / "config.json").write_text("{not json")
    (home / "hooks.json").write_text(json.dumps({"surprise": []}))
    (home / "mcp.json").write_text(json.dumps({"mcpServers": {"bad": {}}}))

    checks, _ = checks_for([OK_REPLY, OK_REPLY, TOOL_REPLY], tmp_path)

    assert checks["Settings"].status == doctor.WARN and "defaults in use" in checks["Settings"].detail
    assert checks["Hooks"].status == doctor.FAIL
    assert checks["MCP servers"].status == doctor.WARN and "bad" in checks["MCP servers"].advice
    assert doctor.failed(list(checks.values()))


def test_a_settings_file_that_is_not_utf8_is_reported_not_raised(tmp_path):
    home = config_dir()
    home.mkdir(parents=True)
    (home / "config.json").write_bytes(b"\xff\xfe" + '{"model_id": "m"}'.encode("utf-16-le"))  # saved as UTF-16

    checks, _ = checks_for([OK_REPLY, OK_REPLY, TOOL_REPLY], tmp_path)

    assert checks["Settings"].status == doctor.WARN and "cannot be read, defaults in use" in checks["Settings"].detail


@pytest.mark.parametrize("script, code, summary", [
    ([OK_REPLY, OK_REPLY, TOOL_REPLY], 0, "Everything is ready."),
    ([aws_error("ResourceNotFoundException")], 1, "1 problem to fix"),
])
def test_run_doctor_prints_each_check_and_returns_the_exit_code(tmp_path, capsys, script, code, summary):
    client, _ = client_with(script)
    cfg = dict(DEFAULT_CONFIG, model_id="test.model", region="us-east-1")

    assert cli.run_doctor(cfg, tmp_path, client) == code

    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert "AWS credentials" in out and "Model answers" in out and summary in out


def test_doctor_is_a_command_line_word():
    assert cli.parse_args(["doctor"]).command == "doctor"
    assert cli.parse_args([]).command is None
    assert cli.parse_args(["-p", "hello"]).command is None


SCP = "with an explicit deny in a service control policy: arn:aws:organizations::1:policy/o-x/p-y"


def test_api_key_forbidden_by_the_organization_is_explained_as_such(tmp_path):
    message = f"User: x is not authorized to perform: bedrock:CallWithBearerToken on resource: * {SCP}"
    checks, _ = checks_for([aws_error("AccessDeniedException", message)], tmp_path)

    advice = checks["Model answers"].advice
    assert "not allowed to use API keys" in advice and "service control policy of the AWS organization" in advice
    assert "unset AWS_BEARER_TOKEN_BEDROCK" in advice
    assert "model access is enabled" not in advice  # the usual advice would send the user the wrong way


def test_api_key_refused_without_an_organization_policy(tmp_path):
    message = "User: x is not authorized to perform: bedrock:CallWithBearerToken on resource: *"
    checks, _ = checks_for([aws_error("AccessDeniedException", message)], tmp_path)
    advice = checks["Model answers"].advice
    assert "not allowed to use API keys" in advice and "organization" not in advice


def test_other_call_forbidden_by_the_organization_points_to_its_administrator(tmp_path):
    message = f"User: x is not authorized to perform: bedrock:InvokeModel on resource: y {SCP}"
    checks, _ = checks_for([aws_error("AccessDeniedException", message)], tmp_path)
    advice = checks["Model answers"].advice
    assert "administrator of the organization" in advice and "Changing your own permissions will not help" in advice
