"""`terminallm doctor`: check, step by step, that everything needed to work is there.

Each check says what was found and, when something is wrong, what to do about it.
The model checks send three small requests (a few hundred tokens at most).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from botocore.exceptions import BotoCoreError, ClientError

from . import hooks
from .bedrock import BedrockClient, describe_error
from .config import config_file
from .mcp_client import load_server_configs
from .pricing import parse_prices

OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"
PROMPT = [{"role": "user", "content": [{"text": "Reply with the single word OK."}]}]
MAX_TOKENS = 16
# The tool check asks for a real tool call. Models that think before they act
# need room for it, so this request gets a larger limit than the two others.
TOOL_PROMPT = [{"role": "user", "content": [{"text": "Call the ping tool now."}]}]
TOOL_MAX_TOKENS = 300
PING_TOOL = {"toolSpec": {
    "name": "ping",
    "description": "Does nothing. Only here to check that the model can call a tool.",
    "inputSchema": {"json": {"type": "object", "properties": {}, "required": []}},
}}


@dataclass
class Check:
    status: str       # OK, WARN, FAIL or SKIP
    label: str
    detail: str = ""
    advice: str = ""  # what to do, when something is wrong


def run(cfg: dict, workdir: Path, client: BedrockClient) -> Iterator[Check]:
    """Yield the checks one by one, so each can be shown as soon as it is known."""
    yield _settings()
    yield _hooks()
    yield _mcp(workdir)

    ok, message = client.check_credentials()
    if not ok:
        yield Check(FAIL, "AWS credentials", "", message)
        for label in ("Model answers", "Streaming", "Tools", "Model list"):
            yield Check(SKIP, label, "not tried without credentials")
        return
    yield Check(OK, "AWS credentials", message)

    model, region = client.model_id, cfg.get("region") or ""
    profile = client.profile or ""
    where = f"{model} in {region}" if region else model

    answers = _timed(lambda: client.converse(PROMPT, max_tokens=MAX_TOKENS), model, region, profile)
    if answers.status != OK:
        yield Check(FAIL, "Model answers", where, answers.advice)
        yield Check(SKIP, "Streaming", "not tried: the model did not answer")
        yield Check(SKIP, "Tools", "not tried: the model did not answer")
    else:
        yield Check(OK, "Model answers", f"{where}, {answers.detail}")

        streaming = _timed(lambda: client.converse_stream(PROMPT), model, region, profile)
        if streaming.status == OK:
            yield Check(OK, "Streaming", streaming.detail)
        else:
            yield Check(
                WARN, "Streaming", "answers arrive, but not as a stream",
                f"{streaming.advice}\nStreaming needs bedrock:InvokeModelWithResponseStream. "
                "Without it, set \"streaming\": false in the settings file.",
            )

        reply: list = []
        tools = _timed(
            lambda: reply.append(
                client.converse(TOOL_PROMPT, tool_specs=[PING_TOOL], max_tokens=TOOL_MAX_TOKENS)
            ),
            model, region, profile,
        )
        if tools.status == OK and any("toolUse" in block for block in reply[0].content):
            yield Check(OK, "Tools", "the model called a tool when asked")
        elif tools.status == OK:
            yield Check(
                WARN, "Tools", "the model accepts tools but did not call one when asked",
                "Some models take tool definitions and never use them: they describe what they "
                "would do instead of doing it.\nRun the check again to be sure. If it stays, this "
                "model can only chat (--no-tools); to let TerminaLLM work on files, pick another "
                "one with /model <id>.",
            )
        else:
            yield Check(
                WARN, "Tools", "the model refused a request that offers a tool",
                f"{tools.advice}\nWith this model TerminaLLM can only chat (--no-tools). "
                "To let it work on files, pick a model that supports tools with /model <id>.",
            )

    try:
        count = len(client.list_models())
    except (ClientError, BotoCoreError):
        # Many identities may invoke a model without being allowed to list them: not a problem.
        yield Check(SKIP, "Model list", "not open to your identity; optional, only /models needs it")
    else:
        yield Check(OK, "Model list", f"{count} models and inference profiles visible")


def _timed(call, model: str, region: str, profile: str = "") -> Check:
    start = time.monotonic()
    try:
        call()
    except (ClientError, BotoCoreError) as e:
        return Check(FAIL, "", "", describe_error(e, model, region, profile))
    return Check(OK, "", f"{time.monotonic() - start:.1f} s")


def _settings() -> Check:
    path = config_file()
    if not path.exists():
        return Check(OK, "Settings", f"no settings file yet, defaults in use ({path})")
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError, RecursionError) as e:  # not JSON, or not UTF-8 text
        return Check(
            WARN, "Settings", f"{path} cannot be read, defaults in use",
            f"{e}\nFix the file, or remove it and run /setup.",
        )
    if not isinstance(stored, dict):
        return Check(WARN, "Settings", f"{path} is not a JSON object, defaults in use",
                     "Fix the file, or remove it and run /setup.")
    _, price_problems = parse_prices(stored.get("prices"))
    if price_problems:
        return Check(WARN, "Settings", str(path), "\n".join(f"{p}: not used." for p in price_problems))
    return Check(OK, "Settings", str(path))


def _hooks() -> Check:
    try:
        found = hooks.load_hooks()
    except hooks.HookConfigError as e:
        return Check(FAIL, "Hooks", "", f"{e}\nTerminaLLM does not start until the file is fixed or removed.")
    return Check(OK, "Hooks", f"{len(found)} declared" if found else "none declared")


def _mcp(workdir: Path) -> Check:
    servers, problems = load_server_configs(workdir)
    detail = f"{len(servers)} declared (not started by this check)" if servers else "none declared"
    if problems:
        return Check(WARN, "MCP servers", detail, "\n".join(problems))
    return Check(OK, "MCP servers", detail)


def failed(checks: list[Check]) -> bool:
    return any(c.status == FAIL for c in checks)
