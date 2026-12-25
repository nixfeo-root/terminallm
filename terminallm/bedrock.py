"""Amazon Bedrock client built on the Converse API (streaming and tool use).

Nothing here is specific to one model: any Bedrock model that supports
Converse works, and tool use works with any model that supports it.
"""

from __future__ import annotations

import json
import os
import re
import shlex
from dataclasses import dataclass, field
from typing import Callable, Optional

import boto3
import botocore.session
from botocore.config import Config
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    MissingDependencyException,
    NoCredentialsError,
    ProfileNotFound,
    SSOTokenLoadError,
    TokenRetrievalError,
    UnauthorizedSSOTokenError,
)

from .config import DEFAULT_MODEL, DEFAULT_REGION

CREDENTIALS_HELP = (
    "No AWS credentials found. TerminaLLM uses the standard AWS credential chain:\n"
    "  - AWS IAM Identity Center:  aws configure sso   then   aws sso login\n"
    "  - a named profile:          terminallm --profile <name>   (or AWS_PROFILE)\n"
    "  - environment variables:    AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_SESSION_TOKEN\n"
    "  - a Bedrock API key:        AWS_BEARER_TOKEN_BEDROCK"
)

# What a profile is, for whoever gave the name of an IAM user where a profile was asked for.
PROFILE_IS_A_NAME = "A profile is a name in the AWS files of this machine, not the name of an IAM user."

# AWS's words when it refuses model calls to an account itself, whatever the identity.
# The first sentence comes as "Error 002: Access to Bedrock models is not allowed for this
# account" and closes every model to the account, in every region and for every identity.
EVERY_MODEL_REFUSED = "access to bedrock models is not allowed for this account"
# Other answers of the same kind say less: a sentence that ends the same way about something
# else (the models of one provider), and "Operation not allowed" as the whole message, which
# AWS documents for a security restriction on an account. Another model may still answer.
ACCOUNT_REFUSED = "not allowed for this account"
OPERATION_NOT_ALLOWED = "operation not allowed"
# And when it does not offer one model to an account: no permission of the identity changes it.
MODEL_NOT_FOR_THIS_ACCOUNT = "not available for this account"

# A machine set up for a large organization can hold hundreds of profiles: the first ones are
# named, the others counted.
MAX_PROFILES_SHOWN = 20


def profile_names() -> list[str]:
    """The names of the profiles in the AWS files of this machine, as the AWS library reads
    them. Names only: nothing else of those files is looked at here. Empty when they cannot
    be read."""
    try:
        return sorted(botocore.session.Session().available_profiles)
    except Exception:  # noqa: BLE001 - a file that cannot be read must not hide what was being said
        return []


def profiles_found() -> str:
    """One sentence naming the profiles of this machine, or nothing when there is none."""
    names = profile_names()
    if not names:
        return ""
    shown = ", ".join(names[:MAX_PROFILES_SHOWN])
    more = len(names) - MAX_PROFILES_SHOWN
    if more > 0:
        shown += f", and {more} more (`aws configure list-profiles` lists them all)"
    return f"Profiles found here: {shown}."


@dataclass
class ModelResponse:
    content: list[dict]
    stop_reason: str = ""
    usage: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "".join(b["text"] for b in self.content if "text" in b)


def rejects_cache_point(exc: ClientError) -> bool:
    """True when Bedrock refused a request because of its cachePoint blocks.

    Three answers have been seen: a ValidationException that names the cachePoint
    field; for models that take a cache point in the system prompt but not in the
    tool list, a ValidationException about a malformed `toolConfig/tools` entry;
    and, for other model families, an AccessDeniedException saying the request
    "did not allow prompt caching"."""
    err = exc.response.get("Error", {})
    code, message = err.get("Code"), err.get("Message", "").lower()
    if code == "ValidationException":
        return "cachepoint" in message or "#/toolconfig/tools" in message
    return code == "AccessDeniedException" and "prompt caching" in message


_THINKING_BLOCK = re.compile(r"\s*<thinking>.*?</thinking>", re.DOTALL)
_THINKING_OPEN = "<thinking>"


def visible_text(text: str, streaming: bool = False) -> str:
    """The text to show for one model answer: without the `<thinking>…</thinking>`
    blocks some models (Amazon Nova) write at the start of their answers.

    Only blocks at the very start are removed, so the tag stays visible when it is
    part of the answer itself (in code, in a quoted example). The conversation
    history keeps what the model wrote. With `streaming`, a block still being
    written is hidden too."""
    rest, found = text, False
    while (match := _THINKING_BLOCK.match(rest)):
        rest, found = rest[match.end():], True
    if streaming:
        start = rest.lstrip()
        if start and (start.startswith(_THINKING_OPEN) or _THINKING_OPEN.startswith(start)):
            return ""
    return rest.lstrip() if found else text


def clean_content(content: list[dict]) -> list[dict]:
    """Drop empty text blocks: Bedrock rejects them when sent back."""
    return [b for b in content if not ("text" in b and not str(b["text"]).strip())]


class BedrockClient:
    def __init__(self, cfg: dict, client=None, control_client=None):
        self.model_id = cfg.get("model_id") or DEFAULT_MODEL
        self.region = cfg.get("region") or None
        self.profile = cfg.get("profile") or None
        self.max_tokens = int(cfg.get("max_tokens") or 4096)
        self.prompt_caching = bool(cfg.get("prompt_caching", False))
        # Some models take a cache point after the system prompt but not after the
        # tool list: the second one is dropped first when a request is refused.
        self.cache_tools = self.prompt_caching
        self.notices: list[str] = []  # things the user should be told; the CLI shows and empties it
        self._client = client
        self._control = control_client
        self._session: Optional[boto3.Session] = None

    # ── Session / credentials ────────────────────────────────────────────────

    def _get_session(self) -> boto3.Session:
        if self._session is None:
            self._session = boto3.Session(profile_name=self.profile, region_name=self.region)
        return self._session

    def _get_client(self):
        if self._client is None:
            session = self._get_session()
            self._client = session.client(
                "bedrock-runtime",
                region_name=self.region or session.region_name or DEFAULT_REGION,
                config=Config(
                    retries={"max_attempts": 4, "mode": "adaptive"},
                    read_timeout=300,
                ),
            )
        return self._client

    def check_credentials(self) -> tuple[bool, str]:
        """Free local check (no model call). Returns (ok, message)."""
        if os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
            return True, "Bedrock API key"
        try:
            creds = self._get_session().get_credentials()
        except (ProfileNotFound, MissingDependencyException) as e:
            return False, describe_error(e)
        except BotoCoreError as e:
            return False, str(e)
        if creds is None:
            return False, CREDENTIALS_HELP
        return True, getattr(creds, "method", "") or "credentials found"

    # ── Requests ─────────────────────────────────────────────────────────────

    def build_request(
        self,
        messages: list[dict],
        system: str = "",
        tool_specs: Optional[list[dict]] = None,
        max_tokens: Optional[int] = None,
    ) -> dict:
        req: dict = {
            "modelId": self.model_id,
            "messages": messages,
            "inferenceConfig": {"maxTokens": max_tokens or self.max_tokens},
        }
        cache_point = [{"cachePoint": {"type": "default"}}]
        if system:
            req["system"] = [{"text": system}] + (cache_point if self.prompt_caching else [])
        if tool_specs:
            after_tools = cache_point if self.prompt_caching and self.cache_tools else []
            req["toolConfig"] = {"tools": list(tool_specs) + after_tools}
        return req

    def _call(
        self,
        operation: str,
        messages: list[dict],
        system: str,
        tool_specs: Optional[list[dict]],
        max_tokens: Optional[int] = None,
    ) -> dict:
        """Call Converse or ConverseStream. A model that does not take the cache
        points rejects the whole request. It is sent again, first without the cache
        point after the tool list (some models only take the one after the system
        prompt), then without any, and the choice is kept for the session."""
        method = getattr(self._get_client(), operation)
        while True:
            try:
                return method(**self.build_request(messages, system, tool_specs, max_tokens))
            except ClientError as e:
                if not (self.prompt_caching and rejects_cache_point(e)):
                    raise
                whole_feature = e.response.get("Error", {}).get("Code") == "AccessDeniedException"
            if self.cache_tools and tool_specs and system and not whole_feature:
                self.cache_tools = False
                continue
            self.prompt_caching = False
            self.notices.append(
                f"'{self.model_id}' does not accept explicit cache points: prompt_caching is off "
                "for this session. Set \"prompt_caching\": false in the configuration to stop trying."
            )

    def converse(
        self,
        messages: list[dict],
        system: str = "",
        tool_specs: Optional[list[dict]] = None,
        max_tokens: Optional[int] = None,
    ) -> ModelResponse:
        resp = self._call("converse", messages, system, tool_specs, max_tokens)
        content = resp.get("output", {}).get("message", {}).get("content", [])
        return ModelResponse(
            content=clean_content(content),
            stop_reason=resp.get("stopReason", ""),
            usage=resp.get("usage", {}) or {},
        )

    def converse_stream(
        self,
        messages: list[dict],
        system: str = "",
        tool_specs: Optional[list[dict]] = None,
        on_text: Optional[Callable[[str], None]] = None,
    ) -> ModelResponse:
        """Stream a response, calling on_text for each text chunk, and return
        the fully assembled message (text, tool use and reasoning blocks)."""
        resp = self._call("converse_stream", messages, system, tool_specs)
        blocks: dict[int, dict] = {}
        stop_reason = ""
        usage: dict = {}

        for event in resp.get("stream") or []:
            if "contentBlockStart" in event:
                ev = event["contentBlockStart"]
                tool = ev.get("start", {}).get("toolUse")
                if tool:
                    blocks[ev.get("contentBlockIndex", 0)] = {
                        "kind": "tool",
                        "id": tool.get("toolUseId", ""),
                        "name": tool.get("name", ""),
                        "json": "",
                    }
            elif "contentBlockDelta" in event:
                ev = event["contentBlockDelta"]
                idx = ev.get("contentBlockIndex", 0)
                delta = ev.get("delta", {})
                if "text" in delta:
                    b = blocks.setdefault(idx, {"kind": "text", "text": ""})
                    b["text"] = b.get("text", "") + delta["text"]
                    if on_text and delta["text"]:
                        on_text(delta["text"])
                elif "toolUse" in delta:
                    b = blocks.setdefault(idx, {"kind": "tool", "id": "", "name": "", "json": ""})
                    b["json"] += delta["toolUse"].get("input", "") or ""
                elif "reasoningContent" in delta:
                    r = delta["reasoningContent"]
                    b = blocks.setdefault(
                        idx, {"kind": "reasoning", "text": "", "signature": "", "redacted": b""}
                    )
                    b["text"] += r.get("text", "") or ""
                    b["signature"] += r.get("signature", "") or ""
                    b["redacted"] += r.get("redactedContent", b"") or b""
            elif "messageStop" in event:
                stop_reason = event["messageStop"].get("stopReason", "")
            elif "metadata" in event:
                usage = event["metadata"].get("usage", {}) or {}

        content = [self._finish_block(blocks[i]) for i in sorted(blocks)]
        return ModelResponse(
            content=clean_content([b for b in content if b is not None]),
            stop_reason=stop_reason,
            usage=usage,
        )

    @staticmethod
    def _finish_block(b: dict) -> Optional[dict]:
        if b["kind"] == "text":
            return {"text": b["text"]}
        if b["kind"] == "tool":
            try:
                parsed = json.loads(b["json"]) if b["json"].strip() else {}
            except json.JSONDecodeError:
                parsed = {}  # truncated input (e.g. max_tokens): the tool reports the error
            if not isinstance(parsed, dict):
                parsed = {}
            return {"toolUse": {"toolUseId": b["id"], "name": b["name"], "input": parsed}}
        if b["kind"] == "reasoning":
            if b["redacted"]:
                return {"reasoningContent": {"redactedContent": b["redacted"]}}
            if not b["text"] and not b["signature"]:
                return None
            reasoning: dict = {"text": b["text"]}
            if b["signature"]:
                reasoning["signature"] = b["signature"]
            return {"reasoningContent": {"reasoningText": reasoning}}
        return None

    def complete_text(self, prompt: str, max_tokens: int = 1500, system: str = "") -> str:
        """One-shot text completion without tools (session summaries). The limit
        leaves room for models that think before they answer: with a small one,
        the answer can be cut short or missing."""
        resp = self.converse(
            [{"role": "user", "content": [{"text": prompt}]}], system=system, max_tokens=max_tokens
        )
        return visible_text(resp.text).strip()

    # ── Model discovery (control plane; needs bedrock:List* permissions) ─────

    def list_models(self) -> list[dict]:
        """Text models and inference profiles visible in this region, as
        {"id", "name", "provider", "kind"} sorted by id."""
        if self._control is None:
            session = self._get_session()
            self._control = session.client(
                "bedrock", region_name=self.region or session.region_name or DEFAULT_REGION
            )
        out: list[dict] = []
        models = self._control.list_foundation_models(byOutputModality="TEXT")
        for m in models.get("modelSummaries", []):
            if m.get("modelLifecycle", {}).get("status", "ACTIVE") != "ACTIVE":
                continue
            kind = "on-demand" if "ON_DEMAND" in m.get("inferenceTypesSupported", []) else "profile only"
            out.append({"id": m["modelId"], "name": m.get("modelName", ""),
                        "provider": m.get("providerName", ""), "kind": kind})
        token = None
        while True:
            kwargs = {"nextToken": token} if token else {}
            page = self._control.list_inference_profiles(**kwargs)
            for p in page.get("inferenceProfileSummaries", []):
                if p.get("status", "ACTIVE") == "ACTIVE":
                    out.append({"id": p["inferenceProfileId"], "name": p.get("inferenceProfileName", ""),
                                "provider": "", "kind": "inference profile"})
            token = page.get("nextToken")
            if not token:
                break
        return sorted(out, key=lambda m: m["id"])


# ── Error messages ───────────────────────────────────────────────────────────

# On Windows a command is read by cmd.exe or by PowerShell, sometimes by the bash that comes
# with Git, and `aws` itself may be a batch file that cmd.exe reads once more. Each pattern
# lists the signs taken to mean themselves to all of them. As it is: a word of letters and
# digits of any alphabet, underscores and a few marks, when it does not begin with one of
# those marks (a first "@" or "-" means something else to PowerShell). Between double quotes:
# the same signs in any place, a space and a comma. The tests hand such words to cmd.exe and
# to both PowerShells, on Windows only; no test runs that bash. A word with any other sign
# gets no spelling at all: some of those signs are acted on even between double quotes
# (" % $ ` ! ^, and three typographic quotation marks that PowerShell takes for a double
# quote), bash reads a backslash and may take a slash for a path of its own, and a list of
# the signs to refuse can only hold the ones somebody thought of.
_PLAIN_ON_WINDOWS = re.compile(r"\w[\w@+=:.-]*")
_QUOTED_ON_WINDOWS = re.compile(r"[\w @+=:.,-]+")


def _for_a_shell(word: str, windows: bool = os.name == "nt") -> str:
    """`word` as it has to be typed in a command: as it is, or between quotes when a shell of
    this system would otherwise split or change it. Empty when no spelling is known to be
    safe: on Windows, for a word with any sign but the few that cmd.exe and PowerShell both
    leave alone between double quotes."""
    if not windows:
        return shlex.quote(word)
    if _PLAIN_ON_WINDOWS.fullmatch(word):
        return word
    return f'"{word}"' if _QUOTED_ON_WINDOWS.fullmatch(word) else ""


def _profile_not_found(exc: ProfileNotFound) -> str:
    """Which profile is missing, which ones exist, and how to make it."""
    missing = str(exc.kwargs.get("profile") or "")
    name = (_for_a_shell(missing) if missing else "") or "<name>"
    return (
        f"{exc}.\n{PROFILE_IS_A_NAME} {profiles_found() or 'No profile was found here.'}"
        f"\nCreate it with `aws configure --profile {name}` (access keys) or "
        f"`aws configure sso --profile {name}` (single sign-on), "
        "or pick an existing one with --profile or /setup."
    )


def _component_missing(exc: MissingDependencyException) -> str:
    """The AWS library asks for one more package: say how to add it to this copy."""
    from .update import how_to_add  # here, not at the top: `update` is only needed for this sentence

    because = (
        "This AWS profile signs in with `aws login`, and the AWS library needs one more component for that"
        if "login" in str(exc).lower() else "The AWS library needs one more component for this"
    )
    command, in_its_environment = how_to_add("botocore[crt]")
    where = ", in the Python environment that runs TerminaLLM," if in_its_environment else ""
    return (
        f"{because} (botocore[crt]). Add it{where} with:\n  {command}\n"
        "then start TerminaLLM again. Or pick another profile with --profile or /setup."
    )


def _needs_a_sign_in(exc: BaseException) -> bool:
    """The AWS library's three ways of saying that a single sign-on profile has no session it
    can use: none on this machine, one that ran out, one that could not be renewed."""
    return isinstance(exc, (SSOTokenLoadError, UnauthorizedSSOTokenError)) or (
        isinstance(exc, TokenRetrievalError) and exc.kwargs.get("provider") == "sso"
    )


def _profile_in_use(given: str) -> str:
    """The profile the AWS library works with: the one TerminaLLM was given, else the one the
    environment names, else the one called default. Empty when that cannot be told."""
    if given:
        return given
    try:
        return botocore.session.Session().profile or "default"
    except Exception:  # noqa: BLE001 - a name for a message: never what stops the message
        return ""


def _profile_that_signs_in(name: str) -> str:
    """The profile whose single sign-on session is the one in question: `name` itself, or the
    profile it takes a role from (`role_arn` with `source_profile`), however many steps away.
    `name` when that cannot be told. Only the name of a profile comes out of the AWS files."""
    try:
        profiles = botocore.session.Session().full_config.get("profiles", {})
        current, seen = name, set()
        while current and current not in seen:
            seen.add(current)
            settings = profiles.get(current) or {}
            # As a source, a profile that holds access keys gives its own credentials: the AWS
            # library does not take the role it names. Whether keys are there is all that is asked.
            keys = current != name and ("aws_access_key_id" in settings or "aws_secret_access_key" in settings)
            if "role_arn" in settings and settings.get("source_profile") and not keys:
                current = settings["source_profile"]
            elif "sso_session" in settings or "sso_start_url" in settings:
                return current
            else:
                break
    except Exception:  # noqa: BLE001 - a name for a message: never what stops the message
        pass
    return name


def _sign_in_needed(exc: BaseException, profile: str) -> str:
    """The library's own words, then the command that opens a session: for the profile in use,
    or for the one it takes its credentials from. The command names the profile, since the
    terminal it is typed in may have another one in its environment."""
    in_use = _profile_in_use(profile)
    signs_in = _profile_that_signs_in(in_use)
    name = (_for_a_shell(signs_in) or "<name>") if signs_in else ""
    command = "aws sso login" + (f" --profile {name}" if name else "")
    whose = (
        f"This AWS profile takes its credentials from the profile {signs_in}, which signs in with "
        "single sign-on, and that session" if signs_in != in_use
        else "This AWS profile signs in with single sign-on, and its session"
    )
    return (
        f"AWS client error: {exc}\n"
        f"{whose} is missing on this machine or has run out. Sign in with `{command}`, then try again."
    )


def _account_refusal(message: str) -> str:
    """What AWS's words say of a refusal that is about the account: "all" when every model is
    closed to it, "some" for the other answers of that kind, "" for anything else."""
    words = message.strip().rstrip(".").lower()
    if EVERY_MODEL_REFUSED in words:
        return "all"
    return "some" if ACCOUNT_REFUSED in words or words == OPERATION_NOT_ALLOWED else ""


def describe_error(exc: BaseException, model_id: str = "", region: str = "", profile: str = "") -> str:
    """Turn a boto exception into a short, actionable message. `profile` is the AWS profile the
    client was given, if any: some advice names it."""
    if isinstance(exc, NoCredentialsError):
        return CREDENTIALS_HELP
    if isinstance(exc, ProfileNotFound):
        return _profile_not_found(exc)
    if isinstance(exc, MissingDependencyException) and "botocore[crt]" in str(exc):
        return _component_missing(exc)
    if _needs_a_sign_in(exc):
        return _sign_in_needed(exc, profile)
    if isinstance(exc, ClientError):
        err = exc.response.get("Error", {})
        code, msg = err.get("Code", "Unknown"), err.get("Message", "")
        if code in ("ThrottlingException", "TooManyRequestsException", "ServiceQuotaExceededException"):
            return f"Throttled by Bedrock ({code}). Wait a few seconds and retry. {msg}"
        if code == "AccessDeniedException" and "bedrock:List" in msg:
            return (
                "Your AWS identity is not allowed to list models (bedrock:ListFoundationModels / "
                "bedrock:ListInferenceProfiles). You can still set one directly with /model <id>."
            )
        if code == "AccessDeniedException" and "bedrock:CallWithBearerToken" in msg:
            by_policy = "service control policy" in msg
            return (
                f"Access denied: {msg}\n"
                "The Bedrock API key was recognised, but this identity is not allowed to use API keys "
                "(bedrock:CallWithBearerToken)"
                + (", because a service control policy of the AWS organization forbids it" if by_policy else "")
                + ".\nEither ask the administrator of the AWS account"
                + (" or organization" if by_policy else "")
                + " to allow it, or use other AWS credentials: unset AWS_BEARER_TOKEN_BEDROCK, then "
                "aws sso login, a profile (--profile) or access keys."
            )
        if code == "AccessDeniedException" and "service control policy" in msg:
            return (
                f"Access denied: {msg}\nA service control policy of the AWS organization forbids this call. "
                "Changing your own permissions will not help: ask the administrator of the organization, "
                "or use an account, region or model that the policy allows."
            )
        if code == "AccessDeniedException" and MODEL_NOT_FOR_THIS_ACCOUNT in msg.lower():
            return (
                f"Access denied: {msg}\n"
                f"AWS does not offer '{model_id}' to this AWS account. It is a restriction on the account: "
                "IAM permissions and the model access settings do not change it.\n"
                "Pick another model with /model <id>, or ask AWS for access to this one "
                "(your AWS account team, or the AWS Sales contact form)."
            )
        if code == "AccessDeniedException":
            return (
                f"Access denied: {msg}\nCheck that your identity can call "
                f"bedrock:InvokeModel / InvokeModelWithResponseStream on '{model_id}' "
                "and that model access is enabled in this account and region."
            )
        if code == "ResourceNotFoundException":
            return (
                f"Model '{model_id}' was not found in region '{region}'. "
                "Use /model <id> or /setup to change it."
            )
        if code == "ValidationException" and "model identifier" in msg.lower():
            return f"'{model_id}' is not a valid model ID in region '{region}'. Use /model <id> or --model."
        if code == "ValidationException" and "image" in msg.lower() and "support" in msg.lower():
            return (
                f"'{model_id}' does not accept images. Send the message without the image, "
                "or switch to a model with vision using /model <id>."
            )
        refused = _account_refusal(msg) if code == "ValidationException" else ""
        if refused == "all":
            return (
                f"Bedrock refused the request: {msg}\n"
                "AWS refuses model calls for this whole AWS account, whatever the identity, the model "
                "or the region: nothing in TerminaLLM or in IAM changes it.\n"
                "Only AWS lifts it: open a case with AWS Support (Account and billing > Account Activation > "
                "Bedrock Allowlisting). To go on meanwhile, try credentials of another AWS account (--profile)."
            )
        if refused:
            return (
                f"Bedrock refused the request: {msg}\n"
                "AWS gives this answer for a restriction on the AWS account itself, not on your identity: "
                "its advice for such a restriction is to contact AWS Support.\n"
                "To see whether every model is refused, try another one with /model <id>. "
                "To go on meanwhile, try credentials of another AWS account (--profile)."
            )
        if code == "ValidationException":
            return (
                f"Bedrock rejected the request: {msg}\n"
                "If the conversation is too long, try /compact; /clear resets it. If the model "
                "does not support tools, try /tools off."
            )
        if code in ("ExpiredTokenException", "ExpiredToken", "UnrecognizedClientException"):
            return f"AWS credentials are expired or invalid ({code}). Refresh them (e.g. aws sso login)."
        if code == "ModelTimeoutException":
            return f"The model timed out. {msg}"
        return f"AWS error ({code}): {msg}"
    if isinstance(exc, BotoCoreError):
        return f"AWS client error: {exc}"
    return f"Unexpected error: {exc}"
