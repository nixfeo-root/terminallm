"""The agent loop: send the conversation, run requested tools, repeat.

The conversation is kept as native Converse messages, so tool calls and their
results stay in context from one user message to the next.

Invariant: whenever send() returns or raises, `messages` is a valid Converse
history (every toolUse has its toolResult). It may end with a user message
(after an interruption or the turn limit); the next send() merges into it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, Optional

from .bedrock import BedrockClient

EMPTY_RESPONSE = "(empty response)"
INTERRUPTED = "Interrupted by the user before this tool ran."
# Cached prompt tokens are reported apart from inputTokens by Bedrock.
USAGE_KEYS = ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheWriteInputTokens")

Dispatch = Callable[[str, dict], "tuple[str, bool]"]


class AgentEvents:
    """Override what you need; every hook is optional."""

    def on_stream_start(self) -> None: ...
    def on_text(self, chunk: str) -> None: ...
    def on_stream_end(self) -> None: ...
    def on_tool_call(self, name: str, tool_input: dict) -> None: ...
    def on_tool_result(self, name: str, result: str, is_error: bool) -> None: ...


@dataclass
class TurnResult:
    text: str = ""
    stop_reason: str = ""
    usage: dict = field(default_factory=lambda: {"inputTokens": 0, "outputTokens": 0})
    model_calls: int = 0
    hit_turn_limit: bool = False


class Agent:
    def __init__(
        self,
        client: BedrockClient,
        tool_specs: Optional[list[dict]] = None,
        dispatch: Optional[Dispatch] = None,
        max_turns: int = 50,
        streaming: bool = True,
    ):
        self.client = client
        self.tool_specs = tool_specs
        self.dispatch = dispatch
        self.max_turns = max(1, int(max_turns))
        self.streaming = streaming
        self.messages: list[dict] = []
        self.total_usage = {"inputTokens": 0, "outputTokens": 0}

    def clear(self) -> None:
        self.messages.clear()

    # ── One user message → final answer ──────────────────────────────────────

    def send(
        self,
        user_text: str,
        system: str = "",
        events: Optional[AgentEvents] = None,
        use_tools: bool = True,
    ) -> TurnResult:
        events = events or AgentEvents()
        tools_on = bool(use_tools and self.tool_specs and self.dispatch)
        restore = self._append_user(user_text)
        result = TurnResult()
        try:
            self._loop(system, events, tools_on, result)
        except BaseException:
            # Nothing came back from the model: undo the user message so the
            # user can simply retry. Otherwise keep the (valid) partial turn.
            if result.model_calls == 0:
                restore()
            raise
        return result

    def _append_user(self, text: str) -> Callable[[], None]:
        block = {"text": text}
        if self.messages and self.messages[-1]["role"] == "user":
            last = self.messages[-1]
            previous = copy.copy(last["content"])
            last["content"] = previous + [block]

            def restore() -> None:
                last["content"] = previous
        else:
            length = len(self.messages)
            self.messages.append({"role": "user", "content": [block]})

            def restore() -> None:
                del self.messages[length:]

        return restore

    def _loop(self, system: str, events: AgentEvents, tools_on: bool, result: TurnResult) -> None:
        specs = self.tool_specs if tools_on else None
        texts: list[str] = []

        for _ in range(self.max_turns):
            events.on_stream_start()
            try:
                if self.streaming:
                    resp = self.client.converse_stream(
                        self.messages, system, specs, on_text=events.on_text
                    )
                else:
                    resp = self.client.converse(self.messages, system, specs)
                    if resp.text:
                        events.on_text(resp.text)
            finally:
                events.on_stream_end()

            result.model_calls += 1
            result.stop_reason = resp.stop_reason
            for key in USAGE_KEYS:
                n = int(resp.usage.get(key, 0) or 0)
                if n or key in result.usage:
                    result.usage[key] = result.usage.get(key, 0) + n
                    self.total_usage[key] = self.total_usage.get(key, 0) + n

            content = list(resp.content)
            tool_uses = [b["toolUse"] for b in content if "toolUse" in b]
            if not tools_on or resp.stop_reason != "tool_use":
                # e.g. cut off by max_tokens mid tool call: never keep a
                # toolUse that will not get a toolResult.
                content = [b for b in content if "toolUse" not in b]
                tool_uses = []
            if not any("text" in b or "toolUse" in b for b in content):
                content.append({"text": EMPTY_RESPONSE})
            else:
                texts.extend(b["text"] for b in content if "text" in b)
                result.text = "\n\n".join(texts)

            self.messages.append({"role": "assistant", "content": content})

            if not tool_uses:
                return
            self._run_tools(tool_uses, events)

        result.hit_turn_limit = True

    def _run_tools(self, tool_uses: list[dict], events: AgentEvents) -> None:
        results: list[dict] = []
        try:
            for tu in tool_uses:
                name, tool_input = tu.get("name", ""), tu.get("input") or {}
                events.on_tool_call(name, tool_input)
                text, is_error = self.dispatch(name, tool_input)  # type: ignore[misc]
                events.on_tool_result(name, text, is_error)
                results.append(_tool_result(tu["toolUseId"], text))
        finally:
            # On interruption, answer the remaining calls so history stays valid.
            for tu in tool_uses[len(results):]:
                results.append(_tool_result(tu["toolUseId"], INTERRUPTED))
            self.messages.append({"role": "user", "content": results})


def _tool_result(tool_use_id: str, text: str) -> dict:
    # No "status" field: Bedrock only accepts it for some model families.
    # Failures are reported in the text itself ("Error: ...").
    return {"toolResult": {"toolUseId": tool_use_id, "content": [{"text": text or "(no output)"}]}}
