"""Single entry point for all LLM calls.

Three implementations share one interface (`BaseLLM`):
- `DeepSeekLLM`: real calls through langchain-openai (OpenAI-compatible endpoint,
  so a local Ollama server can be used by changing base URL and model);
- `ReplayLLM`: replays the responses recorded in an earlier run's llm_calls.jsonl;
- `FakeLLM` (tests): returns scripted responses from per-node policy functions.

Every call is logged (node, tokens, latency, cost) through the `log` callback, and
the full request/response pair is appended to llm_calls.jsonl when a path is given.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from grn_agent.config import PRICE_PER_M, LLMSettings

T = TypeVar("T", bound=BaseModel)
LogFn = Callable[[dict[str, Any]], None]
Validator = Callable[[Any], None]  # raises ValueError with a message for the LLM

MAX_FORMAT_RETRIES = 2


class LLMError(RuntimeError):
    """The LLM did not return a usable answer after the allowed retries."""


def cost_usd(prompt_tokens: int, cache_hit_tokens: int, completion_tokens: int) -> float:
    miss = max(prompt_tokens - cache_hit_tokens, 0)
    return (
        cache_hit_tokens * PRICE_PER_M["input_cache_hit"]
        + miss * PRICE_PER_M["input_cache_miss"]
        + completion_tokens * PRICE_PER_M["output"]
    ) / 1e6


class BaseLLM(ABC):
    model_name: str = "base"

    priced: bool = True  # False for local models: cost is logged as 0

    def __init__(self, log: LogFn | None = None, record_path: Path | None = None) -> None:
        self.log = log or (lambda _e: None)
        self.record_path = record_path
        self.totals = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}

    # ---- public API -------------------------------------------------------------------
    def structured(
        self,
        node: str,
        system: str,
        user: str,
        schema: type[T],
        validate: Validator | None = None,
        context: dict[str, Any] | None = None,
    ) -> T:
        """Ask for a JSON object, parse it into `schema`, run `validate`; retry with the error."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        last_err = ""
        for attempt in range(MAX_FORMAT_RETRIES + 1):
            raw = self._complete(node, "json", messages, None, context or {})
            try:
                obj = schema.model_validate(json.loads(raw["content"]))
                if validate:
                    validate(obj)
                return obj
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_err = str(exc)[:1500]
                self.log(
                    {
                        "event": "llm_invalid_output",
                        "node": node,
                        "attempt": attempt,
                        "error": last_err,
                    }
                )
                messages += [
                    {"role": "assistant", "content": raw["content"]},
                    {
                        "role": "user",
                        "content": f"Your answer was rejected: {last_err}\nReturn a corrected JSON object.",
                    },
                ]
        raise LLMError(f"{node}: no valid structured output after retries: {last_err}")

    def choose_tool(
        self,
        node: str,
        system: str,
        user: str,
        tools: list[dict[str, Any]],
        validate: Validator | None = None,
        context: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Function calling restricted to `tools`; returns (tool name, arguments)."""
        allowed = {t["function"]["name"] for t in tools}
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        last_err = ""
        for attempt in range(MAX_FORMAT_RETRIES + 1):
            raw = self._complete(node, "tools", messages, tools, context or {})
            call = raw.get("tool_call")
            try:
                if not call:
                    raise ValueError("no tool call returned; you must call one of the tools")
                if call["name"] not in allowed:
                    raise ValueError(
                        f"tool '{call['name']}' is not allowed; allowed: {sorted(allowed)}"
                    )
                if validate:
                    validate(call)
                return call["name"], dict(call["args"])
            except ValueError as exc:
                last_err = str(exc)[:1500]
                self.log(
                    {
                        "event": "llm_invalid_output",
                        "node": node,
                        "attempt": attempt,
                        "error": last_err,
                    }
                )
                messages += [
                    {"role": "assistant", "content": json.dumps(call) if call else raw["content"]},
                    {
                        "role": "user",
                        "content": f"Rejected: {last_err}\nCall the tool again with corrected arguments.",
                    },
                ]
        raise LLMError(f"{node}: no valid tool call after retries: {last_err}")

    def text(self, node: str, system: str, user: str, context: dict[str, Any] | None = None) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self._complete(node, "text", messages, None, context or {})["content"]

    # ---- internals --------------------------------------------------------------------
    def _complete(
        self,
        node: str,
        mode: str,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        out = self._call(node, mode, messages, tools, context)
        latency = time.perf_counter() - t0
        usage = out.get("usage", {})
        pt, ct = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        hit = usage.get("cache_hit_tokens", 0)
        cost = cost_usd(pt, hit, ct) if self.priced else 0.0
        self.totals["calls"] += 1
        self.totals["prompt_tokens"] += pt
        self.totals["completion_tokens"] += ct
        self.totals["cost_usd"] += cost
        self.log(
            {
                "event": "llm_call",
                "node": node,
                "mode": mode,
                "model": self.model_name,
                "latency_s": round(latency, 3),
                "prompt_tokens": pt,
                "cache_hit_tokens": hit,
                "completion_tokens": ct,
                "cost_usd": round(cost, 6),
            }
        )
        if self.record_path is not None:
            with open(self.record_path, "a") as fh:
                rec = {"node": node, "mode": mode, "messages": messages, "response": out}
                fh.write(json.dumps(rec) + "\n")
        return out

    @abstractmethod
    def _call(
        self,
        node: str,
        mode: str,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """Return {"content": str, "tool_call": {"name", "args"} | None, "usage": {...}}."""


class ChatLLM(BaseLLM):
    """Any OpenAI-compatible chat endpoint: DeepSeek API or a local Ollama server."""

    def __init__(self, settings: LLMSettings, **kw: Any) -> None:
        super().__init__(**kw)
        from langchain_openai import ChatOpenAI

        self.model_name = settings.model
        self.settings = settings
        self.priced = settings.provider == "deepseek"
        self.chat = ChatOpenAI(
            model=settings.model,
            base_url=settings.base_url,
            api_key=settings.api_key,
            temperature=settings.temperature,
            extra_body=settings.extra_body,
            max_retries=4,  # API errors and timeouts, with backoff
            timeout=settings.timeout,
        )

    def _call(self, node, mode, messages, tools, context):
        runnable = self.chat
        if mode == "json":
            runnable = self.chat.bind(response_format={"type": "json_object"})
        elif mode == "tools":
            # Ollama's OpenAI-compatible API does not support tool_choice="required";
            # a missing tool call is caught and re-asked by choose_tool().
            choice = None if self.settings.provider == "ollama" else "required"
            runnable = self.chat.bind_tools(tools, tool_choice=choice)
        msg = runnable.invoke(messages)
        um = msg.usage_metadata or {}
        details = um.get("input_token_details") or {}
        call = None
        if getattr(msg, "tool_calls", None):
            tc = msg.tool_calls[0]
            call = {"name": tc["name"], "args": tc["args"]}
        content = msg.content if isinstance(msg.content, str) else json.dumps(msg.content)
        return {
            "content": content,
            "tool_call": call,
            "usage": {
                "prompt_tokens": um.get("input_tokens", 0),
                "completion_tokens": um.get("output_tokens", 0),
                "cache_hit_tokens": details.get("cache_read", 0) or 0,
            },
        }


DeepSeekLLM = ChatLLM  # backwards-compatible name


class ReplayLLM(BaseLLM):
    """Replays recorded responses in order; fails loudly if the call sequence diverges."""

    def __init__(self, calls_file: Path, **kw: Any) -> None:
        super().__init__(**kw)
        self.model_name = "replay"
        self.queue = [json.loads(x) for x in Path(calls_file).read_text().splitlines() if x]

    def _call(self, node, mode, messages, tools, context):
        if not self.queue:
            raise LLMError("replay exhausted: more LLM calls than recorded")
        rec = self.queue.pop(0)
        if rec["node"] != node or rec["mode"] != mode:
            raise LLMError(
                f"replay diverged: expected {rec['node']}/{rec['mode']}, got {node}/{mode}"
            )
        # No API call is made: report zero usage so a replay shows no token cost.
        zero = {"prompt_tokens": 0, "completion_tokens": 0, "cache_hit_tokens": 0}
        return {**rec["response"], "usage": zero}


Policy = Callable[[str, list[dict[str, str]], dict[str, Any]], Any]


class FakeLLM(BaseLLM):
    """Test double. `policies[node](mode, messages, context)` returns a dict, str or tool call."""

    def __init__(self, policies: dict[str, Policy], **kw: Any) -> None:
        super().__init__(**kw)
        self.model_name = "fake"
        self.policies = policies
        self.calls: list[tuple[str, str]] = []

    def _call(self, node, mode, messages, tools, context):
        self.calls.append((node, mode))
        out = self.policies[node](mode, messages, context)
        usage = {"prompt_tokens": 100, "completion_tokens": 20, "cache_hit_tokens": 0}
        if mode == "tools":
            name, args = out
            return {"content": "", "tool_call": {"name": name, "args": args}, "usage": usage}
        content = out if isinstance(out, str) else json.dumps(out)
        return {"content": content, "tool_call": None, "usage": usage}
