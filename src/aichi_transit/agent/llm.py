"""Provider-agnostic LLM interface; OpenCode Go is the primary implementation.

OpenCode Go exposes an OpenAI-compatible Chat Completions endpoint at
``https://opencode.ai/inference/go/openai/v1`` with model ``deepseek-v4.1-flash``
(DeepSeek V4.1 Flash 1214). Requests authenticate with ``OPENCODE_API_KEY`` and
send a stable ``x-opencode-session`` header per conversation. Client-side pacing
(minimum interval between requests) plus 429/5xx retry with Retry-After/backoff
keeps benchmark runs polite to the subscription limits.

Messages use Anthropic-style canonical blocks internally; the provider converts
them to and from the OpenAI Chat Completions shape.
"""

from __future__ import annotations

import json
import os
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol

import httpx

from .. import config


class LLMProviderError(RuntimeError):
    """Provider/transport failure with optional HTTP status and Retry-After."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ModelTurn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0


class LLMProvider(Protocol):
    def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurn: ...


class RequestRateLimiter:
    """Minimum-interval pacing between outbound LLM requests."""

    def __init__(
        self,
        min_interval_sec: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None

    def wait(self) -> None:
        if self.min_interval_sec <= 0:
            return
        now = self._clock()
        if self._last is not None:
            delay = self.min_interval_sec - (now - self._last)
            if delay > 0:
                self._sleep(delay)
                now = self._clock()
        self._last = now


def _new_session_id() -> str:
    return f"ses_{secrets.token_hex(12)}"


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            parsed = parsedate_to_datetime(value)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            return max(0.0, (parsed - datetime.now(UTC)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def to_openai_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools or []:
        if tool.get("type") == "function":
            converted.append(tool)
            continue
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": str(tool.get("name", "")),
                    "description": str(tool.get("description", "")),
                    "parameters": tool.get("input_schema") or {"type": "object", "properties": {}},
                },
            }
        )
    return converted


def to_openai_messages(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content")
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if role == "assistant":
            texts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in content or []:
                block_type = block.get("type")
                if block_type == "text":
                    text = str(block.get("text", ""))
                    if text:
                        texts.append(text)
                elif block_type == "tool_use":
                    tool_calls.append(
                        {
                            "id": str(block.get("id", "")),
                            "type": "function",
                            "function": {
                                "name": str(block.get("name", "")),
                                "arguments": json.dumps(
                                    block.get("input") or {}, ensure_ascii=False
                                ),
                            },
                        }
                    )
            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(texts) if texts else None,
            }
            if tool_calls:
                assistant_message["tool_calls"] = tool_calls
            out.append(assistant_message)
            continue
        # User message containing tool_result and/or text blocks.
        for block in content or []:
            block_type = block.get("type")
            if block_type == "tool_result":
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(block.get("tool_use_id", "")),
                        "content": str(block.get("content", "")),
                    }
                )
            elif block_type == "text":
                out.append({"role": role, "content": block.get("text", "")})
            else:
                out.append({"role": role, "content": json.dumps(block, ensure_ascii=False)})
    return out


class OpenCodeGoProvider:
    """OpenCode Go Chat Completions provider with pacing and retry/backoff."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        max_tokens: int | None = None,
        min_interval_sec: float | None = None,
        max_retries: int | None = None,
        backoff_base_sec: float | None = None,
        timeout_sec: float | None = None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        session_id: str | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model or config.OPENCODE_GO_MODEL
        self.base_url = (base_url or config.OPENCODE_GO_BASE_URL).rstrip("/")
        self.max_tokens = max_tokens if max_tokens is not None else config.LLM_MAX_TOKENS
        self.max_retries = max_retries if max_retries is not None else config.LLM_MAX_RETRIES
        self.backoff_base_sec = (
            backoff_base_sec if backoff_base_sec is not None else config.LLM_BACKOFF_BASE_SEC
        )
        self.timeout_sec = timeout_sec if timeout_sec is not None else config.LLM_TIMEOUT_SEC
        self._client = client
        self._sleep = sleep
        self.rate_limiter = RequestRateLimiter(
            config.LLM_REQUEST_INTERVAL_SEC if min_interval_sec is None else min_interval_sec,
            clock=clock,
            sleep=sleep,
        )
        self.session_id = session_id or _new_session_id()

    def new_session(self) -> str:
        """Start a new stable session id for one conversation/question."""
        self.session_id = _new_session_id()
        return self.session_id

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=httpx.Timeout(self.timeout_sec))
        return self._client

    def _resolve_api_key(self) -> str:
        key = (
            self.api_key
            or os.environ.get("OPENCODE_API_KEY")
            or os.environ.get("OPENCODE_GO_API_KEY")
            or ""
        ).strip()
        if not key:
            raise LLMProviderError(
                "OPENCODE_API_KEY is not set. Add it to .env or the environment "
                "(personal or service account key from OpenCode Console with Go access)."
            )
        return key

    def _backoff_delay(self, attempt: int, status_code: int | None) -> float:
        return float(self.backoff_base_sec) * (2**attempt)

    def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurn:
        api_key = self._resolve_api_key()
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": to_openai_messages(system, messages),
        }
        openai_tools = to_openai_tools(tools)
        if openai_tools:
            payload["tools"] = openai_tools
            payload["tool_choice"] = "auto"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": config.USER_AGENT,
            "x-opencode-session": self.session_id,
        }
        url = f"{self.base_url}/chat/completions"
        client = self.client
        last_error: LLMProviderError | None = None
        for attempt in range(self.max_retries + 1):
            self.rate_limiter.wait()
            try:
                response = client.post(url, json=payload, headers=headers)
            except httpx.TimeoutException as exc:
                last_error = LLMProviderError(
                    f"OpenCode Go request timed out after {self.timeout_sec:g}s: {exc}"
                )
                if attempt < self.max_retries:
                    self._sleep(self._backoff_delay(attempt, None))
                    continue
                raise last_error from exc
            except httpx.HTTPError as exc:
                last_error = LLMProviderError(f"OpenCode Go transport error: {exc}")
                if attempt < self.max_retries:
                    self._sleep(self._backoff_delay(attempt, None))
                    continue
                raise last_error from exc

            if response.status_code == 200:
                return self._parse_response(response)
            retry_after = _parse_retry_after(response.headers.get("Retry-After"))
            snippet = response.text[:500]
            last_error = LLMProviderError(
                f"OpenCode Go HTTP {response.status_code}: {snippet}",
                status_code=response.status_code,
                retry_after=retry_after,
            )
            retryable_status = response.status_code == 429 or 500 <= response.status_code <= 599
            if retryable_status and attempt < self.max_retries:
                delay = (
                    retry_after
                    if retry_after is not None
                    else self._backoff_delay(attempt, response.status_code)
                )
                self._sleep(delay)
                continue
            raise last_error
        raise last_error or LLMProviderError("OpenCode Go request failed")

    def _parse_response(self, response: httpx.Response) -> ModelTurn:
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMProviderError(
                f"OpenCode Go returned non-JSON response: {response.text[:300]}"
            ) from exc
        choices = data.get("choices") or []
        if not choices:
            raise LLMProviderError(
                f"OpenCode Go returned no choices: {json.dumps(data, ensure_ascii=False)[:500]}"
            )
        choice = choices[0]
        message = choice.get("message") or {}
        raw_content = message.get("content")
        if isinstance(raw_content, list):
            parts = []
            for item in raw_content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif isinstance(item, str):
                    parts.append(item)
            text = "\n".join(parts)
        elif raw_content is None:
            text = ""
        else:
            text = str(raw_content)
        calls: list[ToolCall] = []
        for index, raw_call in enumerate(message.get("tool_calls") or []):
            fn = raw_call.get("function") or {}
            name = str(fn.get("name") or raw_call.get("name") or "")
            raw_args = fn.get("arguments", raw_call.get("arguments"))
            if isinstance(raw_args, str):
                try:
                    arguments = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError as exc:
                    raise LLMProviderError(
                        f"invalid tool arguments JSON for {name}: {raw_args[:200]}"
                    ) from exc
            elif isinstance(raw_args, dict):
                arguments = raw_args
            elif raw_args is None:
                arguments = {}
            else:
                arguments = {"value": raw_args}
            if not isinstance(arguments, dict):
                raise LLMProviderError(
                    f"tool arguments for {name} must be a JSON object, got {type(arguments).__name__}"
                )
            calls.append(
                ToolCall(
                    id=str(raw_call.get("id") or f"call_{index}"),
                    name=name,
                    arguments=arguments,
                )
            )
        usage = data.get("usage") or {}
        return ModelTurn(
            text=text,
            tool_calls=calls,
            stop_reason=choice.get("finish_reason"),
            input_tokens=int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
        )
