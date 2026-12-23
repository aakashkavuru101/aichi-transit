"""Offline tests for the OpenCode Go provider and provider-agnostic agent loop."""

from __future__ import annotations

import json

import httpx
import pytest

from aichi_transit import config
from aichi_transit.agent.llm import (
    LLMProviderError,
    ModelTurn,
    OpenCodeGoProvider,
    RequestRateLimiter,
    ToolCall,
    to_openai_messages,
    to_openai_tools,
)
from aichi_transit.agent.loop import build_system_prompt, run_agent
from tests.helpers import FEED_KEY, build_db


def _chat_payload(
    content: str = "大丈夫です",
    tool_calls: list[dict] | None = None,
    finish_reason: str = "stop",
) -> dict:
    message: dict = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl_test",
        "object": "chat.completion",
        "model": "deepseek-v4.1-flash",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19},
    }


def test_openai_tools_and_message_conversion():
    tools = [
        {
            "name": "search_stops",
            "description": "search",
            "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}},
        }
    ]
    assert to_openai_tools(tools) == [
        {
            "type": "function",
            "function": {
                "name": "search_stops",
                "description": "search",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
        }
    ]

    messages = [
        {"role": "user", "content": "バスは？"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "調べます"},
                {"type": "tool_use", "id": "c1", "name": "list_feeds", "input": {}},
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "c1",
                    "content": '{"ok": true}',
                    "is_error": False,
                }
            ],
        },
    ]
    converted = to_openai_messages("system prompt", messages)
    assert converted[0] == {"role": "system", "content": "system prompt"}
    assert converted[1] == {"role": "user", "content": "バスは？"}
    assistant = converted[2]
    assert assistant["role"] == "assistant"
    assert assistant["content"] == "調べます"
    assert assistant["tool_calls"][0]["id"] == "c1"
    assert assistant["tool_calls"][0]["type"] == "function"
    assert assistant["tool_calls"][0]["function"]["name"] == "list_feeds"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {}
    assert converted[3] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": '{"ok": true}',
    }


def test_provider_sends_opencode_go_request_and_parses_tool_calls():
    captured: list[dict] = []
    headers_seen: list[httpx.Headers] = []

    def handler(req: httpx.Request) -> httpx.Response:
        headers_seen.append(req.headers)
        captured.append(json.loads(req.content))
        return httpx.Response(
            200,
            json=_chat_payload(
                content="ルートを確認します。",
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "list_routes",
                            "arguments": json.dumps({"feed_key": FEED_KEY}),
                        },
                    }
                ],
                finish_reason="tool_calls",
            ),
        )

    messages = [
        {"role": "user", "content": "バス路線は？"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "prev", "name": "list_feeds", "input": {}}],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "prev", "content": "[]", "is_error": False}
            ],
        },
    ]
    tools = [
        {
            "name": "list_routes",
            "description": "routes",
            "input_schema": {"type": "object", "properties": {"feed_key": {"type": "string"}}},
        }
    ]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenCodeGoProvider(
            api_key="test-key",
            model="deepseek-v4.1-flash",
            client=client,
            min_interval_sec=0,
            max_retries=0,
            session_id="ses_test123",
        )
        turn = provider.complete("system prompt", messages, tools)

    assert str(headers_seen[0]["host"]) == "opencode.ai"
    assert headers_seen[0]["authorization"] == "Bearer test-key"
    assert headers_seen[0]["user-agent"] == config.USER_AGENT
    assert headers_seen[0]["x-opencode-session"] == "ses_test123"
    body = captured[0]
    assert body["model"] == "deepseek-v4.1-flash"
    assert body["max_tokens"] == config.LLM_MAX_TOKENS
    assert body["messages"][0] == {"role": "system", "content": "system prompt"}
    assert any(
        m.get("role") == "tool" and m.get("tool_call_id") == "prev" for m in body["messages"]
    )
    assert body["tools"] == to_openai_tools(tools)
    assert body["tool_choice"] == "auto"

    assert turn.text == "ルートを確認します。"
    assert len(turn.tool_calls) == 1
    call = turn.tool_calls[0]
    assert (call.id, call.name, call.arguments) == ("call_1", "list_routes", {"feed_key": FEED_KEY})
    assert turn.stop_reason == "tool_calls"
    assert (turn.input_tokens, turn.output_tokens) == (12, 7)


def test_provider_omits_tools_when_empty_and_reads_env_key(monkeypatch):
    captured: list[dict] = []
    auth: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        auth.append(req.headers["authorization"])
        captured.append(json.loads(req.content))
        return httpx.Response(200, json=_chat_payload("ok"))

    monkeypatch.setenv("OPENCODE_API_KEY", "env-test-key")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenCodeGoProvider(client=client, min_interval_sec=0, max_retries=0)
        turn = provider.complete("sys", [{"role": "user", "content": "hi"}], [])
    assert turn.text == "ok"
    assert auth == ["Bearer env-test-key"]
    assert "tools" not in captured[0]
    assert "tool_choice" not in captured[0]
    assert captured[0]["model"] == config.OPENCODE_GO_MODEL == "deepseek-v4.1-flash"


def test_provider_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    called = False

    def handler(req: httpx.Request) -> httpx.Response:  # pragma: no cover
        nonlocal called
        called = True
        return httpx.Response(200, json=_chat_payload("ok"))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenCodeGoProvider(client=client, min_interval_sec=0)
        with pytest.raises(LLMProviderError, match="OPENCODE_API_KEY"):
            provider.complete("sys", [{"role": "user", "content": "hi"}], [])
    assert called is False


def test_retry_on_429_respects_retry_after_and_retries_5xx():
    calls: list[int] = []
    sleeps: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "3"}, text="rate limited")
        if len(calls) == 2:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, json=_chat_payload("recovered"))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenCodeGoProvider(
            api_key="k",
            client=client,
            min_interval_sec=0,
            max_retries=3,
            backoff_base_sec=0.5,
            sleep=sleeps.append,
        )
        turn = provider.complete("sys", [{"role": "user", "content": "hi"}], [])
    assert turn.text == "recovered"
    assert len(calls) == 3
    # Attempt 0 (429): Retry-After 3 s; attempt 1 (503): base * 2**1 = 1 s.
    assert sleeps == [3.0, 1.0]


def test_429_exhaustion_raises_and_401_does_not_retry():
    calls: list[int] = []
    sleeps: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "2"}, text="slow down")
        if len(calls) == 2:
            return httpx.Response(200, json=_chat_payload("first ok"))
        return httpx.Response(401, text="bad key")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenCodeGoProvider(
            api_key="k",
            client=client,
            min_interval_sec=0,
            max_retries=1,
            sleep=sleeps.append,
        )
        turn_one = provider.complete("sys", [{"role": "user", "content": "hi"}], [])
    # Calls 1 (429) and 2 (200) -> recovered; calls length 2.
    assert turn_one.text == "first ok"
    assert len(calls) == 2 and sleeps == [2.0]


def test_401_not_retried_and_retries_exhausted():
    calls: list[int] = []
    sleeps: list[float] = []

    def handler_401(req: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(401, text="bad key")

    with httpx.Client(transport=httpx.MockTransport(handler_401)) as client:
        provider = OpenCodeGoProvider(
            api_key="k",
            client=client,
            min_interval_sec=0,
            max_retries=3,
            sleep=sleeps.append,
        )
        with pytest.raises(LLMProviderError, match="HTTP 401") as info:
            provider.complete("sys", [{"role": "user", "content": "hi"}], [])
    assert info.value.status_code == 401
    assert len(calls) == 1 and sleeps == []

    calls.clear()

    def handler_429(req: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429, headers={"Retry-After": "1"}, text="limit")

    with httpx.Client(transport=httpx.MockTransport(handler_429)) as client:
        provider = OpenCodeGoProvider(
            api_key="k",
            client=client,
            min_interval_sec=0,
            max_retries=1,
            sleep=sleeps.append,
        )
        with pytest.raises(LLMProviderError, match="HTTP 429") as info2:
            provider.complete("sys", [{"role": "user", "content": "hi"}], [])
    assert info2.value.status_code == 429
    assert len(calls) == 2 and sleeps == [1.0]


def test_transport_error_is_retried_with_backoff():
    attempts: list[int] = []
    sleeps: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) == 1:
            raise httpx.ConnectTimeout("timed out", request=req)
        return httpx.Response(200, json=_chat_payload("ok"))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenCodeGoProvider(
            api_key="k",
            client=client,
            min_interval_sec=0,
            max_retries=2,
            backoff_base_sec=0.25,
            sleep=sleeps.append,
        )
        turn = provider.complete("sys", [{"role": "user", "content": "hi"}], [])
    assert turn.text == "ok" and len(attempts) == 2 and sleeps == [0.25]


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_rate_limiter_paces_requests_and_provider_uses_new_session():
    fake = FakeClock()
    limiter = RequestRateLimiter(1.5, clock=fake.clock, sleep=fake.sleep)
    limiter.wait()
    assert fake.sleeps == []
    limiter.wait()
    limiter.wait()
    assert fake.sleeps == [1.5, 1.5]
    assert fake.now == 3.0
    RequestRateLimiter(0, clock=fake.clock, sleep=fake.sleep).wait()
    assert fake.sleeps == [1.5, 1.5]

    sessions: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sessions.append(req.headers["x-opencode-session"])
        return httpx.Response(200, json=_chat_payload("ok"))

    fake2 = FakeClock()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenCodeGoProvider(
            api_key="k",
            client=client,
            min_interval_sec=2.0,
            max_retries=0,
            clock=fake2.clock,
            sleep=fake2.sleep,
        )
        provider.complete("sys", [{"role": "user", "content": "1"}], [])
        provider.complete("sys", [{"role": "user", "content": "2"}], [])
        assert sessions[0] == sessions[1] and sessions[0].startswith("ses_")
        assert fake2.sleeps == [2.0]
        new_id = provider.new_session()
        provider.complete("sys", [{"role": "user", "content": "3"}], [])
        assert new_id != sessions[0]
        assert sessions[2] == new_id
        assert len(sessions[2]) == len(sessions[1])


class QueuedProvider:
    """Fake LLMProvider that replays ModelTurns and records requests."""

    def __init__(self, turns: list[ModelTurn]):
        self.turns = list(turns)
        self.requests: list[dict] = []
        self.new_sessions = 0

    def new_session(self) -> str:
        self.new_sessions += 1
        return f"ses_fake{self.new_sessions}"

    def complete(self, system, messages, tools):
        self.requests.append(
            {"system": system, "messages": [dict(m) for m in messages], "tools": tools}
        )
        return self.turns.pop(0)


def test_run_agent_executes_tools_and_returns_final_answer(tmp_path):
    db_path, _, _ = build_db(tmp_path)
    provider = QueuedProvider(
        [
            ModelTurn(
                tool_calls=[ToolCall("c1", "list_routes", {"feed_key": FEED_KEY})],
                input_tokens=5,
                output_tokens=3,
            ),
            ModelTurn(
                text="ルート R1「テスト線」があります。",
                input_tokens=6,
                output_tokens=4,
            ),
        ]
    )
    result = run_agent("テスト市のバス路線は？", provider, db_path=db_path, today=None)

    assert result.answer == "ルート R1「テスト線」があります。"
    assert result.error is None
    assert result.turns == 2
    assert (result.input_tokens, result.output_tokens) == (11, 7)
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["name"] == "list_routes"
    assert result.tool_calls[0]["ok"] is True
    assert len(provider.requests) == 2
    assert provider.new_sessions == 1

    second_messages = provider.requests[1]["messages"]
    assert second_messages[0] == {"role": "user", "content": "テスト市のバス路線は？"}
    assistant_blocks = second_messages[1]["content"]
    assert assistant_blocks[0]["type"] == "tool_use"
    assert assistant_blocks[0]["id"] == "c1"
    tool_result = second_messages[2]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert tool_result["tool_use_id"] == "c1"
    assert tool_result["is_error"] is False
    assert '"route_long_name": "テスト線"' in tool_result["content"]


def test_run_agent_reports_tool_errors_and_continues(tmp_path):
    db_path, _, _ = build_db(tmp_path)
    provider = QueuedProvider(
        [
            ModelTurn(tool_calls=[ToolCall("bad", "nope", {})]),
            ModelTurn(text="ツールが失敗しました。"),
        ]
    )
    result = run_agent("質問", provider, db_path=db_path)
    assert result.error is None
    assert result.answer == "ツールが失敗しました。"
    assert result.tool_calls[0]["ok"] is False
    assert "unknown tool" in result.tool_calls[0]["error"]
    tool_result = provider.requests[1]["messages"][2]["content"][0]
    assert tool_result["is_error"] is True


def test_run_agent_max_turns(tmp_path):
    db_path, _, _ = build_db(tmp_path)
    provider = QueuedProvider(
        [
            ModelTurn(tool_calls=[ToolCall("c1", "list_feeds", {})]),
            ModelTurn(tool_calls=[ToolCall("c2", "list_feeds", {})]),
        ]
    )
    result = run_agent("loop", provider, db_path=db_path, max_turns=2)
    assert result.error == "max_turns_exceeded"
    assert result.turns == 2 and len(result.tool_calls) == 2
    assert result.answer == ""


def test_build_system_prompt_mentions_today_and_rules():
    from datetime import date

    prompt = build_system_prompt(date(2026, 12, 17))
    assert "2026-12-17" in prompt
    assert "query_sql" in prompt
    assert "Never invent" in prompt
