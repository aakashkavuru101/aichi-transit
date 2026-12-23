"""Offline tests for /feeds retry on transient DNS/transport errors."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from aichi_transit import catalog

FIXTURE = Path(__file__).parent / "fixtures" / "feeds_pref23_sample.json"


def _payload() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_fetch_feeds_retries_transport_error_then_succeeds(monkeypatch):
    attempts = 0
    sleeps: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise httpx.ConnectError("nodename nor servname provided", request=req)
        return httpx.Response(200, json=_payload())

    monkeypatch.setattr(catalog.time, "sleep", sleeps.append)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        feeds = catalog.fetch_feeds(23, client=client, retries=3, backoff_sec=1.0)
    assert len(feeds) == 4
    assert attempts == 3
    assert sleeps == [1.0, 2.0]


def test_fetch_feeds_retries_5xx_but_not_404(monkeypatch):
    attempts = 0
    sleeps: list[float] = []

    def handler_503(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, json=_payload())

    monkeypatch.setattr(catalog.time, "sleep", sleeps.append)
    with httpx.Client(transport=httpx.MockTransport(handler_503)) as client:
        feeds = catalog.fetch_feeds(23, client=client, retries=2, backoff_sec=0.5)
    assert len(feeds) == 4 and attempts == 2 and sleeps == [0.5]

    calls = 0

    def handler_404(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(404, text="not found")

    with (
        httpx.Client(transport=httpx.MockTransport(handler_404)) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        catalog.fetch_feeds(23, client=client, retries=5, backoff_sec=0.5)
    assert calls == 1


def test_fetch_feeds_exhausts_retries_and_raises_last_error(monkeypatch):
    attempts = 0
    sleeps: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("dns still down", request=req)

    monkeypatch.setattr(catalog.time, "sleep", sleeps.append)
    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(httpx.ConnectError),
    ):
        catalog.fetch_feeds(23, client=client, retries=3, backoff_sec=0.25)
    assert attempts == 3
    assert sleeps == [0.25, 0.5]
