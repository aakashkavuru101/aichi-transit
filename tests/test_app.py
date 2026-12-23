"""Offline tests for the minimal FastAPI demo app (no network, fake LLM)."""

from __future__ import annotations

import json

import polars as pl
from fastapi.testclient import TestClient

from aichi_transit import config
from aichi_transit.agent.llm import ModelTurn, ToolCall
from aichi_transit.app import server
from tests.helpers import FEED_KEY, build_db


class OneShotProvider:
    def __init__(self):
        self.calls = 0

    def complete(self, system, messages, tools):
        self.calls += 1
        if self.calls == 1:
            return ModelTurn(tool_calls=[ToolCall("c1", "list_feeds", {})])
        return ModelTurn(text="テスト回答です。")


def _client(tmp_path, monkeypatch):
    db_path, _, _ = build_db(tmp_path)
    monkeypatch.setattr(config, "DB_PATH", db_path)
    return TestClient(server.app), db_path


def test_index_health_and_feeds(tmp_path, monkeypatch):
    client, _db_path = _client(tmp_path, monkeypatch)
    root = client.get("/")
    assert root.status_code == 200
    assert "Aichi Transit" in root.text
    assert client.get("/api/health").json() == {"status": "ok", "db_ready": True}
    feeds = client.get("/api/feeds")
    assert feeds.status_code == 200
    assert feeds.json()[0]["feed_key"] == FEED_KEY

    monkeypatch.setattr(config, "DB_PATH", tmp_path / "missing.duckdb")
    missing = client.get("/api/health")
    assert missing.json() == {"status": "ok", "db_ready": False}
    assert client.get("/api/feeds").status_code == 503
    assert client.get("/api/stops.geojson").status_code == 503


def test_stops_geojson_endpoint(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)
    res = client.get("/api/stops.geojson")
    assert res.status_code == 200
    data = res.json()
    assert data["type"] == "FeatureCollection"
    assert len(data["features"]) == 3
    by_id = {f["properties"]["stop_id"]: f for f in data["features"]}
    assert by_id["S1"]["properties"]["feed_key"] == FEED_KEY
    assert by_id["S1"]["properties"]["stop_name"] == "テスト駅"
    assert by_id["S1"]["geometry"] == {"type": "Point", "coordinates": [136.86, 35.0]}

    assert client.get("/api/stops.geojson?limit=1").json()["features"] == [data["features"][0]]
    assert client.get("/api/stops.geojson?feed_key=other").json()["features"] == []


def test_results_endpoint_returns_benchmark_and_anomaly_summaries(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)
    monkeypatch.setattr(server, "BENCHMARK_SUMMARY_PATH", tmp_path / "missing_summary.json")
    empty = client.get("/api/results").json()
    assert empty == {"benchmark": None, "anomalies": {"delays": None, "headways": None}}

    summary = {
        "overall": {"n": 128, "accuracy": 1.0, "execution_success_rate": 0.984375},
        "by_language": {
            "ja": {"accuracy": 1.0, "execution_success_rate": 0.96875},
            "en": {"accuracy": 1.0, "execution_success_rate": 1.0},
        },
    }
    summary_path = tmp_path / "combined.summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    monkeypatch.setattr(server, "BENCHMARK_SUMMARY_PATH", summary_path)
    pl.DataFrame(
        {
            "feed_key": ["f1", "f1", "f2"],
            "is_anomaly": [True, False, False],
        }
    ).write_parquet(tmp_path / "anomalies_delays.parquet")

    res = client.get("/api/results")
    assert res.status_code == 200
    data = res.json()
    assert data["benchmark"] == summary
    assert data["anomalies"]["headways"] is None
    delays = data["anomalies"]["delays"]
    assert delays["observations"] == 3 and delays["anomalies"] == 1
    assert delays["by_feed"]["f1"] == {
        "observations": 2,
        "anomalies": 1,
        "anomaly_rate": 0.5,
    }
    assert delays["by_feed"]["f2"]["anomaly_rate"] == 0.0


def test_plan_endpoint_returns_itinerary_and_validates_input(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)
    res = client.post(
        "/api/plan",
        json={
            "from_feed_key": FEED_KEY,
            "from_stop_id": "S1",
            "to_feed_key": FEED_KEY,
            "to_stop_id": "S3",
            "service_date": "2026-12-01",
            "depart_after": "06:00",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["found"] is True
    first = data["itineraries"][0]
    assert first["departure_time"] == "07:00:00"
    assert first["arrival_time"] == "07:30:00"
    assert first["legs"][0]["type"] == "transit"

    bad_date = client.post(
        "/api/plan",
        json={
            "from_feed_key": FEED_KEY,
            "from_stop_id": "S1",
            "to_feed_key": FEED_KEY,
            "to_stop_id": "S3",
            "service_date": "2026/12/01",
        },
    )
    assert bad_date.status_code == 400
    unknown_stop = client.post(
        "/api/plan",
        json={
            "from_feed_key": FEED_KEY,
            "from_stop_id": "S999",
            "to_feed_key": FEED_KEY,
            "to_stop_id": "S3",
            "service_date": "2026-12-01",
        },
    )
    assert unknown_stop.status_code == 400


def test_chat_requires_api_key_and_runs_agent(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    res = client.post("/api/chat", json={"question": "テスト"})
    assert res.status_code == 503
    assert "OPENCODE_API_KEY" in res.json()["detail"]

    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    assert client.post("/api/chat", json={"question": "  "}).status_code == 400
    monkeypatch.setattr(server, "_provider", lambda: OneShotProvider())
    res = client.post("/api/chat", json={"question": "テスト質問"})
    assert res.status_code == 200
    assert res.json() == {
        "answer": "テスト回答です。",
        "error": None,
        "turns": 2,
        "tool_calls": [{"name": "list_feeds", "ok": True}],
    }
