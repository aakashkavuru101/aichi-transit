"""Minimal Aichi transit demo server.

Run: uv run aichi-transit-demo  (or python -m aichi_transit.app.server)
Open http://127.0.0.1:8000/
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import polars as pl
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .. import config
from ..agent import tools
from ..agent.llm import OpenCodeGoProvider
from ..agent.loop import run_agent

STATIC_DIR = Path(__file__).parent / "static"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BENCHMARK_SUMMARY_PATH = PROJECT_ROOT / "benchmark" / "results_combined.summary.json"

app = FastAPI(title="Aichi Transit Demo", version="0.1.0")


class ChatRequest(BaseModel):
    question: str


class PlanRequest(BaseModel):
    from_feed_key: str
    from_stop_id: str
    to_feed_key: str
    to_stop_id: str
    service_date: str | None = None
    depart_after: str = "00:00"
    max_transfers: int = 2
    max_walk_m: float = 400.0
    max_results: int = 3


def _db_path() -> Path:
    return config.DB_PATH


def _provider() -> OpenCodeGoProvider:
    return OpenCodeGoProvider()


def _anomaly_summary(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        df = pl.read_parquet(path)
    except (OSError, pl.exceptions.PolarsError):
        return None
    if df.is_empty() or "is_anomaly" not in df.columns:
        return None
    observations = df.height
    anomalies = int(df.filter(pl.col("is_anomaly")).height)
    by_feed: dict[str, dict[str, Any]] = {}
    if "feed_key" in df.columns:
        for key, group in df.partition_by("feed_key", as_dict=True).items():
            feed_key = key[0] if isinstance(key, tuple) else key
            count = group.height
            flagged = int(group.filter(pl.col("is_anomaly")).height)
            by_feed[str(feed_key)] = {
                "observations": count,
                "anomalies": flagged,
                "anomaly_rate": (flagged / count) if count else None,
            }
    return {
        "observations": observations,
        "anomalies": anomalies,
        "anomaly_rate": (anomalies / observations) if observations else None,
        "by_feed": by_feed,
    }


def _benchmark_summary() -> dict[str, Any] | None:
    path = BENCHMARK_SUMMARY_PATH
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _stops_geojson(feed_key: str | None, limit: int) -> dict[str, Any]:
    db_path = _db_path()
    if not db_path.exists():
        raise FileNotFoundError(f"DuckDB not found: {db_path}. Run `aichi-transit ingest`.")
    con = duckdb.connect(db_path.as_posix(), read_only=True)
    try:
        sql = (
            "SELECT feed_key, stop_id, stop_name, lat, lon FROM stops_typed "
            "WHERE lat IS NOT NULL AND lon IS NOT NULL"
        )
        params: list[Any] = []
        if feed_key:
            sql += " AND feed_key = ?"
            params.append(feed_key)
        sql += " ORDER BY feed_key, stop_id LIMIT ?"
        params.append(max(1, min(10000, int(limit))))
        cur = con.execute(sql, params)
        columns = [d[0] for d in cur.description]
        rows = [dict(zip(columns, row, strict=True)) for row in cur.fetchall()]
    finally:
        con.close()
    features = [
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [row["lon"], row["lat"]]},
            "properties": {
                "feed_key": row["feed_key"],
                "stop_id": row["stop_id"],
                "stop_name": row["stop_name"],
            },
        }
        for row in rows
    ]
    return {"type": "FeatureCollection", "features": features}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "db_ready": _db_path().exists()}


@app.get("/api/results")
def results() -> dict[str, Any]:
    base = _db_path().parent
    return {
        "benchmark": _benchmark_summary(),
        "anomalies": {
            "delays": _anomaly_summary(base / "anomalies_delays.parquet"),
            "headways": _anomaly_summary(base / "anomalies_headways.parquet"),
        },
    }


@app.get("/api/feeds")
def feeds() -> list[dict[str, Any]]:
    try:
        return tools.list_feeds(db_path=_db_path())
    except (FileNotFoundError, duckdb.Error) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/stops.geojson")
def stops_geojson(
    feed_key: str | None = None,
    limit: int = Query(5000, ge=1, le=10000),
) -> dict[str, Any]:
    try:
        return _stops_geojson(feed_key, limit)
    except (FileNotFoundError, duckdb.Error) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/plan")
def plan_journey(request: PlanRequest) -> dict[str, Any]:
    entry = request.model_dump()
    if not entry.get("service_date"):
        entry["service_date"] = datetime.now(ZoneInfo("Asia/Tokyo")).date().isoformat()
    try:
        return tools.plan_journey(
            from_feed_key=request.from_feed_key,
            from_stop_id=request.from_stop_id,
            to_feed_key=request.to_feed_key,
            to_stop_id=request.to_stop_id,
            service_date=entry["service_date"],
            depart_after=request.depart_after,
            max_transfers=request.max_transfers,
            max_walk_m=request.max_walk_m,
            max_results=request.max_results,
            db_path=_db_path(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (FileNotFoundError, duckdb.Error) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict[str, Any]:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question must not be empty")
    if not (os.environ.get("OPENCODE_API_KEY") or os.environ.get("OPENCODE_GO_API_KEY")):
        raise HTTPException(status_code=503, detail="Set OPENCODE_API_KEY in .env to enable chat")
    try:
        result = run_agent(question, _provider(), db_path=_db_path())
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM provider error: {exc}") from exc
    return {
        "answer": result.answer,
        "error": result.error,
        "turns": result.turns,
        "tool_calls": [
            {"name": call.get("name"), "ok": call.get("ok")} for call in result.tool_calls
        ],
    }


def main() -> None:
    port = int(os.environ.get("AICHI_DEMO_PORT", "8000"))
    uvicorn.run(app, host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
