"""Offline tests for the ODPT Center Nagoya SRT adapter."""

from __future__ import annotations

import duckdb
import httpx
import pytest

from aichi_transit.collect.gtfs_rt import realtime_targets
from aichi_transit.collect.odpt import (
    NAGOYA_SRT_FEED_KEY,
    ingest_odpt_static,
    nagoya_srt_feed,
    odpt_feeds,
)
from tests.helpers import zip_bytes


def test_nagoya_srt_feed_metadata_and_targets():
    feed = nagoya_srt_feed()
    assert feed.key == NAGOYA_SRT_FEED_KEY == "nagoyacity__srt"
    assert feed.feed_pref_id == 23
    assert feed.feed_license == "CC BY 4.0"
    assert feed.organization_name == "名古屋市住宅都市局"
    assert "api-public.odpt.org" in feed.real_time.vehicle_position_url
    targets = realtime_targets(odpt_feeds())
    assert len(targets) == 3
    kinds = {target.kind for target in targets}
    assert kinds == {"trip_update", "vehicle_position", "alert"}
    assert all(target.feed_key == NAGOYA_SRT_FEED_KEY for target in targets)


def test_ingest_odpt_static_dedupes_and_loads(tmp_path):
    body = zip_bytes()
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert "api-public.odpt.org" in str(req.url)
        return httpx.Response(200, content=body)

    raw_dir = tmp_path / "raw"
    parquet_dir = tmp_path / "parquet"
    db_path = tmp_path / "aichi.duckdb"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = ingest_odpt_static(
            raw_dir=raw_dir,
            parquet_dir=parquet_dir,
            db_path=db_path,
            client=client,
        )
        second = ingest_odpt_static(
            raw_dir=raw_dir,
            parquet_dir=parquet_dir,
            db_path=db_path,
            client=client,
        )
    assert calls == 2
    assert first.new and first.loaded and first.tables["stop_times"] == 9
    assert first.feed_key == NAGOYA_SRT_FEED_KEY
    assert not second.new and not second.loaded
    assert first.path == second.path and first.sha256 == second.sha256

    con = duckdb.connect(db_path.as_posix(), read_only=True)
    try:
        assert con.execute("SELECT count(*) FROM stops_current").fetchone()[0] == 3
        row = con.execute(
            "SELECT feed_name, feed_license, has_rt FROM feeds WHERE feed_key = ?",
            [NAGOYA_SRT_FEED_KEY],
        ).fetchone()
        assert row == ("名古屋市 SRT", "CC BY 4.0", True)
        versions = con.execute(
            "SELECT version, rid FROM feed_versions WHERE feed_key = ?",
            [NAGOYA_SRT_FEED_KEY],
        ).fetchall()
        assert versions == [(first.version, "current")]
    finally:
        con.close()


def test_ingest_odpt_static_rejects_non_zip(tmp_path):
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>not a zip</html>")

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(RuntimeError, match="not a zip"),
    ):
        ingest_odpt_static(
            raw_dir=tmp_path / "raw",
            parquet_dir=tmp_path / "parquet",
            db_path=tmp_path / "aichi.duckdb",
            client=client,
        )


def test_ingest_odpt_static_surfaces_http_errors(tmp_path):
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="unavailable")

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        ingest_odpt_static(
            raw_dir=tmp_path / "raw",
            parquet_dir=tmp_path / "parquet",
            db_path=tmp_path / "aichi.duckdb",
            client=client,
        )
