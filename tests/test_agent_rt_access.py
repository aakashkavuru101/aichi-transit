"""Offline tests for read-only archived GTFS-RT access through agent tools."""

from __future__ import annotations

import json

import duckdb
import pytest

from aichi_transit import config
from aichi_transit.agent import tools
from tests.helpers import FEED_KEY, SERVICE_DATE, build_db


def _make_rt_db(path):
    con = duckdb.connect(path.as_posix())
    con.execute(
        """
        CREATE TABLE rt_stop_time_updates (
            feed_key VARCHAR,
            captured_at TIMESTAMPTZ,
            trip_id VARCHAR,
            route_id VARCHAR,
            stop_id VARCHAR,
            stop_sequence BIGINT,
            arrival_delay BIGINT,
            departure_delay BIGINT,
            arrival_time BIGINT,
            departure_time BIGINT,
            start_date VARCHAR,
            start_time VARCHAR,
            entity_id VARCHAR
        )
        """
    )
    con.execute(
        """
        INSERT INTO rt_stop_time_updates VALUES
          ('testcity__bus', '2026-12-17 00:00:00+00', 'T1', 'R1', 'S1', 1,
           NULL, NULL, 1797462000, 1797462000, '20261217', '07:00:00', 'e1'),
          ('testcity__bus', '2026-12-17 00:00:30+00', 'T1', 'R1', 'S1', 1,
           NULL, NULL, 1797462060, 1797462060, '20261217', '07:00:00', 'e2')
        """
    )
    con.execute(
        """
        CREATE TABLE rt_alerts (
            feed_key VARCHAR, captured_at TIMESTAMPTZ, header_text VARCHAR
        )
        """
    )
    con.close()


@pytest.fixture()
def static_db(tmp_path):
    db_path, _, _ = build_db(tmp_path)
    return db_path


def test_query_sql_reads_attached_rt_db_without_breaking_static_queries(
    tmp_path, static_db, monkeypatch
):
    rt_db = tmp_path / "aichi_rt.duckdb"
    _make_rt_db(rt_db)
    monkeypatch.setattr(config, "RT_DB_PATH", rt_db)

    rt_count = tools.query_sql(
        "SELECT count(*) AS n FROM rt_db.rt_stop_time_updates", db_path=static_db
    )
    assert rt_count["columns"] == ["n"]
    assert rt_count["rows"] == [{"n": 2}]

    joined = tools.query_sql(
        """
        SELECT u.trip_id, u.stop_id, s.stop_name
        FROM rt_db.rt_stop_time_updates u
        JOIN stops_current s ON s.feed_key = u.feed_key AND s.stop_id = u.stop_id
        WHERE u.captured_at = TIMESTAMPTZ '2026-12-17 00:00:30+00'
        """,
        db_path=static_db,
    )
    assert joined["rows"] == [{"trip_id": "T1", "stop_id": "S1", "stop_name": "テスト駅"}]

    desc = tools.query_sql("DESCRIBE rt_db.rt_stop_time_updates", db_path=static_db)
    assert "column_name" in desc["columns"]
    assert "trip_id" in [row["column_name"] for row in desc["rows"]]

    text, is_error = tools.execute_tool(
        "query_sql", {"sql": "SELECT count(*) AS n FROM rt_db.rt_alerts"}, db_path=static_db
    )
    assert is_error is False
    assert json.loads(text)["rows"] == [{"n": 0}]

    # Static queries and tools continue to work while rt_db is attached.
    assert tools.query_sql("SELECT count(*) AS n FROM stops_typed", db_path=static_db)["rows"] == [
        {"n": 3}
    ]
    assert tools.list_routes(FEED_KEY, db_path=static_db)[0]["route_id"] == "R1"

    # The SQL guard still blocks file/network functions even with RT attached.
    with pytest.raises(ValueError, match="forbidden"):
        tools.query_sql("SELECT * FROM read_parquet('data/rt/*.parquet')", db_path=static_db)


def test_rt_attach_is_skipped_when_rt_db_missing(tmp_path, static_db, monkeypatch):
    monkeypatch.setattr(config, "RT_DB_PATH", tmp_path / "missing_rt.duckdb")

    assert tools.query_sql("SELECT count(*) AS n FROM stops_typed", db_path=static_db) == {
        "columns": ["n"],
        "rows": [{"n": 3}],
        "row_count": 1,
        "truncated": False,
    }
    assert tools.list_routes(FEED_KEY, db_path=static_db)[0]["feed_key"] == FEED_KEY
    deps = tools.departures_at_stop(FEED_KEY, "S1", service_date=SERVICE_DATE, db_path=static_db)
    assert [d["trip_id"] for d in deps["departures"]] == ["T1", "T2"]

    text, is_error = tools.execute_tool(
        "query_sql", {"sql": "SELECT * FROM rt_db.rt_stop_time_updates"}, db_path=static_db
    )
    assert is_error is True
    assert "rt_db" in json.loads(text)["error"]


def test_static_db_is_not_attached_as_rt_db_against_itself(static_db, monkeypatch):
    monkeypatch.setattr(config, "RT_DB_PATH", static_db)
    res = tools.query_sql("SELECT count(*) AS n FROM stops_typed", db_path=static_db)
    assert res["rows"] == [{"n": 3}]
