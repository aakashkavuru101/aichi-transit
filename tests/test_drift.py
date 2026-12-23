"""Offline tests for static and GTFS-RT drift reports."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import duckdb
import pytest

from aichi_transit.quality import rt_drift_report, static_drift_report
from tests.helpers import FEED_KEY, VERSION_A, build_db

OTHER_FEED = "othercity__bus"


def _build_rt_db(path):
    con = duckdb.connect(path.as_posix())
    con.execute(
        """
        CREATE TABLE rt_stop_time_updates (
            feed_key VARCHAR,
            captured_at TIMESTAMPTZ,
            trip_id VARCHAR,
            route_id VARCHAR,
            stop_id VARCHAR,
            start_date VARCHAR,
            arrival_delay BIGINT,
            departure_delay BIGINT,
            arrival_time BIGINT,
            departure_time BIGINT,
            arrival_uncertainty BIGINT,
            departure_uncertainty BIGINT
        )
        """
    )
    con.execute(
        """
        CREATE TABLE rt_trip_updates (
            feed_key VARCHAR,
            captured_at TIMESTAMPTZ,
            trip_id VARCHAR,
            route_id VARCHAR,
            start_date VARCHAR,
            delay BIGINT
        )
        """
    )
    con.execute(
        """
        CREATE TABLE rt_vehicle_positions (
            feed_key VARCHAR,
            captured_at TIMESTAMPTZ,
            vehicle_id VARCHAR,
            latitude DOUBLE,
            longitude DOUBLE
        )
        """
    )
    con.execute(
        """
        CREATE TABLE rt_alerts (
            feed_key VARCHAR,
            captured_at TIMESTAMPTZ,
            entity_id VARCHAR,
            header_text VARCHAR
        )
        """
    )
    con.execute(
        """
        INSERT INTO rt_stop_time_updates VALUES
          (?, '2026-12-17 00:00:00+00', 'T1', NULL, 'S1', '20261217',
           NULL, NULL, 1000, NULL, 60, NULL),
          (?, '2026-12-17 00:00:30+00', 'T1', NULL, 'S2', NULL,
           NULL, NULL, 1100, 1100, NULL, NULL),
          (?, '2026-12-17 00:01:00+00', 'T2', 'R1', NULL, '20261217',
           NULL, NULL, NULL, 1200, NULL, NULL),
          (?, '2026-12-17 00:01:00+00', 'T3', 'R1', NULL, NULL,
           NULL, NULL, NULL, NULL, NULL, NULL)
        """,
        [FEED_KEY, FEED_KEY, OTHER_FEED, OTHER_FEED],
    )
    con.execute(
        """
        INSERT INTO rt_trip_updates VALUES
          (?, '2026-12-17 00:00:00+00', 'T1', 'R1', '20261217', NULL),
          (?, '2026-12-17 00:01:00+00', 'T2', 'R2', NULL, NULL)
        """,
        [FEED_KEY, OTHER_FEED],
    )
    con.execute(
        """
        INSERT INTO rt_vehicle_positions VALUES
          (?, '2026-12-17 00:00:30+00', 'V1', 35.0, 136.8)
        """,
        [FEED_KEY],
    )
    con.execute(
        """
        INSERT INTO rt_alerts VALUES
          (?, '2026-12-17 00:01:00+00', 'a1', '遅延')
        """,
        [OTHER_FEED],
    )
    con.close()


def test_static_drift_report_counts_versions_and_is_json_serializable(tmp_path):
    db_path, _, _ = build_db(tmp_path)
    report = static_drift_report(db_path)

    assert report["table_row_counts"] == {
        "stops_current": 3,
        "routes_current": 1,
        "trips_current": 3,
        "stop_times_current": 9,
        "service_active_dates": 31,
    }
    assert report["stops_current_count"] == 3
    assert report["feeds_count"] == 1
    assert report["feed_version_count"] == 1
    info = report["current_versions"][FEED_KEY]
    assert info["version"] == VERSION_A
    assert info["sha256"] == "x"
    assert isinstance(info["downloaded_at"], str) and info["downloaded_at"]
    assert json.loads(json.dumps(report, ensure_ascii=False)) == report

    # Newest downloaded_at wins for rid='current'; prev_n rows are ignored.
    con = duckdb.connect(db_path.as_posix())
    con.execute(
        "INSERT INTO feed_versions (feed_key, version, rid, sha256, downloaded_at) VALUES "
        "(?, ?, ?, ?, ?), (?, ?, ?, ?, ?)",
        [
            FEED_KEY,
            "cccccccccccc",
            "current",
            "y",
            "2030-01-01 00:00:00",
            FEED_KEY,
            "bbbbbbbbbbbb",
            "prev_1",
            "p",
            "2031-01-01 00:00:00",
        ],
    )
    con.close()
    updated = static_drift_report(db_path)
    assert updated["feed_version_count"] == 3
    latest = updated["current_versions"][FEED_KEY]
    assert latest["version"] == "cccccccccccc"
    assert latest["sha256"] == "y"
    assert latest["downloaded_at"] == "2030-01-01T00:00:00+00:00"


def test_static_drift_report_missing_db_raises_and_missing_tables_degrade(tmp_path):
    with pytest.raises(FileNotFoundError):
        static_drift_report(tmp_path / "missing.duckdb")

    empty = tmp_path / "empty.duckdb"
    con = duckdb.connect(empty.as_posix())
    con.execute("CREATE TABLE placeholder (x INTEGER)")
    con.close()
    report = static_drift_report(empty)
    assert report["feeds_count"] == 0
    assert report["stops_current_count"] == 0
    assert all(count == 0 for count in report["table_row_counts"].values())
    assert report["feed_version_count"] == 0
    assert report["current_versions"] == {}
    assert report["notes"]
    json.dumps(report, ensure_ascii=False)


def test_rt_drift_report_coverage_and_warnings(tmp_path):
    rt_db = tmp_path / "rt.duckdb"
    _build_rt_db(rt_db)
    report = rt_drift_report(rt_db, now=datetime(2026, 12, 17, 1, 0, tzinfo=UTC))

    assert report["table_row_counts"] == {
        "rt_trip_updates": 2,
        "rt_stop_time_updates": 4,
        "rt_vehicle_positions": 1,
        "rt_alerts": 1,
    }
    assert report["captured_at"] == {
        "first": "2026-12-17T00:00:00+00:00",
        "last": "2026-12-17T00:01:00+00:00",
    }
    assert report["per_feed_counts"][FEED_KEY] == {
        "total": 4,
        "rt_trip_updates": 1,
        "rt_stop_time_updates": 2,
        "rt_vehicle_positions": 1,
        "rt_alerts": 0,
        "last_captured_at": "2026-12-17T00:00:30+00:00",
    }
    assert report["per_feed_counts"][OTHER_FEED] == {
        "total": 4,
        "rt_trip_updates": 1,
        "rt_stop_time_updates": 2,
        "rt_vehicle_positions": 0,
        "rt_alerts": 1,
        "last_captured_at": "2026-12-17T00:01:00+00:00",
    }

    stu = report["coverage"]["rt_stop_time_updates"]
    assert stu["row_count"] == 4
    assert stu["fields"]["arrival_delay"] == {"non_null": 0, "fraction": 0.0}
    assert stu["fields"]["departure_delay"] == {"non_null": 0, "fraction": 0.0}
    assert stu["fields"]["arrival_time"] == {"non_null": 2, "fraction": 0.5}
    assert stu["fields"]["departure_time"] == {"non_null": 2, "fraction": 0.5}
    assert stu["fields"]["stop_id"] == {"non_null": 2, "fraction": 0.5}
    assert stu["fields"]["route_id"] == {"non_null": 2, "fraction": 0.5}
    assert stu["fields"]["start_date"] == {"non_null": 2, "fraction": 0.5}
    assert stu["fields"]["arrival_uncertainty"] == {"non_null": 1, "fraction": 0.25}
    assert stu["fields"]["departure_uncertainty"] == {"non_null": 0, "fraction": 0.0}

    tu = report["coverage"]["rt_trip_updates"]
    assert tu["row_count"] == 2
    assert tu["fields"]["delay"] == {"non_null": 0, "fraction": 0.0}
    assert tu["fields"]["start_date"] == {"non_null": 1, "fraction": 0.5}
    assert tu["fields"]["route_id"] == {"non_null": 2, "fraction": 1.0}

    warnings = report["warnings"]
    for message in (
        "rt_stop_time_updates.arrival_delay has zero coverage (0/4 rows)",
        "rt_stop_time_updates.departure_delay has zero coverage (0/4 rows)",
        "rt_stop_time_updates.departure_uncertainty has zero coverage (0/4 rows)",
        "rt_trip_updates.delay has zero coverage (0/2 rows)",
        f"feed {FEED_KEY}: rt_stop_time_updates.route_id missing for all 2 rows",
        f"feed {OTHER_FEED}: rt_stop_time_updates.stop_id missing for all 2 rows",
    ):
        assert message in warnings
    assert not any("no recent observations" in message for message in warnings)
    assert json.loads(json.dumps(report, ensure_ascii=False)) == report

    stale = rt_drift_report(rt_db, now=datetime(2026, 12, 19, tzinfo=UTC))
    assert any("no recent observations" in message for message in stale["warnings"])


def test_rt_drift_report_missing_db_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        rt_drift_report(tmp_path / "missing.duckdb")


def test_rt_drift_report_missing_tables_and_columns_degrade(tmp_path):
    rt_db = tmp_path / "partial.duckdb"
    con = duckdb.connect(rt_db.as_posix())
    con.execute(
        "CREATE TABLE rt_trip_updates (feed_key VARCHAR, captured_at TIMESTAMPTZ, route_id VARCHAR)"
    )
    con.execute(
        "INSERT INTO rt_trip_updates VALUES (?, '2026-12-16 23:59:00+00', 'R1')",
        [FEED_KEY],
    )
    con.execute(
        "CREATE TABLE rt_alerts (feed_key VARCHAR, captured_at TIMESTAMPTZ, entity_id VARCHAR)"
    )
    con.execute(
        "INSERT INTO rt_alerts VALUES (?, '2026-12-17 00:00:00+00', 'a1')",
        [FEED_KEY],
    )
    con.close()

    report = rt_drift_report(rt_db, now=datetime(2026, 12, 17, 0, 5, tzinfo=UTC))
    assert report["table_row_counts"] == {
        "rt_trip_updates": 1,
        "rt_stop_time_updates": 0,
        "rt_vehicle_positions": 0,
        "rt_alerts": 1,
    }
    assert report["captured_at"] == {
        "first": "2026-12-16T23:59:00+00:00",
        "last": "2026-12-17T00:00:00+00:00",
    }
    assert report["coverage"]["rt_stop_time_updates"]["row_count"] == 0
    assert all(
        field["non_null"] == 0
        for field in report["coverage"]["rt_stop_time_updates"]["fields"].values()
    )
    assert report["coverage"]["rt_trip_updates"]["row_count"] == 1
    assert report["coverage"]["rt_trip_updates"]["fields"]["delay"]["non_null"] == 0
    assert report["coverage"]["rt_trip_updates"]["fields"]["start_date"]["non_null"] == 0
    assert report["coverage"]["rt_trip_updates"]["fields"]["route_id"]["non_null"] == 1
    assert "rt_stop_time_updates not found" in report["notes"]
    assert "rt_vehicle_positions not found" in report["notes"]
    assert "rt_trip_updates missing column delay" in report["notes"]
    assert any(
        "rt_trip_updates.delay has zero coverage" in message for message in report["warnings"]
    )
    assert not any("no recent observations" in message for message in report["warnings"])
    assert json.loads(json.dumps(report, ensure_ascii=False)) == report
