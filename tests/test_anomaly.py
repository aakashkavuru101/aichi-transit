"""Offline tests for Model A2 baseline: delay and headway robust z-scores."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import duckdb
import polars as pl
import pytest

from aichi_transit.models.anomaly import (
    add_robust_z,
    apply_robust_baseline,
    fit_robust_baseline,
    load_predicted_arrivals,
    load_stop_time_delays,
    score_delays,
    score_headways,
    summarize_scores,
)
from tests.helpers import FEED_KEY, build_db


def test_score_delays_flags_robust_outlier_per_feed_stop_hour():
    rows = [
        {"feed_key": "f1", "stop_id": "S1", "hour_of_day": 7, "delay_sec": v}
        for v in [0, 10, 20, -10, 5, 1000]
    ]
    rows += [
        {"feed_key": "f2", "stop_id": "S2", "hour_of_day": 7, "delay_sec": 0} for _ in range(6)
    ]
    # Small group: n=2 < min_group=5, falls back to feed f1 stats without error.
    rows += [{"feed_key": "f1", "stop_id": "S3", "hour_of_day": 7, "delay_sec": v} for v in [5, 0]]
    df = pl.DataFrame(rows)
    scored = score_delays(df, min_group=5, threshold=3.5)
    assert scored.height == len(rows)
    assert {"baseline_median", "baseline_mad", "robust_z", "is_anomaly"} <= set(scored.columns)

    flagged = scored.filter(pl.col("is_anomaly"))
    assert flagged.height == 1
    row = flagged.row(0, named=True)
    assert row["feed_key"] == "f1" and row["stop_id"] == "S1"
    assert row["delay_sec"] == 1000
    assert row["robust_z"] > 3.5
    assert scored.filter(pl.col("feed_key") == "f2").filter(pl.col("is_anomaly")).height == 0


def test_score_delays_coalesces_delay_columns_and_handles_empty():
    df = pl.DataFrame(
        {
            "feed_key": ["f1"] * 5,
            "stop_id": ["S1"] * 5,
            "hour_of_day": [7] * 5,
            "arrival_delay": [0, 10, 20, -10, 5],
            "departure_delay": [None, None, None, None, None],
        }
    )
    scored = score_delays(df)
    assert "delay_sec" in scored.columns
    assert scored.filter(pl.col("is_anomaly")).height == 0

    empty = pl.DataFrame(
        schema={
            "feed_key": pl.String,
            "stop_id": pl.String,
            "hour_of_day": pl.Int32,
            "delay_sec": pl.Float64,
        }
    )
    scored_empty = score_delays(empty)
    assert scored_empty.height == 0
    assert {"baseline_median", "baseline_mad", "robust_z", "is_anomaly"} <= set(
        scored_empty.columns
    )
    summary = summarize_scores(scored_empty)
    assert summary == {"observations": 0, "anomalies": 0, "anomaly_rate": None, "by_feed": {}}
    with pytest.raises(ValueError):
        add_robust_z(pl.DataFrame({"x": [1]}), "missing")


def test_score_headways_computes_diff_and_flags_bunching_deviation():
    base = int(datetime(2026, 12, 17, 9, 0, tzinfo=ZoneInfo("Asia/Tokyo")).timestamp())
    headways = [30, 32, 28, 31, 29, 300]
    arrivals = [base]
    for hw in headways:
        arrivals.append(arrivals[-1] + hw)
    events = pl.DataFrame(
        {
            "feed_key": [FEED_KEY] * len(arrivals),
            "route_id": ["R1"] * len(arrivals),
            "direction_id": ["0"] * len(arrivals),
            "stop_id": ["S1"] * len(arrivals),
            "start_date": ["20261217"] * len(arrivals),
            "trip_id": [f"T{i}" for i in range(len(arrivals))],
            "predicted_arrival": arrivals,
        }
    )
    scored = score_headways(events, min_group=5, threshold=3.5)
    assert scored.height == 6  # one headway per event after the first
    assert {row["hour_of_day"] for row in scored.select("hour_of_day").to_dicts()} == {9}
    flagged = scored.filter(pl.col("is_anomaly"))
    assert flagged.height == 1
    row = flagged.row(0, named=True)
    assert row["headway_sec"] == 300
    assert row["robust_z"] > 3.5
    summary = summarize_scores(scored)
    assert summary["observations"] == 6
    assert summary["anomalies"] == 1
    assert summary["by_feed"][FEED_KEY]["anomalies"] == 1
    assert summary["by_feed"][FEED_KEY]["observations"] == 6
    assert summary["anomaly_rate"] == pytest.approx(1 / 6)

    empty = pl.DataFrame(
        schema={
            "feed_key": pl.String,
            "route_id": pl.String,
            "direction_id": pl.String,
            "stop_id": pl.String,
            "start_date": pl.String,
            "predicted_arrival": pl.Int64,
        }
    )
    scored_empty = score_headways(empty)
    assert scored_empty.height == 0
    assert {"headway_sec", "robust_z", "is_anomaly"} <= set(scored_empty.columns)
    with pytest.raises(ValueError, match="missing headway columns"):
        score_headways(pl.DataFrame({"feed_key": ["f1"]}))


def _make_rt_db(rt_db_path):
    con = duckdb.connect(rt_db_path.as_posix())
    con.execute(
        """
        CREATE TABLE rt_stop_time_updates (
            feed_key VARCHAR,
            captured_at TIMESTAMPTZ,
            trip_id VARCHAR,
            route_id VARCHAR,
            direction_id VARCHAR,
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
          ('testcity__bus', '2026-12-17 00:00:00+00', 'T1', 'R1', NULL, 'S1', 1,
           50, 60, NULL, NULL, '20261217', '07:00:00', 'e1'),
          ('testcity__bus', '2026-12-17 00:00:30+00', 'T1', 'R1', NULL, 'S1', 1,
           100, 120, NULL, NULL, '20261217', '07:00:00', 'e2'),
          ('testcity__bus', '2026-12-17 00:00:30+00', 'T2', 'R1', NULL, 'S1', 1,
           -30, NULL, NULL, NULL, '20261217', '25:10:00', 'e3')
        """
    )
    con.close()


def test_load_stop_time_delays_joins_schedule_and_dedupes_latest(tmp_path):
    static_db, _, _ = build_db(tmp_path)
    rt_db = tmp_path / "rt.duckdb"
    _make_rt_db(rt_db)
    df = load_stop_time_delays(rt_db, static_db)
    assert df.height == 2
    by_trip = {row["trip_id"]: row for row in df.to_dicts()}
    t1 = by_trip["T1"]
    assert t1["delay_sec"] == 120  # latest snapshot wins over earlier 60
    assert t1["scheduled_departure_sec"] == 25200
    assert t1["hour_of_day"] == 7
    t2 = by_trip["T2"]
    assert t2["delay_sec"] == -30
    assert t2["scheduled_departure_sec"] == 90600
    assert t2["hour_of_day"] == 1  # 25:10 is hour 1 of the next day
    scored = score_delays(df)
    assert scored.height == 2


def test_load_stop_time_delays_derives_delay_from_predicted_absolute_times(tmp_path):
    static_db, _, _ = build_db(tmp_path)
    rt_db = tmp_path / "rt_derived.duckdb"
    con = duckdb.connect(rt_db.as_posix())
    con.execute(
        """
        CREATE TABLE rt_stop_time_updates (
            feed_key VARCHAR, captured_at TIMESTAMPTZ, trip_id VARCHAR,
            route_id VARCHAR, direction_id VARCHAR, stop_id VARCHAR,
            stop_sequence BIGINT, arrival_delay BIGINT, departure_delay BIGINT,
            arrival_time BIGINT, departure_time BIGINT,
            start_date VARCHAR, start_time VARCHAR, entity_id VARCHAR
        )
        """
    )
    midnight_18 = int(datetime(2026, 12, 18, 0, 0, tzinfo=ZoneInfo("Asia/Tokyo")).timestamp())
    # T1 07:00 S1 departure: +45 s; arrival-only fallback S2 07:15: -30 s.
    # T2 25:10 S1 departure: 25:10 belongs to service date Dec 18, +120 s.
    rows = [
        {
            "feed_key": FEED_KEY,
            "captured_at": "2026-12-17 23:00:00+00",
            "trip_id": "T1",
            "stop_id": "S1",
            "stop_sequence": 1,
            "arrival_time": None,
            "departure_time": midnight_18 + 25200 + 45,
            "entity_id": "e1",
        },
        {
            "feed_key": FEED_KEY,
            "captured_at": "2026-12-17 23:00:00+00",
            "trip_id": "T1",
            "stop_id": "S2",
            "stop_sequence": 2,
            "arrival_time": midnight_18 + 26100 - 30,
            "departure_time": None,
            "entity_id": "e2",
        },
        {
            "feed_key": FEED_KEY,
            "captured_at": "2026-12-18 15:30:00+00",
            "trip_id": "T2",
            "stop_id": "S1",
            "stop_sequence": 1,
            "arrival_time": None,
            "departure_time": midnight_18 + 90600 + 120,
            "entity_id": "e3",
        },
    ]
    con.executemany(
        """
        INSERT INTO rt_stop_time_updates (
            feed_key, captured_at, trip_id, route_id, direction_id, stop_id,
            stop_sequence, arrival_delay, departure_delay, arrival_time,
            departure_time, start_date, start_time, entity_id
        ) VALUES (?, ?, ?, NULL, NULL, ?, ?, NULL, NULL, ?, ?, NULL, NULL, ?)
        """,
        [
            (
                r["feed_key"],
                r["captured_at"],
                r["trip_id"],
                r["stop_id"],
                r["stop_sequence"],
                r["arrival_time"],
                r["departure_time"],
                r["entity_id"],
            )
            for r in rows
        ],
    )
    con.close()

    df = load_stop_time_delays(rt_db, static_db)
    assert df.height == 3
    by_key = {(r["trip_id"], r["stop_id"]): r for r in df.to_dicts()}
    assert by_key[("T1", "S1")]["delay_sec"] == 45
    assert by_key[("T1", "S2")]["delay_sec"] == -30
    assert by_key[("T2", "S1")]["delay_sec"] == 120
    assert {r["service_date"] for r in df.to_dicts()} == {"2026-12-18"}
    assert by_key[("T1", "S1")]["hour_of_day"] == 7
    assert by_key[("T1", "S1")]["scheduled_departure_sec"] == 25200
    assert by_key[("T2", "S1")]["hour_of_day"] == 1
    scored = score_delays(df, min_group=2, threshold=3.5)
    assert scored.height == 3


def test_load_predicted_arrivals_dedupes_latest_and_skips_null_stop(tmp_path):
    rt_db = tmp_path / "rt.duckdb"
    con = duckdb.connect(rt_db.as_posix())
    con.execute(
        """
        CREATE TABLE rt_stop_time_updates (
            feed_key VARCHAR, captured_at TIMESTAMPTZ, trip_id VARCHAR,
            route_id VARCHAR, direction_id VARCHAR, start_date VARCHAR,
            stop_id VARCHAR, stop_sequence BIGINT,
            arrival_time BIGINT, departure_time BIGINT
        )
        """
    )
    con.execute(
        """
        INSERT INTO rt_stop_time_updates VALUES
          ('f1', '2026-12-17 00:00:00+00', 'T1', 'R1', '0', '20261217', 'S1', 1, 100, NULL),
          ('f1', '2026-12-17 00:00:30+00', 'T1', 'R1', '0', '20261217', 'S1', 1, 200, NULL),
          ('f1', '2026-12-17 00:00:30+00', 'T2', 'R1', '0', '20261217', NULL, 1, 300, NULL),
          ('f1', '2026-12-17 00:00:30+00', 'T3', 'R1', '0', '20261217', 'S2', 2, NULL, 400)
        """
    )
    con.close()
    df = load_predicted_arrivals(rt_db, static_db_path=None)
    assert df.height == 2
    by_trip = {row["trip_id"]: row for row in df.to_dicts()}
    assert by_trip["T1"]["predicted_arrival"] == 200
    assert by_trip["T3"]["predicted_arrival"] == 400
    assert "T2" not in by_trip


def test_load_predicted_arrivals_enriches_stop_route_and_service_date(tmp_path):
    static_db, _, _ = build_db(tmp_path)
    rt_db = tmp_path / "rt_enrich.duckdb"
    con = duckdb.connect(rt_db.as_posix())
    con.execute(
        """
        CREATE TABLE rt_stop_time_updates (
            feed_key VARCHAR, captured_at TIMESTAMPTZ, trip_id VARCHAR,
            route_id VARCHAR, direction_id VARCHAR, start_date VARCHAR,
            stop_id VARCHAR, stop_sequence BIGINT,
            arrival_time BIGINT, departure_time BIGINT
        )
        """
    )
    midnight_17 = int(datetime(2026, 12, 17, 0, 0, tzinfo=ZoneInfo("Asia/Tokyo")).timestamp())
    # Owariasahi-style row: no stop_id/route_id/start_date, only sequence + arrival.
    con.execute(
        "INSERT INTO rt_stop_time_updates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            FEED_KEY,
            "2026-12-16 23:00:00+00",
            "T1",
            None,
            "0",
            None,
            None,
            1,
            midnight_17 + 25200 + 45,
            None,
        ],
    )
    # 25:10 overnight trip must map to service date 2026-12-17, not 2026-12-18.
    con.execute(
        "INSERT INTO rt_stop_time_updates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            FEED_KEY,
            "2026-12-17 15:30:00+00",
            "T2",
            None,
            "0",
            None,
            None,
            1,
            midnight_17 + 90600 + 120,
            None,
        ],
    )
    con.close()

    df = load_predicted_arrivals(rt_db, static_db)
    assert df.height == 2
    by_trip = {row["trip_id"]: row for row in df.to_dicts()}
    assert by_trip["T1"]["stop_id"] == "S1"
    assert by_trip["T1"]["route_id"] == "R1"
    assert by_trip["T1"]["service_date"] == "2026-12-17"
    assert by_trip["T2"]["service_date"] == "2026-12-17"


def test_fit_and_apply_robust_baseline_uses_train_stats_and_fallbacks():
    train_rows = (
        [
            {"feed_key": "f1", "stop_id": "S1", "hour_of_day": 7, "delay_sec": float(v)}
            for v in [0, 20, 40, 60, 80]
        ]
        + [
            {"feed_key": "f1", "stop_id": "S2", "hour_of_day": 7, "delay_sec": 100.0}
            for _ in range(5)
        ]
        + [
            {"feed_key": "f1", "stop_id": "S4", "hour_of_day": 7, "delay_sec": float(v)}
            for v in [5, 6]
        ]
        + [
            {"feed_key": "f2", "stop_id": "S1", "hour_of_day": 7, "delay_sec": 0.0}
            for _ in range(5)
        ]
    )
    train = pl.DataFrame(train_rows)
    baseline = fit_robust_baseline(train, "delay_sec", min_group=5)
    assert {
        "level",
        "feed_key",
        "stop_id",
        "hour_of_day",
        "median",
        "mad",
        "std",
        "n",
    } <= set(baseline.columns)

    group_rows = baseline.filter(pl.col("level") == "group")
    # S4 has only n=2 < min_group=5; f2's only group has n=5 and is kept.
    assert ("f1", "S4", 7) not in set(
        zip(
            group_rows["feed_key"].to_list(),
            group_rows["stop_id"].to_list(),
            group_rows["hour_of_day"].to_list(),
            strict=True,
        )
    )
    s1 = group_rows.filter((pl.col("feed_key") == "f1") & (pl.col("stop_id") == "S1")).row(
        0, named=True
    )
    assert s1["median"] == 40.0
    assert s1["mad"] == 20.0
    assert s1["n"] == 5

    feed_f1 = baseline.filter((pl.col("level") == "feed") & (pl.col("feed_key") == "f1")).row(
        0, named=True
    )
    assert feed_f1["median"] == 70.0  # median of 12 f1 rows
    assert feed_f1["mad"] == 30.0
    assert feed_f1["n"] == 12
    global_row = baseline.filter((pl.col("level") == "feed") & (pl.col("feed_key") == "_all")).row(
        0, named=True
    )
    assert global_row["median"] == 20.0
    assert global_row["mad"] == 20.0
    assert global_row["n"] == 17

    test = pl.DataFrame(
        [
            {"feed_key": "f1", "stop_id": "S1", "hour_of_day": 7, "delay_sec": 50.0},
            {"feed_key": "f1", "stop_id": "S2", "hour_of_day": 7, "delay_sec": 105.0},
            {"feed_key": "f1", "stop_id": "S3", "hour_of_day": 7, "delay_sec": 300.0},
            {"feed_key": "f1", "stop_id": "S4", "hour_of_day": 7, "delay_sec": 5.0},
            {"feed_key": "f9", "stop_id": "S1", "hour_of_day": 7, "delay_sec": 300.0},
        ]
    )
    scored = apply_robust_baseline(test, baseline, "delay_sec", min_group=5, threshold=3.5)
    assert scored.height == test.height
    rows = scored.to_dicts()
    # Seen group: uses train group median/MAD, not the test row's own value.
    assert rows[0]["baseline_median"] == 40.0
    assert rows[0]["baseline_mad"] == 20.0
    assert rows[0]["is_anomaly"] is False
    # MAD=0 -> std=0 -> scale 1.0 fallback; z = 5.0.
    assert rows[1]["baseline_median"] == 100.0
    assert rows[1]["baseline_mad"] == 0.0
    assert rows[1]["robust_z"] == pytest.approx(5.0)
    assert rows[1]["is_anomaly"] is True
    # Unseen stop S3 and low-count stop S4 fall back to TRAIN feed-level stats.
    assert rows[2]["baseline_median"] == 70.0
    assert rows[2]["baseline_mad"] == 30.0
    assert abs(rows[2]["robust_z"]) > 3.5
    assert rows[2]["is_anomaly"] is True
    assert rows[3]["baseline_median"] == 70.0
    assert rows[3]["baseline_mad"] == 30.0
    assert rows[3]["is_anomaly"] is False
    # Unseen feed falls back to the global TRAIN row.
    assert rows[4]["baseline_median"] == 20.0
    assert rows[4]["baseline_mad"] == 20.0
    assert rows[4]["is_anomaly"] is True


def test_apply_robust_baseline_mad_zero_falls_back_to_std_then_one():
    train = pl.DataFrame(
        [
            {
                "feed_key": "f1",
                "stop_id": "S2",
                "hour_of_day": 8,
                "delay_sec": float(v),
            }
            for v in [100, 100, 100, 100, 100, 110]
        ]
    )
    baseline = fit_robust_baseline(train, "delay_sec", min_group=5)
    test = pl.DataFrame([{"feed_key": "f1", "stop_id": "S2", "hour_of_day": 8, "delay_sec": 120.0}])
    scored = apply_robust_baseline(test, baseline, "delay_sec", min_group=5)
    row = scored.row(0, named=True)
    expected_std = train["delay_sec"].std()
    assert row["baseline_median"] == 100.0
    assert row["baseline_mad"] == 0.0
    assert expected_std is not None and expected_std > 0
    assert row["robust_z"] == pytest.approx(20.0 / expected_std, abs=1e-4)
    assert row["is_anomaly"] is True


def test_add_robust_z_matches_fit_apply_and_handles_empty_or_no_feed_key():
    df = pl.DataFrame(
        [
            {"feed_key": "f1", "stop_id": "S1", "hour_of_day": 7, "delay_sec": float(v)}
            for v in [0, 10, 20, -10, 5, 1000]
        ]
        + [
            {"feed_key": "f1", "stop_id": "S3", "hour_of_day": 7, "delay_sec": float(v)}
            for v in [5, 0]
        ]
    )
    baseline = fit_robust_baseline(df, "delay_sec", min_group=5)
    via_parts = apply_robust_baseline(df, baseline, "delay_sec", min_group=5)
    via_add = add_robust_z(df, "delay_sec", min_group=5)
    assert via_add.equals(via_parts)

    no_feed = pl.DataFrame(
        {
            "stop_id": ["S1"] * 5,
            "hour_of_day": [7] * 5,
            "delay_sec": [0.0, 10.0, 20.0, 30.0, 40.0],
        }
    )
    global_scored = add_robust_z(no_feed, "delay_sec", group_cols=("stop_id", "hour_of_day"))
    assert global_scored["baseline_median"].to_list() == [20.0] * 5
    assert global_scored["baseline_mad"].to_list() == [10.0] * 5

    empty = pl.DataFrame(
        schema={
            "feed_key": pl.String,
            "stop_id": pl.String,
            "hour_of_day": pl.Int32,
            "delay_sec": pl.Float64,
        }
    )
    empty_baseline = fit_robust_baseline(empty, "delay_sec")
    assert empty_baseline.height == 0
    assert {
        "level",
        "feed_key",
        "stop_id",
        "hour_of_day",
        "median",
        "mad",
        "std",
        "n",
    } <= set(empty_baseline.columns)
    empty_scored = apply_robust_baseline(empty, empty_baseline, "delay_sec")
    assert empty_scored.height == 0
    assert {"baseline_median", "baseline_mad", "robust_z", "is_anomaly"} <= set(
        empty_scored.columns
    )
    no_baseline = apply_robust_baseline(
        no_feed,
        pl.DataFrame(),
        "delay_sec",
        group_cols=("stop_id", "hour_of_day"),
    )
    assert no_baseline["robust_z"].null_count() == 5
    assert not any(no_baseline["is_anomaly"].to_list())
