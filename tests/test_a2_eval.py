"""Offline tests for Model A2 evaluation helpers (Wilson CI, rolling validation, alerts)."""

from __future__ import annotations

from datetime import UTC, datetime

import duckdb
import polars as pl
import pytest

from aichi_transit.models.a2_eval import (
    ROLLING_COLUMNS,
    alert_summary,
    load_unique_alerts,
    rolling_delay_validation,
    summarize_scores_with_ci,
    wilson_interval,
)

DATES = ["2026-12-17", "2026-12-18", "2026-12-19"]


def _rolling_frame() -> pl.DataFrame:
    rows = []
    for date in DATES:
        for value in [0, 10, 20, 30, 40, 50]:
            rows.append(
                {
                    "feed_key": "f1",
                    "stop_id": "S1",
                    "hour_of_day": 8,
                    "service_date": date,
                    "delay_sec": float(value),
                }
            )
        if date == "2026-12-19":
            rows.append(
                {
                    "feed_key": "f1",
                    "stop_id": "S1",
                    "hour_of_day": 8,
                    "service_date": date,
                    "delay_sec": 500.0,
                }
            )
        for _ in range(6):
            rows.append(
                {
                    "feed_key": "f2",
                    "stop_id": "S1",
                    "hour_of_day": 8,
                    "service_date": date,
                    "delay_sec": 10.0,
                }
            )
    return pl.DataFrame(rows)


def test_wilson_interval_edge_cases_and_bounds():
    assert wilson_interval(0, 0) == {"lo": None, "hi": None}
    zero = wilson_interval(0, 10)
    assert zero["lo"] == 0.0
    assert 0.0 < zero["hi"] < 0.3
    full = wilson_interval(10, 10)
    assert full["hi"] == 1.0
    assert 0.7 < full["lo"] < 1.0
    half = wilson_interval(5, 10)
    # Known Wilson 95% interval for 5/10 is roughly (0.2366, 0.7634).
    assert half["lo"] == pytest.approx(0.2366, abs=1e-3)
    assert half["hi"] == pytest.approx(0.7634, abs=1e-3)
    assert half["lo"] < 0.5 < half["hi"]
    wide = wilson_interval(5, 10, z=2.576)
    assert wide["lo"] < half["lo"] and wide["hi"] > half["hi"]
    for successes in range(11):
        interval = wilson_interval(successes, 10)
        assert 0.0 <= interval["lo"] <= successes / 10 <= interval["hi"] <= 1.0
    with pytest.raises(ValueError):
        wilson_interval(-1, 10)
    with pytest.raises(ValueError):
        wilson_interval(11, 10)
    with pytest.raises(ValueError):
        wilson_interval(1, 10, z=0)


def test_rolling_delay_validation_flags_day3_outlier_with_train_baseline():
    df = _rolling_frame()
    per_date, summary = rolling_delay_validation(df, min_train_days=2, min_group=5, threshold=3.5)
    assert list(per_date.columns) == list(ROLLING_COLUMNS)
    assert per_date.height == 2  # one row per feed on the single target day
    by_feed = {row["feed_key"]: row for row in per_date.to_dicts()}
    assert set(by_feed) == {"f1", "f2"}
    assert {row["service_date"] for row in per_date.to_dicts()} == {"2026-12-19"}

    f1 = by_feed["f1"]
    assert f1["observations"] == 7
    assert f1["anomalies"] == 1
    assert f1["anomaly_rate"] == pytest.approx(1 / 7)
    f1_ci = wilson_interval(1, 7)
    assert f1["rate_ci_low"] == pytest.approx(f1_ci["lo"])
    assert f1["rate_ci_high"] == pytest.approx(f1_ci["hi"])
    assert f1["rate_ci_low"] < f1["anomaly_rate"] < f1["rate_ci_high"]

    # Constant-delay feed: MAD and std are zero, scale falls back to 1.0, no flags.
    f2 = by_feed["f2"]
    assert f2["observations"] == 6
    assert f2["anomalies"] == 0
    assert f2["anomaly_rate"] == 0.0
    assert f2["rate_ci_low"] == 0.0
    assert f2["rate_ci_high"] > 0.0

    assert summary["n_target_days"] == 1
    assert summary["total_observations"] == 13
    assert summary["total_anomalies"] == 1
    assert summary["overall_rate"] == pytest.approx(1 / 13)
    assert summary["overall_rate_ci95"] == wilson_interval(1, 13)
    assert summary["min_rate"] == pytest.approx(1 / 13)
    assert summary["max_rate"] == pytest.approx(1 / 13)
    assert summary["mean_rate"] == pytest.approx(1 / 13)
    assert set(summary["by_date"]) == {"2026-12-19"}
    day = summary["by_date"]["2026-12-19"]
    assert day["obs"] == 13
    assert day["anomalies"] == 1
    assert day["rate"] == pytest.approx(1 / 13)
    assert day["ci"] == wilson_interval(1, 13)
    assert isinstance(summary["notes"], list)


def test_rolling_delay_validation_uses_only_prior_days():
    df = _rolling_frame()
    original, summary_original = rolling_delay_validation(df, min_train_days=1)
    assert summary_original["n_target_days"] == 2
    assert set(summary_original["by_date"]) == {"2026-12-18", "2026-12-19"}

    # Change day 3 drastically; day 2 scoring must be byte-for-byte unaffected.
    altered = df.with_columns(
        pl.when((pl.col("service_date") == "2026-12-19") & (pl.col("feed_key") == "f1"))
        .then(pl.lit(999.0))
        .otherwise(pl.col("delay_sec"))
        .alias("delay_sec")
    )
    after, summary_after = rolling_delay_validation(altered, min_train_days=1)
    day2_before = original.filter(pl.col("service_date") == "2026-12-18")
    day2_after = after.filter(pl.col("service_date") == "2026-12-18")
    assert day2_before.equals(day2_after)
    assert summary_original["by_date"]["2026-12-18"] == summary_after["by_date"]["2026-12-18"]
    # Day 3 changes as expected (all seven f1 rows become extreme outliers).
    assert summary_after["by_date"]["2026-12-19"]["anomalies"] == 7
    assert (
        summary_after["by_date"]["2026-12-19"]["anomalies"]
        != summary_original["by_date"]["2026-12-19"]["anomalies"]
    )


def test_rolling_delay_validation_handles_short_history_and_missing_columns():
    one_date = pl.DataFrame(
        [
            {
                "feed_key": "f1",
                "stop_id": "S1",
                "hour_of_day": 8,
                "service_date": "2026-12-17",
                "delay_sec": 10.0,
            }
        ]
    )
    per_date, summary = rolling_delay_validation(one_date, min_train_days=2)
    assert per_date.height == 0
    assert list(per_date.columns) == list(ROLLING_COLUMNS)
    assert summary["n_target_days"] == 0
    assert summary["total_observations"] == 0
    assert summary["total_anomalies"] == 0
    assert summary["overall_rate"] is None
    assert summary["overall_rate_ci95"] == {"lo": None, "hi": None}
    assert summary["min_rate"] is None
    assert summary["max_rate"] is None
    assert summary["mean_rate"] is None
    assert summary["by_date"] == {}
    assert summary["notes"]

    two_dates = pl.concat(
        [one_date, one_date.with_columns(pl.lit("2026-12-18").alias("service_date"))]
    )
    empty_frame, summary_two = rolling_delay_validation(two_dates, min_train_days=2)
    assert empty_frame.height == 0
    assert summary_two["n_target_days"] == 0
    assert summary_two["notes"]
    one_target, summary_one = rolling_delay_validation(two_dates, min_train_days=1)
    assert one_target.height == 1
    assert summary_one["n_target_days"] == 1
    assert set(summary_one["by_date"]) == {"2026-12-18"}

    with pytest.raises(ValueError, match="missing required columns"):
        rolling_delay_validation(one_date.drop("service_date"))
    with pytest.raises(ValueError, match="delay_sec"):
        rolling_delay_validation(one_date.drop("delay_sec"))
    with pytest.raises(ValueError, match="group_cols"):
        rolling_delay_validation(one_date, group_cols=())
    with pytest.raises(ValueError, match="min_train_days"):
        rolling_delay_validation(one_date, min_train_days=-1)


def test_rolling_delay_validation_low_data_groups_do_not_crash():
    rows = [
        {
            "feed_key": "tiny",
            "stop_id": "S1",
            "hour_of_day": 8,
            "service_date": date,
            "departure_delay": delay,
            "arrival_delay": delay,
        }
        for date, delay in zip(DATES, [10.0, 20.0, 30.0], strict=True)
    ]
    df = pl.DataFrame(rows).drop("departure_delay")  # only arrival_delay -> fallback
    per_date, summary = rolling_delay_validation(df, min_train_days=2, min_group=5)
    assert per_date.height == 1
    row = per_date.row(0, named=True)
    assert row["feed_key"] == "tiny"
    assert row["observations"] == 1
    assert row["anomalies"] in (0, 1)
    assert summary["n_target_days"] == 1
    assert summary["total_observations"] == 1

    # Pre-coalesced delay_sec path.
    df2 = df.rename({"arrival_delay": "delay_sec"})
    per_date2, summary2 = rolling_delay_validation(df2, min_train_days=2, min_group=5)
    assert per_date2.height == 1
    assert summary2["total_observations"] == 1


def _write_alerts_db(path, rows):
    con = duckdb.connect(path.as_posix())
    con.execute(
        """
        CREATE TABLE rt_alerts (
            feed_key VARCHAR,
            captured_at TIMESTAMPTZ,
            header_timestamp BIGINT,
            entity_id VARCHAR,
            active_periods_json VARCHAR,
            informed_entities_json VARCHAR,
            cause VARCHAR,
            effect VARCHAR,
            severity_level VARCHAR,
            header_text VARCHAR,
            description_text VARCHAR,
            url VARCHAR
        )
        """
    )
    for row in rows:
        con.execute(
            """
            INSERT INTO rt_alerts VALUES (?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?, ?, NULL)
            """,
            [
                row["feed_key"],
                row["captured_at"],
                None,
                row["entity_id"],
                row.get("cause"),
                row.get("effect"),
                row.get("severity_level"),
                row.get("header_text"),
                row.get("description_text"),
            ],
        )
    con.close()


def test_load_unique_alerts_dedupes_and_keeps_latest(tmp_path):
    db = tmp_path / "rt.duckdb"
    rows = [
        {
            "feed_key": "f1",
            "captured_at": "2026-12-17 00:00:00+00",
            "entity_id": "ALERT1",
            "header_text": "年末年始の運休",
            "description_text": "old description",
            "effect": "UNKNOWN_EFFECT",
            "cause": "UNKNOWN_CAUSE",
            "severity_level": None,
        },
        {
            "feed_key": "f1",
            "captured_at": "2026-12-17 02:00:00+00",
            "entity_id": "ALERT1",
            "header_text": "年末年始の運休",
            "description_text": "latest description",
            "effect": "UNKNOWN_EFFECT",
            "cause": "UNKNOWN_CAUSE",
            "severity_level": "SEVERE",
        },
        {
            "feed_key": "f1",
            "captured_at": "2026-12-16 23:00:00+00",
            "entity_id": "ALERT1",
            "header_text": "年末年始の運休",
            "description_text": "earliest description",
            "effect": "UNKNOWN_EFFECT",
            "cause": "UNKNOWN_CAUSE",
            "severity_level": "INFO",
        },
        {
            "feed_key": "f1",
            "captured_at": "2026-12-17 01:00:00+00",
            "entity_id": "ALERT2",
            "header_text": "別のお知らせ",
            "description_text": "single snapshot",
            "effect": "DELAY",
            "cause": "CONSTRUCTION",
            "severity_level": "WARNING",
        },
        {
            "feed_key": "f2",
            "captured_at": "2026-12-16 22:00:00+00",
            "entity_id": "ALERT1",
            "header_text": "年末年始の運休",
            "description_text": "other feed",
            "effect": "UNKNOWN_EFFECT",
            "cause": "UNKNOWN_CAUSE",
            "severity_level": None,
        },
    ]
    _write_alerts_db(db, rows)
    alerts = load_unique_alerts(db)
    assert alerts.columns == [
        "feed_key",
        "entity_id",
        "header_text",
        "description_text",
        "effect",
        "cause",
        "severity_level",
        "captured_at",
        "snapshot_count",
    ]
    assert alerts.height == 3  # (f1, ALERT1), (f1, ALERT2), (f2, ALERT1)
    by_key = {(row["feed_key"], row["entity_id"]): row for row in alerts.to_dicts()}
    latest = by_key[("f1", "ALERT1")]
    assert latest["snapshot_count"] == 3
    assert latest["description_text"] == "latest description"
    assert latest["severity_level"] == "SEVERE"
    assert latest["captured_at"] == datetime(2026, 12, 17, 2, 0, tzinfo=UTC)
    assert latest["header_text"] == "年末年始の運休"
    assert by_key[("f1", "ALERT2")]["snapshot_count"] == 1
    assert by_key[("f2", "ALERT1")]["snapshot_count"] == 1
    assert by_key[("f2", "ALERT1")]["captured_at"] == datetime(2026, 12, 16, 22, 0, tzinfo=UTC)


def test_load_unique_alerts_missing_table_and_file(tmp_path):
    missing_table_db = tmp_path / "other.duckdb"
    con = duckdb.connect(missing_table_db.as_posix())
    con.execute("CREATE TABLE something_else (x INTEGER)")
    con.close()
    empty = load_unique_alerts(missing_table_db)
    assert empty.height == 0
    assert empty.columns == [
        "feed_key",
        "entity_id",
        "header_text",
        "description_text",
        "effect",
        "cause",
        "severity_level",
        "captured_at",
        "snapshot_count",
    ]
    assert empty.schema["snapshot_count"] == pl.Int64

    with pytest.raises(FileNotFoundError):
        load_unique_alerts(tmp_path / "does_not_exist.duckdb")

    empty_table_db = tmp_path / "empty.duckdb"
    _write_alerts_db(empty_table_db, [])
    empty_table = load_unique_alerts(empty_table_db)
    assert empty_table.height == 0
    assert empty_table.columns == empty.columns


def test_alert_summary_counts_headings_and_iso_range(tmp_path):
    db = tmp_path / "rt.duckdb"
    rows = [
        {
            "feed_key": "f1",
            "captured_at": "2026-12-17 00:00:00+00",
            "entity_id": "ALERT1",
            "header_text": "A",
            "description_text": "d1",
            "effect": "UNKNOWN_EFFECT",
            "cause": "UNKNOWN_CAUSE",
        },
        {
            "feed_key": "f1",
            "captured_at": "2026-12-17 02:00:00+00",
            "entity_id": "ALERT1",
            "header_text": "A",
            "description_text": "d2",
            "effect": "UNKNOWN_EFFECT",
            "cause": "UNKNOWN_CAUSE",
        },
        {
            "feed_key": "f1",
            "captured_at": "2026-12-17 01:00:00+00",
            "entity_id": "ALERT2",
            "header_text": "B",
            "description_text": "d3",
            "effect": "DELAY",
            "cause": "CONSTRUCTION",
        },
        {
            "feed_key": "f2",
            "captured_at": "2026-12-16 22:00:00+00",
            "entity_id": "ALERT1",
            "header_text": "A",
            "description_text": "d4",
            "effect": "UNKNOWN_EFFECT",
            "cause": "UNKNOWN_CAUSE",
        },
    ]
    _write_alerts_db(db, rows)
    summary = alert_summary(load_unique_alerts(db))
    assert summary["unique_alerts"] == 3
    assert summary["raw_snapshots"] == 4
    assert set(summary["by_feed"]) == {"f1", "f2"}
    assert summary["by_feed"]["f1"]["unique_alerts"] == 2
    assert summary["by_feed"]["f1"]["raw_snapshots"] == 3
    assert summary["by_feed"]["f2"]["unique_alerts"] == 1
    assert summary["by_feed"]["f2"]["raw_snapshots"] == 1
    assert summary["headings"] == ["A", "B"]
    assert summary["heading_counts"] == {"A": 2, "B": 1}
    assert summary["top_headings"] == [
        {"header_text": "A", "count": 2},
        {"header_text": "B", "count": 1},
    ]
    assert summary["captured_at_min"] == "2026-12-16T22:00:00+00:00"
    assert summary["captured_at_max"] == "2026-12-17T02:00:00+00:00"

    bare_empty = alert_summary(pl.DataFrame())
    assert bare_empty["unique_alerts"] == 0
    assert bare_empty["raw_snapshots"] is None
    assert bare_empty["by_feed"] == {}
    assert bare_empty["headings"] == []
    assert bare_empty["captured_at_min"] is None
    assert bare_empty["captured_at_max"] is None

    schema_empty = alert_summary(load_unique_alerts(db).head(0))
    assert schema_empty["unique_alerts"] == 0
    assert schema_empty["raw_snapshots"] == 0


def test_summarize_scores_with_ci_overall_by_feed_and_empty():
    scored = pl.DataFrame(
        {
            "feed_key": ["f1"] * 5 + ["f2"] * 5,
            "group": ["a"] * 5 + ["b"] * 5,
            "is_anomaly": [True, False, False, False, False] + [True, True, False, False, False],
        }
    )
    summary = summarize_scores_with_ci(scored)
    assert summary["observations"] == 10
    assert summary["obs"] == 10
    assert summary["anomalies"] == 3
    assert summary["anomaly_rate"] == pytest.approx(0.3)
    assert summary["rate_ci95"] == wilson_interval(3, 10)
    assert summary["rate_ci95"]["lo"] < 0.3 < summary["rate_ci95"]["hi"]

    f1 = summary["by_feed"]["f1"]
    assert f1["observations"] == 5
    assert f1["anomalies"] == 1
    assert f1["anomaly_rate"] == pytest.approx(0.2)
    assert f1["rate_ci95"] == wilson_interval(1, 5)
    f2 = summary["by_feed"]["f2"]
    assert f2["anomalies"] == 2
    assert f2["anomaly_rate"] == pytest.approx(0.4)
    assert f2["rate_ci95"] == wilson_interval(2, 5)

    grouped = summarize_scores_with_ci(scored, group_cols=("feed_key", "group"))
    assert set(grouped["by_group"]) == {"f1|a", "f2|b"}
    assert grouped["by_group"]["f2|b"]["rate_ci95"] == wilson_interval(2, 5)

    empty = pl.DataFrame(schema={"feed_key": pl.String, "is_anomaly": pl.Boolean})
    empty_summary = summarize_scores_with_ci(empty)
    assert empty_summary["observations"] == 0
    assert empty_summary["anomalies"] == 0
    assert empty_summary["anomaly_rate"] is None
    assert empty_summary["rate_ci95"] == {"lo": None, "hi": None}
    assert empty_summary["by_feed"] == {}
    assert summarize_scores_with_ci(empty, group_cols=("feed_key",))["by_group"] == {}

    with pytest.raises(ValueError, match="missing anomaly column"):
        summarize_scores_with_ci(scored.drop("is_anomaly"))
    with pytest.raises(ValueError, match="missing group columns"):
        summarize_scores_with_ci(scored, group_cols=("nope",))
