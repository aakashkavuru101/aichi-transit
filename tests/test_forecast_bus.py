"""Offline tests for Layer B bus delay forecasting (no live DB/network)."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest

from aichi_transit.models.forecast import forecast_metrics
from aichi_transit.models.forecast_bus import (
    FEATURE_FRAME_SCHEMA,
    HISTORY_FEATURES,
    apply_bus_baselines,
    build_bus_feature_frame,
    build_history_features,
    derive_service_date_jst,
    fit_bus_baselines,
    join_rt_to_schedule,
    predict_next_horizons,
    train_and_backtest_bus_forecast,
)

JST = timezone(timedelta(hours=9))
SMALL_LGBM = {
    "n_estimators": 12,
    "learning_rate": 0.1,
    "num_leaves": 7,
    "min_child_samples": 3,
    "subsample": 1.0,
    "subsample_freq": 0,
    "colsample_bytree": 1.0,
    "reg_lambda": 0.0,
    "random_state": 7,
    "n_jobs": 1,
    "verbose": -1,
}


def _jst_epoch(y: int, m: int, d: int, hh: int, mm: int, ss: int = 0) -> int:
    return int(datetime(y, m, d, hh, mm, ss, tzinfo=JST).timestamp())


def _naive_jst(epoch: int) -> datetime:
    return datetime.fromtimestamp(epoch, JST).replace(tzinfo=None)


# ---------------------------------------------------------------------------
# Service-date derivation / RT-to-schedule join
# ---------------------------------------------------------------------------


def test_derive_service_date_jst_normal_and_over_24h() -> None:
    # Normal daytime trip on 2026-01-02, schedule 07:00 -> predicted 07:02 JST.
    sched_day = _jst_epoch(2026, 1, 2, 0, 0, 0)
    normal_pred = sched_day + 7 * 3600 + 120
    df = pl.DataFrame(
        {
            "pred_epoch": [normal_pred],
            "sched_sec": [7 * 3600],
        }
    )
    out = df.with_columns(
        derive_service_date_jst(pl.col("pred_epoch"), pl.col("sched_sec")).alias("svc")
    )
    assert out["svc"].to_list() == [date(2026, 1, 2)]

    # GTFS 24:10:00 (87000 s) belongs to 2026-01-01 service date, actual
    # clock time 00:10 JST on 2026-01-02.
    over24_pred = _jst_epoch(2026, 1, 2, 0, 12, 0)
    df2 = pl.DataFrame({"pred_epoch": [over24_pred], "sched_sec": [24 * 3600 + 600]})
    out2 = df2.with_columns(
        derive_service_date_jst(pl.col("pred_epoch"), pl.col("sched_sec")).alias("svc")
    )
    assert out2["svc"].to_list() == [date(2026, 1, 1)]


def test_join_rt_to_schedule_service_date_fill_and_filters() -> None:
    schedule = pl.DataFrame(
        [
            {
                "feed_key": "feedA",
                "trip_id": "trip_night",
                "stop_sequence": "1",
                "stop_id": "s1",
                "arrival_sec": 24 * 3600 + 0,
                "departure_sec": 24 * 3600 + 0,
                "route_id": "R1",
                "direction_id": "0",
            },
            {
                "feed_key": "feedA",
                "trip_id": "trip_night",
                "stop_sequence": "2",
                "stop_id": "s2",
                "arrival_sec": 24 * 3600 + 600,
                "departure_sec": 24 * 3600 + 600,
                "route_id": "R1",
                "direction_id": "0",
            },
            {
                "feed_key": "feedB",
                "trip_id": "trip_day",
                "stop_sequence": "1",
                "stop_id": "sB",
                "arrival_sec": 7 * 3600,
                "departure_sec": 7 * 3600,
                "route_id": "R2",
                "direction_id": "1",
            },
            {
                "feed_key": "feedB",
                "trip_id": "trip_dep_only",
                "stop_sequence": "1",
                "stop_id": "sC",
                "arrival_sec": 8 * 3600 + 60,
                "departure_sec": 8 * 3600 + 120,
                "route_id": "R2",
                "direction_id": "1",
            },
        ]
    )
    sched_epoch_night = _jst_epoch(2026, 1, 1, 0, 0, 0) + 24 * 3600 + 600
    sched_epoch_day = _jst_epoch(2026, 1, 1, 0, 0, 0) + 7 * 3600
    sched_epoch_dep = _jst_epoch(2026, 1, 1, 0, 0, 0) + 8 * 3600 + 120
    cap_night = _jst_epoch(2026, 1, 2, 0, 5, 0)
    cap_day = _jst_epoch(2026, 1, 1, 6, 50, 0)
    rt = pl.DataFrame(
        [
            # Night service past 24:00, missing RT stop_id and route_id.
            {
                "feed_key": "feedA",
                "captured_at": _naive_jst(cap_night),
                "trip_id": "trip_night",
                "route_id": None,
                "stop_id": None,
                "stop_sequence": 2,
                "arrival_time": sched_epoch_night + 120,
                "departure_time": sched_epoch_night + 120,
                "schedule_relationship": "SCHEDULED",
                "stop_schedule_relationship": "SCHEDULED",
            },
            # Day service, arrival preferred over departure.
            {
                "feed_key": "feedB",
                "captured_at": _naive_jst(cap_day),
                "trip_id": "trip_day",
                "route_id": None,
                "stop_id": "sB",
                "stop_sequence": 1,
                "arrival_time": sched_epoch_day + 60,
                "departure_time": sched_epoch_day + 999,
                "schedule_relationship": "SCHEDULED",
                "stop_schedule_relationship": "SCHEDULED",
            },
            # Departure-only row uses departure_sec.
            {
                "feed_key": "feedB",
                "captured_at": _naive_jst(cap_day),
                "trip_id": "trip_dep_only",
                "route_id": "RX",
                "stop_id": "sC",
                "stop_sequence": 1,
                "arrival_time": None,
                "departure_time": sched_epoch_dep + 30,
                "schedule_relationship": "SCHEDULED",
                "stop_schedule_relationship": "SCHEDULED",
            },
            # NO_DATA stop update is dropped.
            {
                "feed_key": "feedA",
                "captured_at": _naive_jst(cap_night + 20),
                "trip_id": "trip_night",
                "route_id": "R1",
                "stop_id": "s2",
                "stop_sequence": 2,
                "arrival_time": sched_epoch_night,
                "departure_time": sched_epoch_night,
                "schedule_relationship": "SCHEDULED",
                "stop_schedule_relationship": "NO_DATA",
            },
            # Conflicting explicit stop_id is dropped.
            {
                "feed_key": "feedA",
                "captured_at": _naive_jst(cap_night + 40),
                "trip_id": "trip_night",
                "route_id": "R1",
                "stop_id": "wrong",
                "stop_sequence": 2,
                "arrival_time": sched_epoch_night,
                "departure_time": sched_epoch_night,
                "schedule_relationship": "SCHEDULED",
                "stop_schedule_relationship": "SCHEDULED",
            },
            # Skipped schedule relationship is dropped.
            {
                "feed_key": "feedB",
                "captured_at": _naive_jst(cap_day + 10),
                "trip_id": "trip_day",
                "route_id": "R2",
                "stop_id": "sB",
                "stop_sequence": 1,
                "arrival_time": sched_epoch_day,
                "departure_time": sched_epoch_day,
                "schedule_relationship": "SKIPPED",
                "stop_schedule_relationship": "SCHEDULED",
            },
            # Unmatched trip against static schedule is dropped.
            {
                "feed_key": "feedB",
                "captured_at": _naive_jst(cap_day + 20),
                "trip_id": "nope",
                "route_id": "R2",
                "stop_id": "sB",
                "stop_sequence": 1,
                "arrival_time": sched_epoch_day,
                "departure_time": sched_epoch_day,
                "schedule_relationship": "SCHEDULED",
                "stop_schedule_relationship": "SCHEDULED",
            },
        ]
    )
    out = join_rt_to_schedule(rt, schedule)
    assert out.height == 3
    rows = {r["trip_id"]: r for r in out.to_dicts()}

    night = rows["trip_night"]
    assert night["service_date"] == date(2026, 1, 1)
    assert night["sched_sec"] == 24 * 3600 + 600
    assert night["sched_epoch"] == sched_epoch_night
    assert night["delay_sec"] == pytest.approx(120.0)
    assert night["captured_epoch"] == cap_night
    assert night["stop_id"] == "s2"
    assert night["route_id"] == "R1"
    assert night["total_stops"] == 2
    assert night["captured_at"] == _naive_jst(cap_night)

    day = rows["trip_day"]
    assert day["service_date"] == date(2026, 1, 1)
    assert day["delay_sec"] == pytest.approx(60.0)
    assert day["route_id"] == "R2"
    assert day["stop_id"] == "sB"
    assert day["captured_epoch"] == cap_day

    dep = rows["trip_dep_only"]
    assert dep["sched_sec"] == 8 * 3600 + 120
    assert dep["delay_sec"] == pytest.approx(30.0)
    # RT route_id is preferred when present.
    assert dep["route_id"] == "RX"

    # tz-aware captured_at is converted to JST before computing epoch/time.
    rt_aware = rt.filter(pl.col("trip_id") == "trip_day").with_columns(
        pl.col("captured_at").dt.replace_time_zone("Asia/Tokyo")
    )
    aware_out = join_rt_to_schedule(rt_aware, schedule)
    assert aware_out.height == 1
    aware_row = aware_out.to_dicts()[0]
    assert aware_row["captured_epoch"] == cap_day
    assert aware_row["captured_at"] == _naive_jst(cap_day)


def test_join_rt_to_schedule_empty_and_missing_columns() -> None:
    schedule = pl.DataFrame(
        {
            "feed_key": ["f"],
            "trip_id": ["t"],
            "stop_sequence": [1],
            "stop_id": ["s"],
            "arrival_sec": [100],
            "departure_sec": [100],
        }
    )
    rt_empty = pl.DataFrame(
        schema={
            "feed_key": pl.Utf8,
            "captured_at": pl.Datetime("us"),
            "trip_id": pl.Utf8,
            "stop_sequence": pl.Int64,
            "arrival_time": pl.Int64,
        }
    )
    out = join_rt_to_schedule(rt_empty, schedule)
    assert out.is_empty()
    assert set(out.columns) >= {"service_date", "sched_epoch", "delay_sec"}

    bad = pl.DataFrame({"feed_key": ["f"], "trip_id": ["t"]})
    with pytest.raises(ValueError, match="missing"):
        join_rt_to_schedule(bad, schedule)


# ---------------------------------------------------------------------------
# Synthetic event generation for feature/backtest tests
# ---------------------------------------------------------------------------


def _synthetic_events(days: int = 7) -> pl.DataFrame:
    """Small deterministic multi-day event frame covering all features.

    Dates are 2026-01-01 .. 2026-01-01+days-1.  Two feeds, two trips (08:00
    and 16:00), three stops per trip, snapshots every 10 minutes from 06:30 to
    17:30 JST.  Delay proxy evolves deterministically with feed, stop, day,
    time of day and snapshot forecast horizon so both baselines and models see
    signal without randomness.
    """
    feeds = ["feed_a", "feed_b"]
    trips = [("t_0800", 8 * 3600), ("t_1600", 16 * 3600)]
    stop_offsets = [(1, 0), (2, 600), (3, 1200)]
    rows: list[dict[str, object]] = []
    for day_i in range(days):
        d = date(2026, 1, 1) + timedelta(days=day_i)
        midnight_epoch = int(datetime.combine(d, time(0, 0), tzinfo=JST).timestamp())
        for feed_i, feed in enumerate(feeds):
            route = f"r{feed_i}"
            for trip_id, trip_start_sec in trips:
                for stop_seq, offset in stop_offsets:
                    sched_sec = trip_start_sec + offset
                    sched_epoch = midnight_epoch + sched_sec
                    hour_of_day = (sched_sec // 3600) % 24
                    base_delay = (
                        110.0
                        + 65.0 * stop_seq
                        + 40.0 * feed_i
                        + 35.0 * ((hour_of_day - 12) / 6.0)
                        + 30.0 * math.sin(day_i + 0.5 * stop_seq + feed_i)
                    )
                    stop_id = f"{feed}_s{stop_seq}"
                    for snap_min in range(6 * 60 + 30, 17 * 60 + 31, 10):
                        cap_epoch = midnight_epoch + snap_min * 60
                        mins_to_sched = (sched_epoch - cap_epoch) / 60.0
                        # Dynamic prediction with convergence term + oscillation.
                        pred_delay = (
                            base_delay
                            + 0.6 * mins_to_sched
                            + 12.0 * math.sin(cap_epoch / 900.0 + stop_seq)
                            + 3.0 * feed_i
                        )
                        pred_epoch = round(sched_epoch + pred_delay)
                        delay_sec = float(pred_epoch - sched_epoch)
                        rows.append(
                            {
                                "feed_key": feed,
                                "captured_at": _naive_jst(cap_epoch),
                                "captured_epoch": cap_epoch,
                                "trip_id": trip_id,
                                "route_id": route,
                                "stop_id": stop_id,
                                "stop_sequence": stop_seq,
                                "direction_id": "0",
                                "total_stops": 3,
                                "sched_sec": sched_sec,
                                "sched_epoch": sched_epoch,
                                "pred_epoch": pred_epoch,
                                "service_date": d,
                                "delay_sec": delay_sec,
                            }
                        )
    return pl.DataFrame(rows).select(
        [
            "feed_key",
            "captured_at",
            "captured_epoch",
            "trip_id",
            "route_id",
            "stop_id",
            "stop_sequence",
            "direction_id",
            "total_stops",
            "sched_sec",
            "sched_epoch",
            "pred_epoch",
            "service_date",
            "delay_sec",
        ]
    )


@pytest.fixture(scope="module")
def synthetic_events() -> pl.DataFrame:
    return _synthetic_events()


@pytest.fixture(scope="module")
def synthetic_features(synthetic_events: pl.DataFrame) -> pl.DataFrame:
    return build_bus_feature_frame(synthetic_events)


@pytest.fixture(scope="module")
def synthetic_backtest(synthetic_features: pl.DataFrame) -> dict:
    return train_and_backtest_bus_forecast(
        synthetic_features,
        n_folds=2,
        test_hours=24.0,
        step_hours=24.0,
        min_train_hours=72.0,
        lgbm_params=SMALL_LGBM,
        fit_final_model=True,
    )


# ---------------------------------------------------------------------------
# Feature frame tests
# ---------------------------------------------------------------------------


def test_feature_frame_schema_and_horizon_rows(synthetic_features: pl.DataFrame) -> None:
    assert not synthetic_features.is_empty()
    assert list(synthetic_features.columns) == list(FEATURE_FRAME_SCHEMA)
    assert set(synthetic_features["horizon_min"].unique().to_list()) == {15, 30, 60}
    # One row per (target event, horizon); all horizons share the same y_true.
    per_h = synthetic_features.filter(pl.col("horizon_min") == 15).sort(
        ["feed_key", "trip_id", "service_date", "stop_sequence"]
    )
    per_h30 = synthetic_features.filter(pl.col("horizon_min") == 30).sort(
        ["feed_key", "trip_id", "service_date", "stop_sequence"]
    )
    assert per_h.height == per_h30.height
    assert per_h["y_true"].to_list() == per_h30["y_true"].to_list()
    # Issue time is exactly scheduled epoch minus horizon minutes.
    assert (
        synthetic_features.filter(
            pl.col("issue_epoch") != pl.col("sched_epoch") - pl.col("horizon_min") * 60
        ).height
        == 0
    )
    # Basic feature invariants.
    assert synthetic_features["snap_age_sec"].min() >= 0
    assert synthetic_features["snap_age_sec"].max() <= 600
    assert synthetic_features.filter(pl.col("pred_captured_epoch").is_not_null()).height > 0
    assert (
        synthetic_features.filter(
            pl.col("pred_captured_epoch").is_not_null()
            & (pl.col("pred_captured_epoch") > pl.col("issue_epoch"))
        ).height
        == 0
    )
    # Feed freshness and target realization expectations for synthetic grid.
    assert synthetic_features["has_trip_pred"].mean() > 0.8


def test_features_do_not_use_future_rows(synthetic_events: pl.DataFrame) -> None:
    base = build_bus_feature_frame(synthetic_events)
    # Pick one target event / horizon row and append a changed prediction row
    # strictly after its issue time but before scheduled time.
    pick = (
        base.filter(
            (pl.col("service_date") == date(2026, 1, 3))
            & (pl.col("horizon_min") == 30)
            & (pl.col("feed_key") == "feed_a")
            & (pl.col("trip_id") == "t_0800")
            & (pl.col("stop_sequence") == 2)
        )
        .select(
            [
                "feed_key",
                "trip_id",
                "service_date",
                "stop_sequence",
                "sched_epoch",
                "sched_sec",
                "issue_epoch",
            ]
        )
        .head(1)
    )
    assert pick.height == 1
    row = pick.to_dicts()[0]
    future_cap = int(row["issue_epoch"]) + 120
    future_payload = {
        "feed_key": row["feed_key"],
        "captured_at": _naive_jst(future_cap),
        "captured_epoch": future_cap,
        "trip_id": row["trip_id"],
        "route_id": "r0",
        "stop_id": "feed_a_s2",
        "stop_sequence": row["stop_sequence"],
        "direction_id": "0",
        "total_stops": 3,
        "sched_sec": int(row["sched_sec"]),
        "sched_epoch": row["sched_epoch"],
        "pred_epoch": row["sched_epoch"] + 9999,
        "service_date": row["service_date"],
        "delay_sec": 9999.0,
    }
    modified_events = pl.concat(
        [synthetic_events, pl.DataFrame([future_payload])], how="vertical_relaxed"
    )
    after = build_bus_feature_frame(modified_events)
    assert after.height == base.height
    meta_cols = {
        "y_true",
        "target_captured_epoch",
        "target_captured_at",
    }
    feature_cols = [c for c in base.columns if c not in meta_cols]
    sort_keys = ["feed_key", "trip_id", "service_date", "stop_sequence", "horizon_min"]
    # Only rows issued strictly before the new snapshot's capture time must be
    # unaffected (rows issued later may legitimately see the new snapshot).
    b = base.filter(pl.col("issue_epoch") < future_cap).sort(sort_keys).select(feature_cols)
    a = after.filter(pl.col("issue_epoch") < future_cap).sort(sort_keys).select(feature_cols)
    assert b.height > 0
    assert b.equals(a), "features changed when a future snapshot was added"

    # Adding a row after all issue times and after the target's scheduled time
    # has no effect even on the realized y_true proxy.
    post_cap = int(base["issue_epoch"].max()) + 100
    post_payload = dict(future_payload)
    post_payload["captured_at"] = _naive_jst(post_cap)
    post_payload["captured_epoch"] = post_cap
    post_payload["pred_epoch"] = int(row["sched_epoch"]) + 12345
    post_payload["delay_sec"] = 12345.0
    post_events = pl.concat(
        [synthetic_events, pl.DataFrame([post_payload])], how="vertical_relaxed"
    )
    post_after = build_bus_feature_frame(post_events)
    assert base.sort(sort_keys).equals(post_after.sort(sort_keys))


def test_stale_target_and_missing_snapshot_exclusions(
    synthetic_events: pl.DataFrame,
) -> None:
    # Use one event (feed_a, t_0800, stop 1 on 2026-01-01, scheduled 08:00 JST).
    one = synthetic_events.filter(
        (pl.col("service_date") == date(2026, 1, 1))
        & (pl.col("feed_key") == "feed_a")
        & (pl.col("trip_id") == "t_0800")
        & (pl.col("stop_sequence") == 1)
    ).sort("captured_epoch")
    sched_epoch = int(one["sched_epoch"][0])
    base_row = one.head(1)

    # Snapshots after scheduled time never realize a target.
    late_only = one.filter(pl.col("captured_epoch") > sched_epoch)
    assert build_bus_feature_frame(late_only).is_empty()

    def mk_row(cap_epoch: int, pred_offset: int) -> pl.DataFrame:
        return base_row.with_columns(
            pl.lit(cap_epoch).alias("captured_epoch"),
            pl.lit(_naive_jst(cap_epoch)).alias("captured_at"),
            pl.lit(sched_epoch + pred_offset).alias("pred_epoch"),
            pl.lit(float(pred_offset)).alias("delay_sec"),
        )

    # Two snapshots: one 1000 s before sched (fresh at h=15 issue T=sched-900)
    # and one 100 s before sched (the realized pre-arrival target proxy).
    sparse_events = pl.concat(
        [mk_row(sched_epoch - 1000, -80), mk_row(sched_epoch - 100, -40)],
        how="vertical",
    )
    out = build_bus_feature_frame(sparse_events)
    assert not out.is_empty()
    # Only h=15 has a feed snapshot <= its issue time within 600 s; h=30/60
    # issue at sched-1800 and sched-3600 have no preceding snapshot.
    assert set(out["horizon_min"].to_list()) == {15}
    assert out["has_trip_pred"].to_list() == [1]
    assert out["y_true"].to_list() == [pytest.approx(-40.0)]
    assert out["snap_age_sec"].to_list() == [pytest.approx(100)]

    # Target proxy is 100 s old; a 50 s stale allowance excludes it.
    stale_target = build_bus_feature_frame(sparse_events, target_stale_sec=50)
    assert stale_target.is_empty()

    # Empty and missing-column edge cases.
    empty = synthetic_events.head(0)
    out_empty = build_bus_feature_frame(empty)
    assert out_empty.is_empty()
    assert list(out_empty.columns) == list(FEATURE_FRAME_SCHEMA)
    with pytest.raises(ValueError, match="missing"):
        build_bus_feature_frame(pl.DataFrame({"feed_key": ["f"]}))
    with pytest.raises(ValueError):
        build_bus_feature_frame(synthetic_events, horizons_min=[])


def test_target_events_override_and_vehicle_features(
    synthetic_events: pl.DataFrame,
) -> None:
    target = (
        synthetic_events.filter(
            (pl.col("service_date") == date(2026, 1, 4))
            & (pl.col("feed_key") == "feed_a")
            & (pl.col("trip_id") == "t_1600")
            & (pl.col("stop_sequence") == 2)
        )
        .sort("captured_epoch")
        .tail(1)
        .select(
            [
                "feed_key",
                "trip_id",
                "service_date",
                "stop_sequence",
                "sched_epoch",
                "sched_sec",
                "stop_id",
                "route_id",
                "total_stops",
            ]
        )
    )
    # Unlabelled target shifted to a schedule time with no matching realized
    # label row but still covered by fresh snapshots.
    unlabelled = target.with_columns((pl.col("sched_epoch") + 60).alias("sched_epoch"))
    out = build_bus_feature_frame(
        synthetic_events,
        target_events=unlabelled,
        horizons_min=(15, 30),
    )
    assert not out.is_empty()
    assert set(out["horizon_min"].to_list()) == {15, 30}
    assert out["y_true"].is_null().all()

    # Vehicle as-of features: join a vehicle snapshot 30 s before issue time.
    row = out.filter(pl.col("horizon_min") == 15).sort("issue_epoch").head(1).to_dicts()[0]
    vp = pl.DataFrame(
        [
            {
                "feed_key": row["feed_key"],
                "trip_id": row["trip_id"],
                "captured_epoch": int(row["issue_epoch"]) - 30,
                "vehicle_current_stop_seq": 1.0,
                "vehicle_current_status": "IN_TRANSIT_TO",
            }
        ]
    )
    with_vp = build_bus_feature_frame(
        synthetic_events,
        target_events=unlabelled,
        horizons_min=(15,),
        vehicle_positions=vp,
    ).sort("issue_epoch")
    first = with_vp.head(1).to_dicts()[0]
    assert first["vehicle_current_stop_seq"] == pytest.approx(1.0)
    assert first["vehicle_stops_to_target"] == pytest.approx(float(first["stop_sequence"]) - 1.0)
    assert first["vehicle_in_transit"] == pytest.approx(1.0)
    assert first["vehicle_age_sec"] == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# History features and baselines
# ---------------------------------------------------------------------------


def test_history_features_are_training_only_and_prior_day_for_train_rows() -> None:
    train = pl.DataFrame(
        {
            "feed_key": ["f", "f", "f", "f"],
            "route_id": ["r", "r", "r", "r"],
            "stop_id": ["s1", "s1", "s2", "s1"],
            "hour_of_day": [8, 8, 8, 8],
            "service_date": [
                date(2026, 1, 1),
                date(2026, 1, 1),
                date(2026, 1, 1),
                date(2026, 1, 2),
            ],
            "y_true": [100.0, 200.0, 300.0, 400.0],
        }
    )
    train_eval = pl.DataFrame(
        {
            "feed_key": ["f"],
            "route_id": ["r"],
            "stop_id": ["s1"],
            "hour_of_day": [8],
            "service_date": [date(2026, 1, 2)],
        }
    )
    out = build_history_features(train, train_eval, use_prior_days=True)
    row = out.to_dicts()[0]
    # For 2026-01-02 only 2026-01-01 rows (100, 200 for s1@8; 300 for s2@8)
    # are used; 2026-01-02's own label 400 must not leak.
    assert row["hist_stop_hour_median"] == pytest.approx(150.0)
    assert row["hist_stop_hour_count"] == pytest.approx(2.0)
    assert row["hist_stop_median"] == pytest.approx(150.0)
    assert row["hist_feed_hour_median"] == pytest.approx(200.0)
    assert row["hist_feed_hour_count"] == pytest.approx(3.0)
    assert row["hist_feed_mean"] == pytest.approx(200.0)
    assert row["hist_stop_mean"] == pytest.approx((300.0 + 10.0 * 200.0) / 12.0)
    assert row["hist_stop_hour_mean"] == pytest.approx(
        (300.0 + 10.0 * row["hist_stop_mean"]) / 12.0
    )
    # Change the same-day label; prior-day features must not change.
    mutated = train.with_columns(
        pl.when(pl.col("service_date") == date(2026, 1, 2))
        .then(pl.lit(150.0))
        .otherwise(pl.col("y_true"))
        .alias("y_true")
    )
    out_mut = build_history_features(mutated, train_eval, use_prior_days=True)
    for col in HISTORY_FEATURES:
        assert out_mut[col][0] == pytest.approx(row[col])
    # Test/serving mode uses all training dates, so the mutated label enters.
    out_all = build_history_features(train, train_eval, use_prior_days=False)
    row_all = out_all.to_dicts()[0]
    assert row_all["hist_stop_hour_median"] == pytest.approx(200.0)
    out_all_mut = build_history_features(mutated, train_eval, use_prior_days=False)
    assert out_all_mut["hist_stop_hour_median"][0] == pytest.approx(150.0)
    # Unseen stop falls back to smoothed feed/global mean, median missing.
    unseen = train_eval.with_columns(pl.lit("unseen").alias("stop_id"))
    urow = build_history_features(train, unseen, use_prior_days=True).to_dicts()[0]
    assert urow["hist_stop_hour_median"] is None
    assert urow["hist_stop_hour_mean"] == pytest.approx(urow["hist_stop_mean"])
    assert math.isfinite(urow["hist_feed_mean"])


def test_bus_baselines_training_only_median_and_fallback() -> None:
    train = pl.DataFrame(
        {
            "feed_key": ["f"] * 6,
            "stop_id": ["s1"] * 4 + ["s2"] * 2,
            "hour_of_day": [8, 8, 9, 9, 8, 8],
            "y_true": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
        }
    )
    tables = fit_bus_baselines(train, min_group=3)
    assert tables["global"] == pytest.approx(350.0)
    eval_df = pl.DataFrame(
        {
            "feed_key": ["f", "f", "f", "f", "missing_feed"],
            "stop_id": ["s1", "s2", "s3", "s1", "s1"],
            "hour_of_day": [8, 8, 8, 9, 8],
        }
    )
    out = apply_bus_baselines(eval_df, tables).to_dicts()
    # s1@8 has only 2 obs (< min_group=3) -> stop s1 median of 4 obs = 250.
    assert out[0]["baseline_seasonal_naive"] == pytest.approx(250.0)
    # s2 has only 2 obs -> fall back to feed median = 350.
    assert out[1]["baseline_seasonal_naive"] == pytest.approx(350.0)
    # unseen stop -> feed median 350.
    assert out[2]["baseline_seasonal_naive"] == pytest.approx(350.0)
    assert out[3]["baseline_seasonal_naive"] == pytest.approx(250.0)
    # unseen feed -> global median 350.
    assert out[4]["baseline_seasonal_naive"] == pytest.approx(350.0)

    # With min_group=2, stop-hour medians are used directly.
    tables2 = fit_bus_baselines(train, min_group=2)
    out2 = apply_bus_baselines(eval_df, tables2).to_dicts()
    assert out2[0]["baseline_seasonal_naive"] == pytest.approx(150.0)  # s1@8 [100,200]
    assert out2[1]["baseline_seasonal_naive"] == pytest.approx(550.0)  # s2@8 [500,600]
    assert out2[3]["baseline_seasonal_naive"] == pytest.approx(350.0)  # s1@9 [300,400]

    # Empty training events return schema-stable empty tables and zero fallback.
    empty_tables = fit_bus_baselines(pl.DataFrame())
    assert (
        apply_bus_baselines(eval_df, empty_tables)["baseline_seasonal_naive"].to_list()
        == [0.0] * eval_df.height
    )


# ---------------------------------------------------------------------------
# Backtest / model / API
# ---------------------------------------------------------------------------


def test_backtest_structure_metrics_and_predictions(
    synthetic_backtest: dict, synthetic_features: pl.DataFrame
) -> None:
    res = synthetic_backtest
    assert res["status"] == "ok"
    preds = res["predictions"]
    assert preds.height > 0
    assert set(preds["horizon_min"].unique().to_list()) == {15, 30, 60}
    assert set(preds["fold_id"].unique().to_list()) == {0, 1}

    # Fold metadata: strictly expanding windows on service-date midnights.
    folds = res["folds"]
    assert len(folds) == 2
    assert [f["fold_id"] for f in folds] == [0, 1]
    for fold in folds:
        assert fold["status"] == "ok"
        assert fold["train_end"] == fold["test_start"]
        assert fold["n_test_rows"] > 0
        for h in ("15", "30", "60"):
            assert fold["horizons"][h]["status"] == "ok"
            assert fold["horizons"][h]["n_train"] > 0
            assert fold["horizons"][h]["n_test"] > 0

    # Same target event (all horizons) stays in one fold; test days are Jan 6
    # (fold 1) and Jan 5 (fold 0) for synthetic dates Jan 1..Jan 7.
    per_event = preds.group_by(["feed_key", "trip_id", "service_date", "stop_sequence"]).agg(
        pl.col("fold_id").n_unique().alias("nf")
    )
    assert per_event["nf"].max() == 1
    fold1_dates = sorted(set(preds.filter(pl.col("fold_id") == 1)["service_date"].to_list()))
    fold0_dates = sorted(set(preds.filter(pl.col("fold_id") == 0)["service_date"].to_list()))
    assert fold1_dates == [date(2026, 1, 6)]
    assert fold0_dates == [date(2026, 1, 5)]
    # Target events never appear in both train and test for a fold: fold 1's
    # training days are strictly before Jan 6 (fold 1 tests Jan 6 only).
    assert res["model_card"]["service_date_min"] == "2026-01-01"
    assert res["model_card"]["service_date_max"] == "2026-01-07"

    # Baseline persistence = fresh target prediction else seasonal-naive.
    expected_pers = preds.select(
        pl.coalesce(["pred_delay_target", "baseline_seasonal_naive"]).alias("exp")
    )["exp"]
    assert preds["baseline_persistence"].to_list() == expected_pers.to_list()

    # Metrics consistency with shared forecast framework on identical rows.
    metrics = res["metrics"]
    overall = metrics["overall"]
    assert overall["model"]["n"] == preds.height
    expected_model = forecast_metrics(
        preds["y_true"], preds["y_pred"], preds["baseline_seasonal_naive"]
    )
    for key in ("n", "mae", "rmse", "wape", "smape", "mase"):
        assert overall["model"][key] == pytest.approx(expected_model[key])
    expected_pers_m = forecast_metrics(
        preds["y_true"], preds["baseline_persistence"], preds["baseline_seasonal_naive"]
    )
    expected_seas_m = forecast_metrics(
        preds["y_true"], preds["baseline_seasonal_naive"], preds["baseline_seasonal_naive"]
    )
    assert overall["baseline_persistence"]["mae"] == pytest.approx(expected_pers_m["mae"])
    assert overall["baseline_seasonal_naive"]["mae"] == pytest.approx(expected_seas_m["mae"])
    assert overall["baseline_seasonal_naive"]["mase"] == pytest.approx(1.0)
    assert overall["improvement"]["mae_vs_persistence"] == pytest.approx(
        (expected_pers_m["mae"] - expected_model["mae"]) / expected_pers_m["mae"]
    )
    assert metrics["by_horizon"]
    assert sum(r["n"] for r in metrics["by_horizon"]) == preds.height
    assert len(metrics["by_horizon_feed"]) == 6
    assert len(metrics["by_fold_horizon"]) == 6
    assert metrics["by_horizon_day_type"]
    assert metrics["by_horizon_hour_bucket"]
    assert metrics["by_feed"]

    # Feature importance: one list per horizon with positive shares summing to ~1.
    assert set(res["feature_importance"]) == {"15", "30", "60"}
    for h in ("15", "30", "60"):
        imp = res["feature_importance"][h]
        assert imp
        assert sum(item["gain_share"] for item in imp) == pytest.approx(1.0, abs=1e-6)
        assert imp[0]["gain"] >= imp[-1]["gain"]

    # Diagnostics tables populated.
    diag = res["diagnostics"]
    assert diag["error_by_horizon"]
    assert len(diag["error_by_horizon_feed"]) == 6
    assert len(diag["availability_by_horizon_feed"]) == 6
    for rec in diag["availability_by_horizon_feed"]:
        assert rec["n"] > 0
        assert 0.0 <= rec["frac_trip_pred_available"] <= 1.0

    # Metrics/diagnostics/model_card must be JSON serializable.
    payload = {
        "model_card": res["model_card"],
        "folds": folds,
        "metrics": metrics,
        "diagnostics": diag,
        "feature_importance": res["feature_importance"],
    }
    json.dumps(payload)

    # Artifacts and serving API.
    artifacts = res["artifacts"]
    assert set(artifacts["models"]) == {15, 30, 60}
    assert artifacts["trained_through_service_date"] == "2026-01-07"
    sample = synthetic_features.filter(
        (pl.col("service_date") == date(2026, 1, 7)) & (pl.col("horizon_min") == 15)
    ).head(8)
    recs = predict_next_horizons(sample, artifacts)
    assert len(recs) > 0
    json.dumps(recs)
    first = recs[0]
    assert set(first) >= {
        "feed_key",
        "trip_id",
        "route_id",
        "stop_id",
        "horizon_min",
        "issue_epoch",
        "scheduled_epoch",
        "y_pred",
        "baseline_persistence",
        "baseline_seasonal_naive",
        "y_true",
        "model_name",
    }
    assert isinstance(first["y_pred"], float)
    assert math.isfinite(first["y_pred"])
    # as_of_epoch filter and top_n.
    some_epoch = int(recs[len(recs) // 2]["scheduled_epoch"])
    filtered = predict_next_horizons(sample, artifacts, as_of_epoch=some_epoch)
    assert all(r["issue_epoch"] <= some_epoch <= r["scheduled_epoch"] for r in filtered)
    assert all(r["scheduled_epoch"] >= some_epoch for r in filtered)
    top = predict_next_horizons(sample, artifacts, top_n=2)
    assert len(top) <= 2
    assert filtered == sorted(
        filtered, key=lambda r: (r["scheduled_epoch"], r["horizon_min"], r["feed_key"])
    )


def test_test_labels_do_not_leak_into_predictions(
    synthetic_features: pl.DataFrame,
) -> None:
    kwargs = {
        "n_folds": 2,
        "test_hours": 24.0,
        "step_hours": 24.0,
        "min_train_hours": 72.0,
        "lgbm_params": SMALL_LGBM,
        "fit_final_model": False,
    }
    base = train_and_backtest_bus_forecast(synthetic_features, **kwargs)
    # 2026-01-06 is only ever a test date (fold 1) and never in any training
    # window; changing its labels must not alter any prediction or baseline.
    mutated_features = synthetic_features.with_columns(
        pl.when(pl.col("service_date") == date(2026, 1, 6))
        .then(pl.col("y_true") + 10000.0)
        .otherwise(pl.col("y_true"))
        .alias("y_true")
    )
    mutated = train_and_backtest_bus_forecast(mutated_features, **kwargs)
    sort_cols = [
        "fold_id",
        "horizon_min",
        "feed_key",
        "trip_id",
        "service_date",
        "stop_sequence",
    ]
    base_p = base["predictions"].sort(sort_cols)
    mut_p = mutated["predictions"].sort(sort_cols)
    assert base_p.height == mut_p.height
    compare_cols = [
        "fold_id",
        "horizon_min",
        "feed_key",
        "trip_id",
        "service_date",
        "stop_sequence",
        "y_pred",
        "baseline_persistence",
        "baseline_seasonal_naive",
    ]
    assert base_p.select(compare_cols).equals(mut_p.select(compare_cols))
    # The mutated labels are reflected only in y_true rows on 2026-01-06.
    changed = base_p.join(
        mut_p.select(["feed_key", "trip_id", "service_date", "stop_sequence", "y_true"]),
        on=["feed_key", "trip_id", "service_date", "stop_sequence"],
        suffix="_mut",
    ).filter(pl.col("y_true") != pl.col("y_true_mut"))
    assert changed.height > 0
    assert set(changed["service_date"].unique().to_list()) == {date(2026, 1, 6)}


def test_backtest_missing_columns_and_insufficient_data(
    synthetic_features: pl.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="missing"):
        train_and_backtest_bus_forecast(pl.DataFrame({"feed_key": ["f"]}))

    empty = synthetic_features.head(0)
    res_empty = train_and_backtest_bus_forecast(empty, fit_final_model=False)
    assert res_empty["status"] == "empty"
    assert res_empty["metrics"]["overall"]["model"]["n"] == 0
    assert res_empty["metrics"]["overall"]["model"]["mae"] is None
    assert res_empty["predictions"].is_empty()
    assert predict_next_horizons(empty, None) == []
    assert predict_next_horizons(empty, res_empty["artifacts"]) == []

    # Only one service date -> no qualifying rolling-origin folds.
    one_day = synthetic_features.filter(pl.col("service_date") == date(2026, 1, 1))
    res_one = train_and_backtest_bus_forecast(one_day, fit_final_model=False)
    assert res_one["status"] == "insufficient_data"
    assert res_one["predictions"].is_empty()

    # All labels null -> empty labelled frame.
    no_labels = synthetic_features.with_columns(pl.lit(None, dtype=pl.Float64).alias("y_true"))
    res_none = train_and_backtest_bus_forecast(no_labels, fit_final_model=False)
    assert res_none["status"] == "empty"


def test_backtest_skips_horizon_with_too_few_training_rows(
    synthetic_features: pl.DataFrame,
) -> None:
    # Keep only two events per day so per-fold training rows are tiny.
    sparse = synthetic_features.filter(
        (pl.col("stop_sequence") == 1) & (pl.col("feed_key") == "feed_a")
    )
    res = train_and_backtest_bus_forecast(
        sparse,
        n_folds=2,
        min_train_hours=72.0,
        min_train_rows=1000,
        lgbm_params=SMALL_LGBM,
        fit_final_model=False,
    )
    assert res["status"] == "insufficient_data"
    assert res["folds"]
    for fold in res["folds"]:
        for info in fold["horizons"].values():
            assert info["status"] == "skipped_insufficient_train"


def test_committed_live_metrics_json_is_valid() -> None:
    path = Path(__file__).resolve().parents[1] / "docs/data/bus_forecast_metrics.json"
    if not path.exists():
        pytest.skip("live metrics JSON not generated yet")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["status"] == "ok"
    assert data["metrics"]["overall"]["model"]["n"] > 0
    assert data["metrics"]["by_horizon"]
    assert set(data["feature_importance"]) == {"15", "30", "60"}
    assert data["model_card"]["horizons_min"] == [15, 30, 60]
