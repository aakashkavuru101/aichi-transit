"""Layer B: short-horizon GTFS-RT bus delay forecasting for Aichi community buses.

This module implements a leakage-safe, rolling-origin evaluation pipeline for
15/30/60-minute bus delay forecasts on Aichi community-bus feeds (Chita あいあいバス,
Owariasahi あさぴー号, Tokoname グルーン by default) plus a small serving API.

Target proxy (no ground-truth arrivals exist in the archive)
------------------------------------------------------------
For every scheduled stop event ``(feed_key, trip_id, service_date, stop_sequence)``
we define the realized delay proxy as the delay in the **last pre-arrival
GTFS-RT prediction**: the latest snapshot with
``scheduled_epoch - target_stale_sec <= captured_epoch <= scheduled_epoch``,
where the predicted value is ``COALESCE(arrival_time, departure_time)`` minus the
matching static schedule time (``arrival_sec`` when ``arrival_time`` is present,
else ``departure_sec``).  Events with no prediction inside the pre-arrival
window are treated as stale/missing and excluded from training and evaluation.
GTFS service dates are derived in JST from the predicted timestamp and static
schedule seconds (handles GTFS times >= 24:00:00); Aichi feeds omit
``start_date``.  The target is a prediction proxy, not an observed bus passage.

Issue-time features
-------------------
A forecast for horizon ``h`` minutes is issued at ``T = scheduled_epoch - 60*h``.
Only snapshots with ``captured_epoch <= T`` and static schedule knowledge are
used.  Feature groups: schedule/calendar, target-stop predicted delay at T,
trip-level snapshot summary (mean/min/max/std/count and adjacent-stop delays),
recent prediction trend (target delay change vs ``T - trend_lag_sec``), optional
vehicle position features (current stop sequence/progress), and historical
delay statistics computed from training-period labels only (expanding prior
service dates for training rows, full training window for test rows).  Future
GTFS-RT rows never enter features at T.

Baselines
---------
* ``baseline_seasonal_naive``: training-only median realized delay grouped by
  ``(feed_key, stop_id, hour_of_day)`` (falling back to stop median, feed
  median, then global median); MASE uses this as the naive scale.
* ``baseline_persistence``: latest predicted delay at the target stop at issue
  time T when a fresh trip prediction is available, otherwise
  ``baseline_seasonal_naive``.

Model
-----
LightGBM ``LGBMRegressor(objective="regression_l1")`` trained separately per
horizon with fixed, modest hyperparameters (no tuning on test folds).  Folds
come from :func:`aichi_transit.models.forecast.rolling_origin_folds` on whole
JST service dates (expanding window), so a trip/stop target can never appear in
both training and test windows.

Public API
----------
``join_rt_to_schedule(rt_df, schedule_df)``
    Pure Polars join deriving service date, scheduled epoch and delay.
``build_bus_feature_frame(events, ...)``
    Feature frame for realized target events (or supplied upcoming targets)
    for each horizon.
``train_and_backtest_bus_forecast(features, ...)``
    Rolling-origin backtest and optional final model; returns metrics, folds,
    diagnostics, feature importance, predictions and serving artifacts.
``predict_next_horizons(features, artifacts, ...)``
    JSON-friendly predictions for upcoming/available rows using saved
    artifacts.
``load_bus_events(...)`` / ``load_bus_vehicle_positions(...)``
    Read-only DuckDB loaders for the local archive (used by ``main`` only;
    tests never call them).
``main()``
    Live read-only evaluation that writes
    ``docs/data/bus_forecast_metrics.json`` and ``reports/bus_forecast.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
import polars as pl

from .. import config
from .forecast import metrics_by_group, rolling_origin_folds

__all__ = [
    "AICHI_COMMUNITY_BUS_FEEDS",
    "BASE_NUMERIC_FEATURES",
    "CATEGORICAL_FEATURES",
    "DEFAULT_HORIZONS_MIN",
    "DEFAULT_LGBM_PARAMS",
    "EVENT_KEYS",
    "FEATURE_FRAME_SCHEMA",
    "HISTORY_FEATURES",
    "MODEL_FEATURES",
    "apply_bus_baselines",
    "build_bus_feature_frame",
    "build_history_features",
    "derive_service_date_jst",
    "fit_bus_baselines",
    "join_rt_to_schedule",
    "load_bus_events",
    "load_bus_vehicle_positions",
    "main",
    "predict_next_horizons",
    "train_and_backtest_bus_forecast",
]

JST_OFFSET_SEC = 9 * 3600
AICHI_COMMUNITY_BUS_FEEDS = (
    "chitacity__chita-aiaibus",
    "owariasahicity__communitybus",
    "tokonamecity__Gruun",
)
DEFAULT_HORIZONS_MIN = (15, 30, 60)
EVENT_KEYS = ["feed_key", "trip_id", "service_date", "stop_sequence", "sched_epoch"]
TARGET_KEYS = ["feed_key", "trip_id", "service_date", "stop_sequence", "sched_epoch"]
TARGET_HISTORY_KEYS = ["feed_key", "trip_id", "service_date", "stop_sequence", "sched_epoch"]

# Default target/feature windows (seconds).
DEFAULT_MAX_SNAPSHOT_AGE_SEC = 600
DEFAULT_TARGET_STALE_SEC = 900
DEFAULT_TREND_LAG_SEC = 600
DEFAULT_PRIOR_WEIGHT = 10.0
DEFAULT_MIN_HISTORY_GROUP = 5

categorical_features = ("feed_code", "route_code", "stop_code")

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "regression_l1",
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 30,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": 1,
    "verbose": -1,
}

# Base model features available from schedule + real-time snapshots (before
# training-only historical stats and category codes are added in backtest).
BASE_NUMERIC_FEATURES = (
    "hour_of_day",
    "minute_of_hour",
    "day_of_week",
    "is_weekend",
    "stop_sequence",
    "total_stops",
    "progress_ratio",
    "stops_to_end",
    "snap_age_sec",
    "has_trip_pred",
    "pred_delay_target",
    "pred_age_sec",
    "trip_delay_mean",
    "trip_delay_min",
    "trip_delay_max",
    "trip_delay_std",
    "trip_pred_stop_count",
    "trip_min_stop_seq",
    "prev_stop_delay",
    "next_stop_delay",
    "delay_delta_prev",
    "delay_delta_next",
    "trend_delay_target",
    "pred_delay_change",
    "pred_delay_slope_per_min",
    "vehicle_current_stop_seq",
    "vehicle_stops_to_target",
    "vehicle_age_sec",
    "vehicle_in_transit",
)

HISTORY_FEATURES = (
    "hist_feed_mean",
    "hist_feed_hour_mean",
    "hist_stop_mean",
    "hist_stop_hour_mean",
    "hist_route_hour_mean",
    "hist_feed_hour_median",
    "hist_stop_median",
    "hist_stop_hour_median",
    "hist_feed_hour_count",
    "hist_stop_count",
    "hist_stop_hour_count",
    "hist_route_hour_count",
)

CATEGORICAL_SOURCES = ("feed_key", "route_id", "stop_id")
CATEGORICAL_FEATURES = categorical_features
MODEL_FEATURES = BASE_NUMERIC_FEATURES + HISTORY_FEATURES + CATEGORICAL_FEATURES

FEATURE_FRAME_SCHEMA: dict[str, pl.DataType] = {
    "feed_key": pl.Utf8,
    "trip_id": pl.Utf8,
    "route_id": pl.Utf8,
    "stop_id": pl.Utf8,
    "direction_id": pl.Utf8,
    "service_date": pl.Date,
    "stop_sequence": pl.Int64,
    "total_stops": pl.Int64,
    "sched_sec": pl.Int64,
    "sched_epoch": pl.Int64,
    "scheduled_time": pl.Datetime("us"),
    "horizon_min": pl.Int64,
    "issue_epoch": pl.Int64,
    "issue_time": pl.Datetime("us"),
    "y_true": pl.Float64,
    "target_captured_epoch": pl.Int64,
    "target_captured_at": pl.Datetime("us"),
    "feed_snap_epoch": pl.Int64,
    "snap_age_sec": pl.Int64,
    "hour_of_day": pl.Int32,
    "minute_of_hour": pl.Int32,
    "day_of_week": pl.Int32,
    "is_weekend": pl.Int8,
    "progress_ratio": pl.Float64,
    "stops_to_end": pl.Int64,
    "has_trip_pred": pl.Int8,
    "pred_delay_target": pl.Float64,
    "pred_age_sec": pl.Float64,
    "pred_captured_epoch": pl.Int64,
    "trip_delay_mean": pl.Float64,
    "trip_delay_min": pl.Float64,
    "trip_delay_max": pl.Float64,
    "trip_delay_std": pl.Float64,
    "trip_pred_stop_count": pl.Float64,
    "trip_min_stop_seq": pl.Float64,
    "prev_stop_delay": pl.Float64,
    "next_stop_delay": pl.Float64,
    "delay_delta_prev": pl.Float64,
    "delay_delta_next": pl.Float64,
    "trend_delay_target": pl.Float64,
    "pred_delay_change": pl.Float64,
    "pred_delay_slope_per_min": pl.Float64,
    "vehicle_speed_mps": pl.Float64,
    "vehicle_current_stop_seq": pl.Float64,
    "vehicle_stops_to_target": pl.Float64,
    "vehicle_age_sec": pl.Float64,
    "vehicle_in_transit": pl.Float64,
}

_EVENTS_SCHEMA: dict[str, pl.DataType] = {
    "feed_key": pl.Utf8,
    "captured_at": pl.Datetime("us"),
    "captured_epoch": pl.Int64,
    "trip_id": pl.Utf8,
    "route_id": pl.Utf8,
    "stop_id": pl.Utf8,
    "stop_sequence": pl.Int64,
    "direction_id": pl.Utf8,
    "total_stops": pl.Int64,
    "sched_sec": pl.Int64,
    "sched_epoch": pl.Int64,
    "pred_epoch": pl.Int64,
    "service_date": pl.Date,
    "delay_sec": pl.Float64,
}


def _require_columns(df: pl.DataFrame, required: Sequence[str], name: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _asof_join(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    left_on: str,
    right_on: str,
    by: str | list[str],
    strategy: str = "backward",
) -> pl.DataFrame:
    """join_asof wrapper suppressing Polars' by-group sortedness warning."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Sortedness of columns cannot be checked.*",
            category=UserWarning,
        )
        return left.join_asof(
            right,
            left_on=left_on,
            right_on=right_on,
            by=by,
            strategy=strategy,
        )


def _epoch_to_jst_expr(epoch_col: str | pl.Expr) -> pl.Expr:
    """Convert POSIX epoch seconds to naive JST datetime."""
    expr = pl.col(epoch_col) if isinstance(epoch_col, str) else epoch_col
    return (
        pl.from_epoch(expr.cast(pl.Int64), time_unit="s")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone("Asia/Tokyo")
        .dt.replace_time_zone(None)
    )


def _normalize_service_date(df: pl.DataFrame, col: str = "service_date") -> pl.DataFrame:
    dtype = df.schema.get(col)
    if dtype == pl.Utf8 or dtype == pl.String:
        return df.with_columns(
            pl.col(col).str.strptime(pl.Date, "%Y-%m-%d", strict=False).alias(col)
        )
    if dtype != pl.Date:
        return df.with_columns(pl.col(col).cast(pl.Date).alias(col))
    return df


def _empty_events_frame() -> pl.DataFrame:
    return pl.DataFrame(schema=_EVENTS_SCHEMA)


def _empty_feature_frame() -> pl.DataFrame:
    return pl.DataFrame(schema=FEATURE_FRAME_SCHEMA)


def derive_service_date_jst(pred_epoch: pl.Expr, sched_sec: pl.Expr) -> pl.Expr:
    """Derive GTFS service date (pl.Date) in JST from predicted epoch and schedule secs.

    Handles GTFS schedule times >= 24:00:00 by subtracting whole days from the
    JST calendar date of the predicted timestamp.  This mirrors the archive's
    derived service date convention.
    """
    days = ((pred_epoch.cast(pl.Int64) + JST_OFFSET_SEC) // 86400) - (
        sched_sec.cast(pl.Int64) // 86400
    )
    return pl.from_epoch(days.cast(pl.Int32), time_unit="d")


def _captured_epoch_expr(df: pl.DataFrame) -> pl.Expr:
    """Return an expression for POSIX captured epoch seconds.

    Prefers an existing ``captured_epoch`` column.  Otherwise ``captured_at``
    must exist; naive datetimes are interpreted as JST, tz-aware values are
    converted to JST before converting to POSIX seconds.
    """
    if "captured_epoch" in df.columns:
        return pl.col("captured_epoch").cast(pl.Int64)
    if "captured_at" not in df.columns:
        raise ValueError("rt frame requires captured_epoch or captured_at")
    dtype = df.schema["captured_at"]
    if isinstance(dtype, pl.Datetime):
        if dtype.time_zone is not None:
            naive_jst = (
                pl.col("captured_at").dt.convert_time_zone("Asia/Tokyo").dt.replace_time_zone(None)
            )
        else:
            naive_jst = pl.col("captured_at")
        return (naive_jst.dt.epoch("s") - JST_OFFSET_SEC).cast(pl.Int64)
    raise ValueError(f"unsupported captured_at dtype: {dtype}")


def _finalize_event_columns(joined: pl.DataFrame) -> pl.DataFrame:
    """Add service_date/sched_epoch/delay_sec/naive times and dedupe snapshots."""
    if joined.is_empty():
        return _empty_events_frame()
    required = [
        "feed_key",
        "captured_epoch",
        "trip_id",
        "route_id",
        "stop_id",
        "stop_sequence",
        "total_stops",
        "sched_sec",
        "pred_epoch",
    ]
    _require_columns(joined, required, "joined RT events")
    work = joined
    if "direction_id" not in work.columns:
        work = work.with_columns(pl.lit(None, dtype=pl.Utf8).alias("direction_id"))
    work = work.with_columns(
        [
            pl.col("feed_key").cast(pl.Utf8),
            pl.col("captured_epoch").cast(pl.Int64),
            pl.col("trip_id").cast(pl.Utf8),
            pl.col("route_id").cast(pl.Utf8),
            pl.col("stop_id").cast(pl.Utf8),
            pl.col("stop_sequence").cast(pl.Int64),
            pl.col("direction_id").cast(pl.Utf8),
            pl.col("total_stops").cast(pl.Int64),
            pl.col("sched_sec").cast(pl.Int64),
            pl.col("pred_epoch").cast(pl.Int64),
        ]
    )
    work = work.with_columns(
        derive_service_date_jst(pl.col("pred_epoch"), pl.col("sched_sec")).alias("service_date")
    )
    work = work.with_columns(
        (pl.col("service_date").cast(pl.Int32) * 86400 - JST_OFFSET_SEC + pl.col("sched_sec"))
        .cast(pl.Int64)
        .alias("sched_epoch")
    )
    work = work.with_columns(
        (pl.col("pred_epoch") - pl.col("sched_epoch")).cast(pl.Float64).alias("delay_sec"),
        _epoch_to_jst_expr("captured_epoch").alias("captured_at"),
    )
    out = work.select(list(_EVENTS_SCHEMA))
    out = out.unique(
        subset=["feed_key", "captured_epoch", "trip_id", "service_date", "stop_sequence"],
        keep="last",
        maintain_order=True,
    )
    return out.unique().sort(
        [
            "feed_key",
            "trip_id",
            "service_date",
            "stop_sequence",
            "captured_epoch",
        ]
    )


def join_rt_to_schedule(
    rt_df: pl.DataFrame,
    schedule_df: pl.DataFrame,
) -> pl.DataFrame:
    """Join raw RT stop-time updates to static stop_times and derive events.

    ``rt_df`` requires ``feed_key``, ``trip_id``, ``stop_sequence`` and either
    ``pred_epoch`` or ``arrival_time``/``departure_time`` (POSIX seconds), plus
    ``captured_epoch`` or ``captured_at`` (naive JST or tz-aware).  Optional
    ``stop_id`` (missing on Owariasahi), ``route_id`` (missing on Chita and
    Tokoname), ``arrival_time``/``departure_time`` and schedule-relationship
    columns are handled.  Rows with non-``SCHEDULED`` relationship (when the
    column exists) are dropped.

    ``schedule_df`` requires ``feed_key``, ``trip_id``, ``stop_sequence``,
    ``stop_id``, ``arrival_sec``, ``departure_sec``; optional ``route_id``,
    ``direction_id`` and ``total_stops`` (computed from row counts if absent).

    Predicted event time prefers ``arrival_time`` over ``departure_time`` and
    compares to ``arrival_sec`` (falling back to ``departure_sec``) when
    arrival is used, else to ``departure_sec``.  Rows without a schedule match
    or with a conflicting explicit ``stop_id`` are dropped.
    """
    rt_required = ["feed_key", "trip_id", "stop_sequence"]
    _require_columns(rt_df, rt_required, "rt_df")
    sched_required = [
        "feed_key",
        "trip_id",
        "stop_sequence",
        "stop_id",
        "arrival_sec",
        "departure_sec",
    ]
    _require_columns(schedule_df, sched_required, "schedule_df")
    if "pred_epoch" not in rt_df.columns and not (
        "arrival_time" in rt_df.columns or "departure_time" in rt_df.columns
    ):
        raise ValueError("rt_df requires pred_epoch or arrival_time/departure_time")
    if "captured_epoch" not in rt_df.columns and "captured_at" not in rt_df.columns:
        raise ValueError("rt_df requires captured_epoch or captured_at")
    if rt_df.is_empty() or schedule_df.is_empty():
        return _empty_events_frame()

    sched = schedule_df
    if "total_stops" not in sched.columns:
        sched = sched.with_columns(
            pl.len().over(["feed_key", "trip_id"]).cast(pl.Int64).alias("total_stops")
        )
    if "route_id" not in sched.columns:
        sched = sched.with_columns(pl.lit(None, dtype=pl.Utf8).alias("route_id"))
    if "direction_id" not in sched.columns:
        sched = sched.with_columns(pl.lit(None, dtype=pl.Utf8).alias("direction_id"))
    sched = sched.select(
        pl.col("feed_key").cast(pl.Utf8),
        pl.col("trip_id").cast(pl.Utf8),
        pl.col("stop_sequence").cast(pl.Int64).alias("stop_sequence"),
        pl.col("stop_id").cast(pl.Utf8).alias("_sched_stop_id"),
        pl.col("arrival_sec").cast(pl.Int64),
        pl.col("departure_sec").cast(pl.Int64),
        pl.col("route_id").cast(pl.Utf8).alias("_sched_route_id"),
        pl.col("direction_id").cast(pl.Utf8),
        pl.col("total_stops").cast(pl.Int64),
    ).unique(subset=["feed_key", "trip_id", "stop_sequence"], keep="first")

    rt = rt_df.with_columns(
        pl.col("feed_key").cast(pl.Utf8),
        pl.col("trip_id").cast(pl.Utf8),
        pl.col("stop_sequence").cast(pl.Int64),
        _captured_epoch_expr(rt_df).alias("captured_epoch"),
    )
    for rel_col in ("schedule_relationship", "stop_schedule_relationship"):
        if rel_col in rt.columns:
            rt = rt.filter(pl.col(rel_col).is_null() | (pl.col(rel_col) == "SCHEDULED"))
    if "pred_epoch" not in rt.columns:
        pred_cols = [c for c in ("arrival_time", "departure_time") if c in rt.columns]
        rt = rt.with_columns(
            pl.coalesce([pl.col(c).cast(pl.Int64) for c in pred_cols]).alias("pred_epoch")
        )
    if "arrival_time" in rt.columns and "departure_time" in rt.columns:
        arrival_used = pl.col("arrival_time").is_not_null()
    elif "arrival_time" in rt.columns:
        arrival_used = pl.lit(True)
    elif "departure_time" in rt.columns:
        arrival_used = pl.lit(False)
    else:
        arrival_used = pl.lit(True)
    rt = rt.with_columns(arrival_used.alias("_arrival_used"))
    if "stop_id" not in rt.columns:
        rt = rt.with_columns(pl.lit(None, dtype=pl.Utf8).alias("stop_id"))
    if "route_id" not in rt.columns:
        rt = rt.with_columns(pl.lit(None, dtype=pl.Utf8).alias("route_id"))
    rt = rt.select(
        pl.col("feed_key"),
        pl.col("captured_epoch"),
        pl.col("trip_id"),
        pl.col("route_id").cast(pl.Utf8),
        pl.col("stop_id").cast(pl.Utf8),
        pl.col("stop_sequence").cast(pl.Int64),
        pl.col("pred_epoch").cast(pl.Int64),
        pl.col("_arrival_used"),
    )
    joined = rt.join(sched, on=["feed_key", "trip_id", "stop_sequence"], how="inner")
    joined = joined.filter(
        pl.col("stop_id").is_null() | (pl.col("stop_id") == pl.col("_sched_stop_id"))
    ).with_columns(
        pl.coalesce([pl.col("stop_id"), pl.col("_sched_stop_id")]).alias("stop_id"),
        pl.coalesce([pl.col("route_id"), pl.col("_sched_route_id")]).alias("route_id"),
        pl.when(pl.col("_arrival_used"))
        .then(pl.coalesce([pl.col("arrival_sec"), pl.col("departure_sec")]))
        .otherwise(pl.coalesce([pl.col("departure_sec"), pl.col("arrival_sec")]))
        .cast(pl.Int64)
        .alias("sched_sec"),
    )
    joined = joined.filter(pl.col("pred_epoch").is_not_null() & pl.col("sched_sec").is_not_null())
    return _finalize_event_columns(joined)


def load_bus_events(
    rt_db_path: Path | str = config.RT_DB_PATH,
    static_db_path: Path | str = config.DB_PATH,
    feeds: Sequence[str] = AICHI_COMMUNITY_BUS_FEEDS,
    start_date: date | str | None = None,
    end_date: date | str | None = None,
) -> pl.DataFrame:
    """Load derived RT stop-time events for bus feeds from local DuckDB files.

    Read-only: attaches the static database read-only to the RT database and
    only issues SELECT statements.  ``feeds`` defaults to the three Aichi
    community-bus RT feeds.  Optional date bounds filter on the JST capture
    date (inclusive) to keep scratch analyses fast.
    """
    rt_path = Path(rt_db_path)
    static_path = Path(static_db_path)
    if not rt_path.exists():
        raise FileNotFoundError(f"RT DuckDB not found: {rt_path}")
    if not static_path.exists():
        raise FileNotFoundError(f"Static DuckDB not found: {static_path}")
    feed_list = list(feeds)
    if not feed_list:
        return _empty_events_frame()
    feed_sql = ", ".join("'" + str(f).replace("'", "''") + "'" for f in feed_list)
    static_sql = static_path.resolve().as_posix().replace("'", "''")
    con = duckdb.connect(rt_path.as_posix(), read_only=True)
    try:
        con.execute(f"ATTACH '{static_sql}' AS st (READ_ONLY)")
        filters = [
            f"u.feed_key IN ({feed_sql})",
            "u.schedule_relationship = 'SCHEDULED'",
            "u.stop_schedule_relationship = 'SCHEDULED'",
            "COALESCE(u.arrival_time, u.departure_time) IS NOT NULL",
        ]
        if start_date is not None:
            sd = start_date.isoformat() if isinstance(start_date, date) else str(start_date)
            filters.append(f"CAST(timezone('Asia/Tokyo', u.captured_at) AS DATE) >= DATE '{sd}'")
        if end_date is not None:
            ed = end_date.isoformat() if isinstance(end_date, date) else str(end_date)
            filters.append(f"CAST(timezone('Asia/Tokyo', u.captured_at) AS DATE) <= DATE '{ed}'")
        sql = f"""
            WITH sched AS (
                SELECT s.feed_key,
                       s.trip_id,
                       TRY_CAST(s.stop_sequence AS BIGINT) AS stop_sequence,
                       s.stop_id,
                       s.arrival_sec,
                       s.departure_sec,
                       tc.route_id AS static_route_id,
                       tc.direction_id,
                       count(*) OVER (PARTITION BY s.feed_key, s.trip_id) AS total_stops
                FROM st.stop_times_typed s
                LEFT JOIN st.trips_current tc
                  ON tc.feed_key = s.feed_key AND tc.trip_id = s.trip_id
                WHERE s.feed_key IN ({feed_sql})
            )
            SELECT u.feed_key,
                   CAST(epoch(u.captured_at) AS BIGINT) AS captured_epoch,
                   u.trip_id,
                   COALESCE(u.route_id, sc.static_route_id) AS route_id,
                   COALESCE(u.stop_id, sc.stop_id) AS stop_id,
                   u.stop_sequence,
                   COALESCE(u.arrival_time, u.departure_time) AS pred_epoch,
                   CASE
                       WHEN u.arrival_time IS NOT NULL
                           THEN COALESCE(sc.arrival_sec, sc.departure_sec)
                       ELSE COALESCE(sc.departure_sec, sc.arrival_sec)
                   END AS sched_sec,
                   sc.direction_id,
                   sc.total_stops
            FROM rt_stop_time_updates u
            JOIN sched sc
              ON sc.feed_key = u.feed_key
             AND sc.trip_id = u.trip_id
             AND sc.stop_sequence = u.stop_sequence
             AND (u.stop_id IS NULL OR sc.stop_id = u.stop_id)
            WHERE {" AND ".join(filters)}
        """
        cur = con.execute(sql)
        arrays = cur.fetchnumpy()
    finally:
        con.close()
    if not arrays or len(next(iter(arrays.values()))) == 0:
        return _empty_events_frame()
    joined = pl.DataFrame({name: arrays[name] for name in arrays})
    return _finalize_event_columns(joined)


def load_bus_vehicle_positions(
    rt_db_path: Path | str = config.RT_DB_PATH,
    feeds: Sequence[str] = AICHI_COMMUNITY_BUS_FEEDS,
) -> pl.DataFrame:
    """Load read-only vehicle positions for bus feeds (optional serving features)."""
    rt_path = Path(rt_db_path)
    if not rt_path.exists():
        raise FileNotFoundError(f"RT DuckDB not found: {rt_path}")
    feed_list = list(feeds)
    if not feed_list:
        return pl.DataFrame(
            schema={
                "feed_key": pl.Utf8,
                "captured_epoch": pl.Int64,
                "trip_id": pl.Utf8,
                "vehicle_speed_mps": pl.Float64,
                "vehicle_current_stop_seq": pl.Float64,
                "vehicle_current_status": pl.Utf8,
            }
        )
    feed_sql = ", ".join("'" + str(f).replace("'", "''") + "'" for f in feed_list)
    con = duckdb.connect(rt_path.as_posix(), read_only=True)
    try:
        sql = f"""
            SELECT feed_key,
                   CAST(epoch(captured_at) AS BIGINT) AS captured_epoch,
                   trip_id,
                   CAST(speed AS DOUBLE) AS vehicle_speed_mps,
                   CAST(current_stop_sequence AS DOUBLE) AS vehicle_current_stop_seq,
                   CAST(current_status AS VARCHAR) AS vehicle_current_status
            FROM rt_vehicle_positions
            WHERE feed_key IN ({feed_sql}) AND trip_id IS NOT NULL
        """
        arrays = con.execute(sql).fetchnumpy()
    finally:
        con.close()
    if not arrays or len(next(iter(arrays.values()))) == 0:
        return pl.DataFrame(
            schema={
                "feed_key": pl.Utf8,
                "captured_epoch": pl.Int64,
                "trip_id": pl.Utf8,
                "vehicle_speed_mps": pl.Float64,
                "vehicle_current_stop_seq": pl.Float64,
                "vehicle_current_status": pl.Utf8,
            }
        )
    return pl.DataFrame({name: arrays[name] for name in arrays})


def _state_columns(events: pl.DataFrame) -> tuple[list[str], pl.DataFrame]:
    """Enrich snapshot rows with trip-level stats and adjacent-stop delays."""
    snap_keys = ["feed_key", "trip_id", "service_date", "captured_epoch"]
    enr = events.sort(
        ["feed_key", "trip_id", "service_date", "captured_epoch", "stop_sequence"]
    ).with_columns(
        [
            pl.col("delay_sec").cast(pl.Float64).mean().over(snap_keys).alias("trip_delay_mean"),
            pl.col("delay_sec").cast(pl.Float64).min().over(snap_keys).alias("trip_delay_min"),
            pl.col("delay_sec").cast(pl.Float64).max().over(snap_keys).alias("trip_delay_max"),
            pl.col("delay_sec").cast(pl.Float64).std().over(snap_keys).alias("trip_delay_std"),
            pl.len().over(snap_keys).cast(pl.Float64).alias("trip_pred_stop_count"),
            pl.col("stop_sequence")
            .min()
            .over(snap_keys)
            .cast(pl.Float64)
            .alias("trip_min_stop_seq"),
            pl.col("delay_sec").cast(pl.Float64).shift(1).over(snap_keys).alias("prev_stop_delay"),
            pl.col("delay_sec").cast(pl.Float64).shift(-1).over(snap_keys).alias("next_stop_delay"),
        ]
    )
    enr = enr.with_columns(
        [
            (pl.col("delay_sec") - pl.col("prev_stop_delay")).alias("delay_delta_prev"),
            (pl.col("next_stop_delay") - pl.col("delay_sec")).alias("delay_delta_next"),
        ]
    )
    state_cols = [
        "pred_delay_target",
        "trip_delay_mean",
        "trip_delay_min",
        "trip_delay_max",
        "trip_delay_std",
        "trip_pred_stop_count",
        "trip_min_stop_seq",
        "prev_stop_delay",
        "next_stop_delay",
        "delay_delta_prev",
        "delay_delta_next",
    ]
    state = enr.select(
        pl.col("feed_key"),
        pl.col("trip_id"),
        pl.col("service_date"),
        pl.col("stop_sequence"),
        pl.col("captured_epoch").alias("pred_captured_epoch"),
        pl.col("delay_sec").cast(pl.Float64).alias("pred_delay_target"),
        *[pl.col(c).cast(pl.Float64) for c in state_cols[1:]],
    )
    return state_cols, state


def _derive_realized_targets(events: pl.DataFrame, target_stale_sec: int) -> pl.DataFrame:
    """Last pre-arrival prediction per stop event within target_stale_sec."""
    keys = ["feed_key", "trip_id", "service_date", "stop_sequence", "sched_epoch"]
    realized = (
        events.filter(
            (pl.col("captured_epoch") <= pl.col("sched_epoch"))
            & ((pl.col("sched_epoch") - pl.col("captured_epoch")) <= target_stale_sec)
        )
        .sort("captured_epoch")
        .group_by(keys, maintain_order=True)
        .last()
        .rename(
            {
                "captured_epoch": "target_captured_epoch",
                "captured_at": "target_captured_at",
                "delay_sec": "y_true",
            }
        )
    )
    select_cols = list(
        dict.fromkeys(
            [
                *keys,
                "route_id",
                "stop_id",
                "direction_id",
                "total_stops",
                "sched_sec",
                "y_true",
                "target_captured_epoch",
                "target_captured_at",
            ]
        )
    )
    return realized.select(select_cols).with_columns(
        pl.col("feed_key").cast(pl.Utf8),
        pl.col("stop_sequence").cast(pl.Int64),
        pl.col("sched_epoch").cast(pl.Int64),
        pl.col("sched_sec").cast(pl.Int64),
        pl.col("total_stops").cast(pl.Int64),
        pl.col("y_true").cast(pl.Float64),
        pl.col("target_captured_epoch").cast(pl.Int64),
    )


def _normalize_target_frame(target_events: pl.DataFrame) -> pl.DataFrame:
    required = [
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
    _require_columns(target_events, required, "target_events")
    work = _normalize_service_date(target_events)
    if "direction_id" not in work.columns:
        work = work.with_columns(pl.lit(None, dtype=pl.Utf8).alias("direction_id"))
    return work.with_columns(
        pl.col("feed_key").cast(pl.Utf8),
        pl.col("trip_id").cast(pl.Utf8),
        pl.col("route_id").cast(pl.Utf8),
        pl.col("stop_id").cast(pl.Utf8),
        pl.col("direction_id").cast(pl.Utf8),
        pl.col("stop_sequence").cast(pl.Int64),
        pl.col("sched_epoch").cast(pl.Int64),
        pl.col("sched_sec").cast(pl.Int64),
        pl.col("total_stops").cast(pl.Int64),
    )


def build_bus_feature_frame(
    events: pl.DataFrame,
    *,
    horizons_min: Sequence[int] = DEFAULT_HORIZONS_MIN,
    max_snapshot_age_sec: int = DEFAULT_MAX_SNAPSHOT_AGE_SEC,
    target_stale_sec: int = DEFAULT_TARGET_STALE_SEC,
    trend_lag_sec: int = DEFAULT_TREND_LAG_SEC,
    vehicle_positions: pl.DataFrame | None = None,
    target_events: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Build the per-horizon feature frame from derived RT stop-time events.

    Parameters
    ----------
    events
        Output of :func:`join_rt_to_schedule` / :func:`load_bus_events` with
        columns ``feed_key, captured_at, captured_epoch, trip_id, route_id,
        stop_id, stop_sequence, sched_sec, sched_epoch, service_date,
        delay_sec`` (and optionally ``direction_id, total_stops``).
    horizons_min
        Forecast horizons in minutes; target rows are emitted once per horizon
        with ``issue_epoch = sched_epoch - 60 * horizon_min``.
    max_snapshot_age_sec
        Maximum age of the latest feed snapshot at issue time T (also used as
        freshness bound for target-trip, vehicle and trend-probe state).
    target_stale_sec
        Realized target proxy uses the latest pre-arrival prediction within
        ``[sched_epoch - target_stale_sec, sched_epoch]``; events without one
        are excluded (unless ``target_events`` supplies unlabelled targets).
    trend_lag_sec
        Lag before T used to probe the previous target prediction for trend
        features.
    vehicle_positions
        Optional vehicle position rows (``feed_key, trip_id, captured_epoch``
        plus optional ``vehicle_current_stop_seq``, ``vehicle_speed_mps``,
        ``vehicle_current_status``).  Joined as-of T within ``max_snapshot_age_sec``.
    target_events
        Optional explicit target events (for serving upcoming stops) with
        columns ``feed_key, trip_id, service_date, stop_sequence, sched_epoch,
        sched_sec, stop_id, route_id, total_stops``.  When supplied, rows are
        included even without a realized label (``y_true`` is null); when
        ``None`` (default), only realized target events are returned.

    Returns
    -------
    Polars DataFrame with :data:`FEATURE_FRAME_SCHEMA` columns: one row per
    ``(target event, horizon)`` with metadata, ``y_true`` proxy and features.
    Rows are dropped when no fresh feed snapshot exists at T or when the
    realized target proxy is stale/missing.  Future rows (captured after T) do
    not affect features.  Empty/sparse inputs return an empty schema-stable
    frame.
    """
    horizons = [int(h) for h in horizons_min]
    if not horizons:
        raise ValueError("horizons_min must not be empty")
    if any(h <= 0 for h in horizons):
        raise ValueError("horizons_min entries must be positive")
    required_events = [
        "feed_key",
        "captured_epoch",
        "trip_id",
        "route_id",
        "stop_id",
        "stop_sequence",
        "sched_sec",
        "sched_epoch",
        "service_date",
        "delay_sec",
    ]
    _require_columns(events, required_events, "events")
    if events.is_empty():
        return _empty_feature_frame()

    work_events = _normalize_service_date(events)
    if "captured_at" not in work_events.columns:
        work_events = work_events.with_columns(
            _epoch_to_jst_expr("captured_epoch").alias("captured_at")
        )
    if "direction_id" not in work_events.columns:
        work_events = work_events.with_columns(pl.lit(None, dtype=pl.Utf8).alias("direction_id"))
    if "total_stops" not in work_events.columns:
        work_events = work_events.with_columns(
            pl.col("stop_sequence")
            .max()
            .over(["feed_key", "trip_id"])
            .cast(pl.Int64)
            .alias("total_stops")
        )
    work_events = work_events.with_columns(
        pl.col("feed_key").cast(pl.Utf8),
        pl.col("captured_epoch").cast(pl.Int64),
        pl.col("trip_id").cast(pl.Utf8),
        pl.col("route_id").cast(pl.Utf8),
        pl.col("stop_id").cast(pl.Utf8),
        pl.col("stop_sequence").cast(pl.Int64),
        pl.col("sched_sec").cast(pl.Int64),
        pl.col("sched_epoch").cast(pl.Int64),
        pl.col("delay_sec").cast(pl.Float64),
        pl.col("direction_id").cast(pl.Utf8),
        pl.col("total_stops").cast(pl.Int64),
    )

    realized = _derive_realized_targets(work_events, int(target_stale_sec))
    if target_events is None:
        targets = realized
        if targets.is_empty():
            return _empty_feature_frame()
    else:
        target_base = _normalize_target_frame(target_events)
        if target_base.is_empty():
            return _empty_feature_frame()
        labels = realized.select(
            *TARGET_KEYS, "y_true", "target_captured_epoch", "target_captured_at"
        )
        targets = target_base.join(labels, on=TARGET_KEYS, how="left").unique(
            subset=TARGET_KEYS, keep="first", maintain_order=True
        )

    state_cols, state = _state_columns(work_events)
    trend = work_events.select(
        pl.col("feed_key"),
        pl.col("trip_id"),
        pl.col("service_date"),
        pl.col("stop_sequence"),
        pl.col("captured_epoch").cast(pl.Int64).alias("trend_captured_epoch"),
        pl.col("delay_sec").cast(pl.Float64).alias("trend_delay_target"),
    )

    event_keys = ["feed_key", "trip_id", "service_date", "stop_sequence"]
    cand = targets.join(
        pl.DataFrame({"horizon_min": pl.Series("horizon_min", horizons, dtype=pl.Int64)}),
        how="cross",
    ).with_columns(
        (pl.col("sched_epoch") - pl.col("horizon_min") * 60).cast(pl.Int64).alias("issue_epoch")
    )
    cand = cand.with_columns(
        _epoch_to_jst_expr("issue_epoch").alias("issue_time"),
        _epoch_to_jst_expr("sched_epoch").alias("scheduled_time"),
        (((pl.col("sched_epoch") + JST_OFFSET_SEC) % 86400) // 3600)
        .cast(pl.Int32)
        .alias("hour_of_day"),
        (((pl.col("sched_epoch") + JST_OFFSET_SEC) % 3600) // 60)
        .cast(pl.Int32)
        .alias("minute_of_hour"),
        pl.col("service_date").dt.weekday().cast(pl.Int32).alias("day_of_week"),
    )
    cand = cand.with_columns(
        (pl.col("day_of_week") >= 6).cast(pl.Int8).alias("is_weekend"),
        pl.when(pl.col("total_stops") > 0)
        .then(pl.col("stop_sequence").cast(pl.Float64) / pl.col("total_stops").cast(pl.Float64))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("progress_ratio"),
        (pl.col("total_stops") - pl.col("stop_sequence")).cast(pl.Int64).alias("stops_to_end"),
    )
    cand = cand.with_row_index("_row_id")

    # Feed snapshot freshness at issue time T.
    feed_snaps = work_events.select(["feed_key", "captured_epoch"]).unique().sort("captured_epoch")
    cand = (
        _asof_join(
            cand.sort("issue_epoch"),
            feed_snaps,
            left_on="issue_epoch",
            right_on="captured_epoch",
            by="feed_key",
        )
        .rename({"captured_epoch": "feed_snap_epoch"})
        .with_columns(
            (pl.col("issue_epoch") - pl.col("feed_snap_epoch")).cast(pl.Int64).alias("snap_age_sec")
        )
    )
    cand = cand.filter(
        pl.col("feed_snap_epoch").is_not_null()
        & (pl.col("snap_age_sec") >= 0)
        & (pl.col("snap_age_sec") <= max_snapshot_age_sec)
    )
    if cand.is_empty():
        return _empty_feature_frame()

    # Target trip/stop prediction at T (latest snapshot <= T).
    cand = _asof_join(
        cand.sort("issue_epoch"),
        state.sort("pred_captured_epoch"),
        left_on="issue_epoch",
        right_on="pred_captured_epoch",
        by=event_keys,
    )
    cand = cand.with_columns(
        (pl.col("issue_epoch") - pl.col("pred_captured_epoch"))
        .cast(pl.Float64)
        .alias("pred_age_sec")
    )
    fresh = (
        pl.col("pred_captured_epoch").is_not_null()
        & (pl.col("pred_age_sec") >= 0)
        & (pl.col("pred_age_sec") <= max_snapshot_age_sec)
    ).fill_null(False)
    cand = cand.with_columns(
        [
            pl.when(fresh)
            .then(pl.col(c).cast(pl.Float64))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias(c)
            for c in state_cols
        ]
        + [fresh.cast(pl.Int8).alias("has_trip_pred")]
    )

    # Trend: target delay at T - trend_lag_sec vs latest <= probe.
    cand = cand.with_columns(
        (pl.col("issue_epoch") - trend_lag_sec).cast(pl.Int64).alias("_probe_epoch")
    ).sort("_probe_epoch")
    cand = _asof_join(
        cand,
        trend.sort("trend_captured_epoch"),
        left_on="_probe_epoch",
        right_on="trend_captured_epoch",
        by=event_keys,
    )
    trend_fresh = (
        pl.col("trend_captured_epoch").is_not_null()
        & ((pl.col("_probe_epoch") - pl.col("trend_captured_epoch")) <= max_snapshot_age_sec)
        & ((pl.col("_probe_epoch") - pl.col("trend_captured_epoch")) >= 0)
    ).fill_null(False)
    both_fresh = trend_fresh & (pl.col("pred_delay_target").is_not_null())
    cand = cand.with_columns(
        [
            pl.when(trend_fresh)
            .then(pl.col("trend_delay_target").cast(pl.Float64))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("trend_delay_target"),
            pl.when(both_fresh)
            .then(pl.col("pred_delay_target") - pl.col("trend_delay_target"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("pred_delay_change"),
        ]
    )
    cand = cand.with_columns(
        pl.when(both_fresh & (pl.col("pred_captured_epoch") > pl.col("trend_captured_epoch")))
        .then(
            pl.col("pred_delay_change")
            / ((pl.col("pred_captured_epoch") - pl.col("trend_captured_epoch")) / 60.0)
        )
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("pred_delay_slope_per_min")
    )

    # Optional vehicle position features as-of T (matched by feed + trip).
    if vehicle_positions is None or vehicle_positions.is_empty():
        cand = cand.with_columns(
            [
                pl.lit(None, dtype=pl.Float64).alias("vehicle_speed_mps"),
                pl.lit(None, dtype=pl.Float64).alias("vehicle_current_stop_seq"),
                pl.lit(None, dtype=pl.Float64).alias("vehicle_stops_to_target"),
                pl.lit(None, dtype=pl.Float64).alias("vehicle_age_sec"),
                pl.lit(None, dtype=pl.Float64).alias("vehicle_in_transit"),
            ]
        )
    else:
        vp = vehicle_positions
        _require_columns(vp, ["feed_key", "trip_id", "captured_epoch"], "vehicle_positions")
        if "vehicle_current_stop_seq" not in vp.columns:
            if "current_stop_sequence" in vp.columns:
                vp = vp.rename({"current_stop_sequence": "vehicle_current_stop_seq"})
            else:
                vp = vp.with_columns(
                    pl.lit(None, dtype=pl.Float64).alias("vehicle_current_stop_seq")
                )
        if "vehicle_speed_mps" not in vp.columns:
            if "speed" in vp.columns:
                vp = vp.rename({"speed": "vehicle_speed_mps"})
            else:
                vp = vp.with_columns(pl.lit(None, dtype=pl.Float64).alias("vehicle_speed_mps"))
        if "vehicle_current_status" not in vp.columns:
            if "current_status" in vp.columns:
                vp = vp.rename({"current_status": "vehicle_current_status"})
            else:
                vp = vp.with_columns(pl.lit(None, dtype=pl.Utf8).alias("vehicle_current_status"))
        vp = (
            vp.select(
                pl.col("feed_key").cast(pl.Utf8),
                pl.col("trip_id").cast(pl.Utf8),
                pl.col("captured_epoch").cast(pl.Int64).alias("_vp_captured_epoch"),
                pl.col("vehicle_speed_mps").cast(pl.Float64),
                pl.col("vehicle_current_stop_seq").cast(pl.Float64),
                pl.col("vehicle_current_status").cast(pl.Utf8),
            )
            .unique(subset=["feed_key", "trip_id", "_vp_captured_epoch"], keep="last")
            .sort("_vp_captured_epoch")
        )
        cand = _asof_join(
            cand.sort("issue_epoch"),
            vp,
            left_on="issue_epoch",
            right_on="_vp_captured_epoch",
            by=["feed_key", "trip_id"],
        )
        cand = cand.with_columns(
            (pl.col("issue_epoch") - pl.col("_vp_captured_epoch"))
            .cast(pl.Float64)
            .alias("_vehicle_age_sec_raw")
        )
        vfresh = (
            pl.col("_vp_captured_epoch").is_not_null()
            & (pl.col("_vehicle_age_sec_raw") >= 0)
            & (pl.col("_vehicle_age_sec_raw") <= max_snapshot_age_sec)
        ).fill_null(False)
        cand = cand.with_columns(
            [
                pl.when(vfresh)
                .then(pl.col("vehicle_speed_mps").cast(pl.Float64))
                .otherwise(pl.lit(None, dtype=pl.Float64))
                .alias("vehicle_speed_mps"),
                pl.when(vfresh)
                .then(pl.col("vehicle_current_stop_seq").cast(pl.Float64))
                .otherwise(pl.lit(None, dtype=pl.Float64))
                .alias("vehicle_current_stop_seq"),
                pl.when(vfresh)
                .then(pl.col("_vehicle_age_sec_raw").cast(pl.Float64))
                .otherwise(pl.lit(None, dtype=pl.Float64))
                .alias("vehicle_age_sec"),
                pl.when(vfresh & pl.col("vehicle_current_status").is_not_null())
                .then((pl.col("vehicle_current_status") == "IN_TRANSIT_TO").cast(pl.Float64))
                .otherwise(pl.lit(None, dtype=pl.Float64))
                .alias("vehicle_in_transit"),
            ]
        ).with_columns(
            (pl.col("stop_sequence").cast(pl.Float64) - pl.col("vehicle_current_stop_seq")).alias(
                "vehicle_stops_to_target"
            )
        )

    cand = cand.sort("_row_id")
    for col, dtype in FEATURE_FRAME_SCHEMA.items():
        if col not in cand.columns:
            cand = cand.with_columns(pl.lit(None, dtype=dtype).alias(col))
    out = cand.select(list(FEATURE_FRAME_SCHEMA)).with_columns(
        [pl.col(col).cast(dtype) for col, dtype in FEATURE_FRAME_SCHEMA.items()]
    )
    return out


def build_history_features(
    train_events: pl.DataFrame,
    eval_events: pl.DataFrame,
    *,
    use_prior_days: bool,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
) -> pl.DataFrame:
    """Add training-only hierarchical delay mean/count features to eval events.

    ``train_events`` needs ``feed_key, route_id, stop_id, hour_of_day,
    service_date, y_true``.  ``eval_events`` needs the same key columns (no
    label required).  When ``use_prior_days`` is True, each eval row uses only
    training rows with strictly earlier ``service_date`` (used for training
    rows inside a fold); when False, it uses all ``train_events`` (used for
    test/serving rows).  Smoothed means shrink toward their parent level with
    weight ``prior_weight``; missing keys fall back through feed-hour/feed/
    global levels.
    """
    _require_columns(
        train_events,
        ["feed_key", "route_id", "stop_id", "hour_of_day", "service_date", "y_true"],
        "train_events",
    )
    _require_columns(
        eval_events,
        ["feed_key", "route_id", "stop_id", "hour_of_day", "service_date"],
        "eval_events",
    )
    eval_drop = [c for c in HISTORY_FEATURES if c in eval_events.columns]
    base = eval_events.drop(eval_drop).with_row_index("_row_id")
    base = _normalize_service_date(base)
    train_norm = _normalize_service_date(train_events)
    if base.is_empty():
        empty = base.drop("_row_id")
        for col in HISTORY_FEATURES:
            empty = empty.with_columns(pl.lit(0.0, dtype=pl.Float64).alias(col))
        return empty
    if train_norm.is_empty():
        out = base
        for col in HISTORY_FEATURES:
            out = out.with_columns(pl.lit(0.0, dtype=pl.Float64).alias(col))
        return out.drop("_row_id")

    def join_prior(work: pl.DataFrame, keys: list[str], name: str) -> pl.DataFrame:
        daily = train_norm.group_by([*keys, "service_date"]).agg(
            pl.col("y_true").cast(pl.Float64).sum().alias("sum_y"),
            pl.len().cast(pl.Float64).alias("n_y"),
        )
        if use_prior_days:
            daily = (
                daily.sort([*keys, "service_date"])
                .with_columns(
                    (pl.col("sum_y").cum_sum().over(keys) - pl.col("sum_y")).alias("prior_sum"),
                    (pl.col("n_y").cum_sum().over(keys) - pl.col("n_y")).alias("prior_n"),
                )
                .select([*keys, "service_date", "prior_sum", "prior_n"])
            )
            joined = work.join(daily, on=[*keys, "service_date"], how="left", nulls_equal=True)
        else:
            totals = train_norm.group_by(keys).agg(
                pl.col("y_true").cast(pl.Float64).sum().alias("prior_sum"),
                pl.len().cast(pl.Float64).alias("prior_n"),
            )
            joined = work.join(totals, on=keys, how="left", nulls_equal=True)
        joined = joined.sort("_row_id").with_columns(
            pl.col("prior_sum").fill_null(0.0).alias(f"_{name}_sum"),
            pl.col("prior_n").fill_null(0.0).alias(f"_{name}_n"),
        )
        return joined.drop("prior_sum", "prior_n")

    # Global prior per row.
    if use_prior_days:
        daily_g = (
            train_norm.group_by("service_date")
            .agg(
                pl.col("y_true").cast(pl.Float64).sum().alias("prior_sum"),
                pl.len().cast(pl.Float64).alias("prior_n"),
            )
            .sort("service_date")
        )
        daily_g = daily_g.with_columns(
            (pl.col("prior_sum").cum_sum() - pl.col("prior_sum")).alias("prior_sum"),
            (pl.col("prior_n").cum_sum() - pl.col("prior_n")).alias("prior_n"),
        ).select(["service_date", "prior_sum", "prior_n"])
        work = base.join(daily_g, on="service_date", how="left")
    else:
        total_sum = float(train_norm["y_true"].cast(pl.Float64).sum())
        total_n = float(train_norm.height)
        work = base.with_columns(
            pl.lit(total_sum).alias("prior_sum"), pl.lit(total_n).alias("prior_n")
        )
    work = (
        work.with_columns(
            pl.col("prior_sum").fill_null(0.0).alias("_g_sum"),
            pl.col("prior_n").fill_null(0.0).alias("_g_n"),
        )
        .with_columns(
            pl.when(pl.col("_g_n") > 0)
            .then(pl.col("_g_sum") / pl.col("_g_n"))
            .otherwise(0.0)
            .alias("_g_mean")
        )
        .drop("prior_sum", "prior_n")
    )

    w = float(prior_weight)
    work = join_prior(work, ["feed_key"], "feed")
    work = work.with_columns(
        ((pl.col("_feed_sum") + w * pl.col("_g_mean")) / (pl.col("_feed_n") + w)).alias(
            "hist_feed_mean"
        )
    )
    work = join_prior(work, ["feed_key", "hour_of_day"], "feed_hour")
    work = work.with_columns(
        (
            (pl.col("_feed_hour_sum") + w * pl.col("hist_feed_mean")) / (pl.col("_feed_hour_n") + w)
        ).alias("hist_feed_hour_mean"),
        pl.col("_feed_hour_n").alias("hist_feed_hour_count"),
    )
    work = join_prior(work, ["feed_key", "stop_id"], "stop")
    work = work.with_columns(
        ((pl.col("_stop_sum") + w * pl.col("hist_feed_mean")) / (pl.col("_stop_n") + w)).alias(
            "hist_stop_mean"
        ),
        pl.col("_stop_n").alias("hist_stop_count"),
    )
    work = join_prior(work, ["feed_key", "stop_id", "hour_of_day"], "stop_hour")
    work = work.with_columns(
        (
            (pl.col("_stop_hour_sum") + w * pl.col("hist_stop_mean")) / (pl.col("_stop_hour_n") + w)
        ).alias("hist_stop_hour_mean"),
        pl.col("_stop_hour_n").alias("hist_stop_hour_count"),
    )
    work = join_prior(work, ["feed_key", "route_id", "hour_of_day"], "route_hour")
    work = work.with_columns(
        (
            (pl.col("_route_hour_sum") + w * pl.col("hist_feed_hour_mean"))
            / (pl.col("_route_hour_n") + w)
        ).alias("hist_route_hour_mean"),
        pl.col("_route_hour_n").alias("hist_route_hour_count"),
    )

    def join_prior_median(keys: list[str], name: str) -> pl.DataFrame:
        left = work.select(["_row_id", *keys, pl.col("service_date").alias("_eval_date")])
        right = train_norm.select(
            [*keys, pl.col("service_date").alias("_train_date"), pl.col("y_true")]
        )
        joined = left.join(right, on=keys, how="inner")
        if use_prior_days:
            joined = joined.filter(pl.col("_train_date") < pl.col("_eval_date"))
        agg = joined.group_by("_row_id").agg(
            pl.col("y_true").cast(pl.Float64).median().alias(f"_{name}_median")
        )
        return work.join(agg, on="_row_id", how="left").sort("_row_id")

    work = join_prior_median(["feed_key", "hour_of_day"], "feed_hour")
    work = work.with_columns(pl.col("_feed_hour_median").alias("hist_feed_hour_median"))
    work = join_prior_median(["feed_key", "stop_id"], "stop")
    work = work.with_columns(pl.col("_stop_median").alias("hist_stop_median"))
    work = join_prior_median(["feed_key", "stop_id", "hour_of_day"], "stop_hour")
    work = work.with_columns(pl.col("_stop_hour_median").alias("hist_stop_hour_median"))
    temp_cols = [
        "_row_id",
        "_g_sum",
        "_g_n",
        "_g_mean",
        "_feed_sum",
        "_feed_n",
        "_feed_hour_sum",
        "_feed_hour_n",
        "_stop_sum",
        "_stop_n",
        "_stop_hour_sum",
        "_stop_hour_n",
        "_route_hour_sum",
        "_route_hour_n",
        "_feed_hour_median",
        "_stop_median",
        "_stop_hour_median",
    ]
    work = work.drop([c for c in temp_cols if c in work.columns])
    return work.select(
        [c for c in eval_events.columns if c not in eval_drop] + list(HISTORY_FEATURES)
    )


def fit_bus_baselines(
    train_events: pl.DataFrame,
    *,
    min_group: int = DEFAULT_MIN_HISTORY_GROUP,
) -> dict[str, Any]:
    """Fit training-only seasonal-naive baseline tables (median delay).

    Returns a dict with ``stop_hour`` (feed, stop, hour), ``stop`` (feed,
    stop) and ``feed`` medians, each retaining only groups with at least
    ``min_group`` training observations, plus scalar ``global`` median.
    """
    empty = {
        "stop_hour": pl.DataFrame(
            schema={
                "feed_key": pl.Utf8,
                "stop_id": pl.Utf8,
                "hour_of_day": pl.Int32,
                "sh_median": pl.Float64,
            }
        ),
        "stop": pl.DataFrame(
            schema={
                "feed_key": pl.Utf8,
                "stop_id": pl.Utf8,
                "stop_median": pl.Float64,
            }
        ),
        "feed": pl.DataFrame(schema={"feed_key": pl.Utf8, "feed_median": pl.Float64}),
        "global": 0.0,
    }
    if train_events.is_empty():
        return empty
    required = ["feed_key", "stop_id", "hour_of_day", "y_true"]
    _require_columns(train_events, required, "train_events")
    train = train_events
    sh = (
        train.group_by(["feed_key", "stop_id", "hour_of_day"])
        .agg(
            pl.col("y_true").cast(pl.Float64).median().alias("sh_median"),
            pl.len().alias("_n"),
        )
        .filter(pl.col("_n") >= min_group)
        .select(["feed_key", "stop_id", "hour_of_day", "sh_median"])
    )
    st = (
        train.group_by(["feed_key", "stop_id"])
        .agg(
            pl.col("y_true").cast(pl.Float64).median().alias("stop_median"),
            pl.len().alias("_n"),
        )
        .filter(pl.col("_n") >= min_group)
        .select(["feed_key", "stop_id", "stop_median"])
    )
    fd = train.group_by("feed_key").agg(
        pl.col("y_true").cast(pl.Float64).median().alias("feed_median")
    )
    gm_value = train["y_true"].cast(pl.Float64).median()
    gm = float(gm_value) if gm_value is not None else 0.0
    return {
        "stop_hour": sh,
        "stop": st,
        "feed": fd,
        "global": gm,
    }


def apply_bus_baselines(
    eval_events: pl.DataFrame,
    tables: dict[str, Any],
) -> pl.DataFrame:
    """Apply fitted baseline tables, adding ``baseline_seasonal_naive``."""
    required = ["feed_key", "stop_id", "hour_of_day"]
    _require_columns(eval_events, required, "eval_events")
    work = eval_events
    for col in ("sh_median", "stop_median", "feed_median"):
        if col in work.columns:
            work = work.drop(col)
    sh = tables.get("stop_hour")
    if sh is None or sh.is_empty():
        work = work.with_columns(pl.lit(None, dtype=pl.Float64).alias("sh_median"))
    else:
        work = work.join(sh, on=["feed_key", "stop_id", "hour_of_day"], how="left")
        if "sh_median" not in work.columns:
            work = work.with_columns(pl.lit(None, dtype=pl.Float64).alias("sh_median"))
    st = tables.get("stop")
    if st is None or st.is_empty():
        work = work.with_columns(pl.lit(None, dtype=pl.Float64).alias("stop_median"))
    else:
        work = work.join(st, on=["feed_key", "stop_id"], how="left")
        if "stop_median" not in work.columns:
            work = work.with_columns(pl.lit(None, dtype=pl.Float64).alias("stop_median"))
    fd = tables.get("feed")
    if fd is None or fd.is_empty():
        work = work.with_columns(pl.lit(None, dtype=pl.Float64).alias("feed_median"))
    else:
        work = work.join(fd, on="feed_key", how="left")
        if "feed_median" not in work.columns:
            work = work.with_columns(pl.lit(None, dtype=pl.Float64).alias("feed_median"))
    global_median = float(tables.get("global", 0.0) or 0.0)
    expr = (
        pl.when(pl.col("sh_median").is_not_null())
        .then(pl.col("sh_median"))
        .when(pl.col("stop_median").is_not_null())
        .then(pl.col("stop_median"))
        .when(pl.col("feed_median").is_not_null())
        .then(pl.col("feed_median"))
        .otherwise(pl.lit(global_median))
    )
    work = work.with_columns(expr.cast(pl.Float64).alias("baseline_seasonal_naive"))
    return work.drop(["sh_median", "stop_median", "feed_median"])


def _safe_float(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return None if not math.isfinite(v) else v
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def _jsonable_value(value: Any) -> Any:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _jsonable_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable_value(v) for v in value]
    return _safe_float(value)


def _combined_metrics(
    preds: pl.DataFrame,
    group_cols: list[str],
) -> list[dict[str, Any]]:
    """Combine model and both baseline metric dicts using shared framework."""
    if preds.is_empty():
        return []
    model = metrics_by_group(
        preds,
        group_cols,
        y_pred_col="y_pred",
        y_naive_col="baseline_seasonal_naive",
    )
    pers = metrics_by_group(
        preds,
        group_cols,
        y_pred_col="baseline_persistence",
        y_naive_col="baseline_seasonal_naive",
    )
    seas = metrics_by_group(
        preds,
        group_cols,
        y_pred_col="baseline_seasonal_naive",
        y_naive_col="baseline_seasonal_naive",
    )
    pers_map = {tuple(rec.get(g) for g in group_cols): rec for rec in pers}
    seas_map = {tuple(rec.get(g) for g in group_cols): rec for rec in seas}
    out: list[dict[str, Any]] = []
    for rec in model:
        group_key = tuple(rec.get(g) for g in group_cols)
        row: dict[str, Any] = {g: _jsonable_value(rec.get(g)) for g in group_cols}
        model_m = {
            k: _jsonable_value(rec.get(k)) for k in ("n", "mae", "rmse", "wape", "smape", "mase")
        }
        p = pers_map.get(group_key, {})
        s = seas_map.get(group_key, {})
        pers_m = {
            k: _jsonable_value(p.get(k)) for k in ("n", "mae", "rmse", "wape", "smape", "mase")
        }
        seas_m = {
            k: _jsonable_value(s.get(k)) for k in ("n", "mae", "rmse", "wape", "smape", "mase")
        }

        def improvement(model_val: Any, base_val: Any) -> float | None:
            if model_val is None or base_val is None or base_val == 0:
                return None
            return _safe_float((base_val - model_val) / base_val)

        row["n"] = model_m["n"]
        row["model"] = model_m
        row["baseline_persistence"] = pers_m
        row["baseline_seasonal_naive"] = seas_m
        row["improvement"] = {
            "mae_vs_persistence": improvement(model_m["mae"], pers_m["mae"]),
            "mae_vs_seasonal_naive": improvement(model_m["mae"], seas_m["mae"]),
            "rmse_vs_persistence": improvement(model_m["rmse"], pers_m["rmse"]),
            "rmse_vs_seasonal_naive": improvement(model_m["rmse"], seas_m["rmse"]),
        }
        out.append(row)
    if group_cols:
        out.sort(key=lambda r: tuple((r.get(g) is None, r.get(g)) for g in group_cols))
    return out


def _error_diagnostics(preds: pl.DataFrame, group_cols: list[str]) -> list[dict[str, Any]]:
    if preds.is_empty():
        return []
    work = preds.with_columns(
        (pl.col("y_pred") - pl.col("y_true")).cast(pl.Float64).alias("_err"),
        (pl.col("y_pred") - pl.col("y_true")).abs().cast(pl.Float64).alias("_abs_err"),
    )
    aggs = [
        pl.len().cast(pl.Int64).alias("n"),
        pl.col("_err").mean().alias("bias"),
        pl.col("_abs_err").median().alias("median_ae"),
        pl.col("_abs_err").quantile(0.9).alias("p90_ae"),
        pl.col("_abs_err").quantile(0.95).alias("p95_ae"),
        (pl.col("_abs_err") > 120).mean().alias("frac_abs_err_gt_120s"),
        (pl.col("_abs_err") > 300).mean().alias("frac_abs_err_gt_300s"),
        pl.col("y_true").mean().alias("mean_y_true"),
        pl.col("y_true").median().alias("median_y_true"),
    ]
    groups = work.group_by(group_cols).agg(aggs) if group_cols else work.select(aggs)
    if group_cols:
        groups = groups.sort(group_cols)
    return [{k: _jsonable_value(v) for k, v in rec.items()} for rec in groups.to_dicts()]


def _availability_diagnostics(preds: pl.DataFrame) -> list[dict[str, Any]]:
    if preds.is_empty():
        return []
    work = preds.with_columns(
        pl.col("has_trip_pred").cast(pl.Float64).alias("_has_trip_pred"),
        pl.col("trend_delay_target").is_not_null().cast(pl.Float64).alias("_has_trend"),
        pl.col("vehicle_current_stop_seq").is_not_null().cast(pl.Float64).alias("_has_vp"),
    )
    aggs = [
        pl.len().cast(pl.Int64).alias("n"),
        pl.col("_has_trip_pred").mean().alias("frac_trip_pred_available"),
        pl.col("_has_trend").mean().alias("frac_trend_available"),
        pl.col("_has_vp").mean().alias("frac_vehicle_pos_available"),
        pl.col("snap_age_sec").cast(pl.Float64).mean().alias("mean_feed_snapshot_age_sec"),
        pl.col("y_true").mean().alias("mean_y_true"),
        pl.col("y_true").median().alias("median_y_true"),
    ]
    groups = work.group_by(["horizon_min", "feed_key"]).agg(aggs).sort(["horizon_min", "feed_key"])
    return [{k: _jsonable_value(v) for k, v in rec.items()} for rec in groups.to_dicts()]


def _encode_categories(
    train_df: pl.DataFrame | None,
    eval_df: pl.DataFrame,
    category_cols: tuple[str, ...],
    maps: dict[str, dict[Any, int]] | None = None,
) -> tuple[dict[str, dict[Any, int]], pl.DataFrame]:
    """Fit (or reuse) integer category maps and add ``*_code`` columns."""
    out_maps: dict[str, dict[Any, int]] = {}
    out = eval_df
    for col, code in zip(category_cols, CATEGORICAL_FEATURES, strict=True):
        if maps is not None:
            mapping = maps[col]
        else:
            assert train_df is not None
            vals = [v for v in train_df[col].unique().to_list() if v is not None]
            vals = sorted(vals, key=lambda v: str(v))
            mapping = {v: i for i, v in enumerate(vals)}
        out_maps[col] = mapping
        out = out.with_columns(
            pl.col(col)
            .replace_strict(mapping, default=-1, return_dtype=pl.Int32)
            .fill_null(-1)
            .alias(code)
        )
    return out_maps, out


def _matrix(df: pl.DataFrame, features: Sequence[str]) -> np.ndarray:
    X = (
        df.select([pl.col(c).cast(pl.Float64) for c in features])
        .to_numpy()
        .astype(np.float64, copy=False)
    )
    return X


def _new_lgbm(params: dict[str, Any]) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(**params)


def _default_empty_metrics() -> dict[str, Any]:
    empty_metric = {"n": 0, "mae": None, "rmse": None, "wape": None, "smape": None, "mase": None}
    return {
        "n": 0,
        "model": dict(empty_metric),
        "baseline_persistence": dict(empty_metric),
        "baseline_seasonal_naive": dict(empty_metric),
        "improvement": {
            "mae_vs_persistence": None,
            "mae_vs_seasonal_naive": None,
            "rmse_vs_persistence": None,
            "rmse_vs_seasonal_naive": None,
        },
    }


def _base_model_card(
    horizons: list[int],
    params: dict[str, Any],
    prior_weight: float,
    min_history_group: int,
) -> dict[str, Any]:
    return {
        "model_name": (
            "LightGBM L1 residual model anchored on baseline_persistence "
            "(LGBMRegressor, objective=regression_l1)"
        ),
        "prediction_formula": (
            "y_pred = anchor + LightGBM residual; anchor at test/serving time is "
            "baseline_persistence (latest fresh predicted delay at target stop at T, "
            "else baseline_seasonal_naive). For training rows without a trip "
            "prediction, anchor uses strictly prior-day historical median/mean proxy."
        ),
        "target_proxy": (
            "Realized delay proxy (seconds): latest pre-arrival GTFS-RT prediction "
            "(captured_at <= scheduled arrival, within target_stale_sec) minus scheduled "
            "arrival/departure epoch; positive = late."
        ),
        "target_unit": "seconds",
        "horizons_min": horizons,
        "model_per_horizon": True,
        "features": list(MODEL_FEATURES),
        "base_numeric_features": list(BASE_NUMERIC_FEATURES),
        "history_features": list(HISTORY_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "lgbm_params": dict(params),
        "baseline_seasonal_naive": (
            "Training-only median delay by (feed_key, stop_id, hour_of_day) with "
            f"min_group={min_history_group}, fallback stop median -> feed median -> "
            "global median -> 0. MASE naive scale."
        ),
        "baseline_persistence": (
            "Latest fresh predicted delay at target stop at issue time T, else "
            "baseline_seasonal_naive."
        ),
        "mase_scale": "baseline_seasonal_naive",
        "history_prior_weight": prior_weight,
        "min_history_group": min_history_group,
        "fold_time_axis": (
            "JST service_date midnight (naive datetime); rolling_origin_folds holds "
            "out whole service dates; latest service date is excluded from CV by the "
            "framework's t_max-exclusive anchor."
        ),
        "leakage_safeguards": [
            (
                "Features use only snapshots with captured_epoch <= issue_epoch "
                "(scheduled_epoch - 60 * horizon_min)."
            ),
            (
                "History stats for training rows use strictly earlier training service dates; "
                "test rows use training-window labels only."
            ),
            "Category maps and baseline medians are fitted on training rows only.",
            (
                "Fold assignment is by whole service date, so a trip/stop target and all "
                "its horizons are never split across train and test."
            ),
            "No random train/test split; no hyperparameter tuning on test rows.",
        ],
        "feature_window_defaults_sec": {
            "max_snapshot_age_sec": DEFAULT_MAX_SNAPSHOT_AGE_SEC,
            "target_stale_sec": DEFAULT_TARGET_STALE_SEC,
            "trend_lag_sec": DEFAULT_TREND_LAG_SEC,
        },
    }


def _fit_artifacts(
    features: pl.DataFrame,
    *,
    horizons: list[int],
    params: dict[str, Any],
    prior_weight: float,
    min_history_group: int,
    min_train_rows: int,
    model_card: dict[str, Any],
) -> dict[str, Any]:
    """Fit final per-horizon models and baseline/history tables on all labelled rows."""
    labelled = features.filter(pl.col("y_true").is_not_null())
    if labelled.is_empty():
        return {
            "models": {},
            "category_maps": {},
            "features": list(MODEL_FEATURES),
            "categorical_features": list(CATEGORICAL_FEATURES),
            "history_reference": pl.DataFrame(),
            "baseline_tables": fit_bus_baselines(pl.DataFrame()),
            "prior_weight": prior_weight,
            "min_history_group": min_history_group,
            "horizons_min": horizons,
            "trained_through_service_date": None,
            "model_card": model_card,
        }
    event_cols = [
        *TARGET_KEYS,
        "feed_key",
        "stop_id",
        "route_id",
        "hour_of_day",
        "y_true",
    ]
    event_cols = list(dict.fromkeys(event_cols))
    events = labelled.unique(subset=TARGET_KEYS, keep="first").select(event_cols)
    hist_events = build_history_features(
        events, events, use_prior_days=True, prior_weight=prior_weight
    )
    tables = fit_bus_baselines(events, min_group=min_history_group)
    labelled = labelled.join(
        hist_events.select([*TARGET_KEYS, *HISTORY_FEATURES]),
        on=TARGET_KEYS,
        how="left",
    )
    models: dict[int, lgb.LGBMRegressor] = {}
    labelled = labelled.with_columns(pl.col("y_true").cast(pl.Float64))
    labelled = labelled.with_columns(
        pl.coalesce(
            [
                pl.col("pred_delay_target"),
                pl.col("hist_stop_hour_median"),
                pl.col("hist_stop_median"),
                pl.col("hist_feed_hour_median"),
                pl.col("hist_feed_mean"),
            ]
        )
        .fill_null(0.0)
        .cast(pl.Float64)
        .alias("_anchor_train")
    )
    category_maps, labelled_enc = _encode_categories(labelled, labelled, CATEGORICAL_SOURCES)
    for h in horizons:
        df_h = labelled_enc.filter((pl.col("horizon_min") == h) & pl.col("y_true").is_not_null())
        if df_h.height < min_train_rows:
            continue
        X = _matrix(df_h, MODEL_FEATURES)
        y = (
            df_h["y_true"].cast(pl.Float64).to_numpy()
            - df_h["_anchor_train"].cast(pl.Float64).to_numpy()
        )
        model = _new_lgbm(params)
        cat_idx = [MODEL_FEATURES.index(c) for c in CATEGORICAL_FEATURES]
        model.fit(X, y, categorical_feature=cat_idx)
        models[int(h)] = model
    max_date = labelled["service_date"].max()
    return {
        "models": models,
        "category_maps": category_maps,
        "features": list(MODEL_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "history_reference": events,
        "baseline_tables": tables,
        "prior_weight": prior_weight,
        "min_history_group": min_history_group,
        "horizons_min": horizons,
        "trained_through_service_date": (
            max_date.isoformat() if isinstance(max_date, date) else max_date
        ),
        "model_card": model_card,
    }


def train_and_backtest_bus_forecast(
    features: pl.DataFrame,
    *,
    horizons_min: Sequence[int] = DEFAULT_HORIZONS_MIN,
    n_folds: int = 4,
    test_hours: float = 24.0,
    step_hours: float = 24.0,
    min_train_hours: float = 72.0,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
    min_history_group: int = DEFAULT_MIN_HISTORY_GROUP,
    min_train_rows: int = 20,
    lgbm_params: dict[str, Any] | None = None,
    fit_final_model: bool = True,
) -> dict[str, Any]:
    """Run rolling-origin backtest and optionally fit final serving models.

    Parameters
    ----------
    features
        Feature frame from :func:`build_bus_feature_frame` (must contain
        ``FEATURE_FRAME_SCHEMA`` columns including ``y_true`` and
        ``horizon_min``).
    horizons_min
        Horizons to evaluate; rows for other horizons are ignored.
    n_folds, test_hours, step_hours, min_train_hours
        Forwarded to :func:`rolling_origin_folds` over unique JST service dates
        (midnight naive datetimes).  Folds hold out whole service days.
    prior_weight, min_history_group
        History-feature smoothing weight and minimum baseline group size.
    min_train_rows
        Minimum training rows required to fit a horizon model in a fold.
    lgbm_params
        Overrides merged onto :data:`DEFAULT_LGBM_PARAMS`.
    fit_final_model
        Whether to fit final per-horizon models on all labelled rows and
        return them under ``artifacts`` for :func:`predict_next_horizons`.

    Returns
    -------
    dict with keys:
        ``status`` (``"ok"`` / ``"empty"`` / ``"insufficient_data"``),
        ``model_card``, ``folds``, ``metrics`` (``overall``, ``by_horizon``,
        ``by_feed``, ``by_horizon_feed``, ``by_horizon_day_type``,
        ``by_horizon_hour_bucket``, ``by_fold_horizon``),
        ``diagnostics`` (error quantiles, availability by horizon/feed),
        ``feature_importance`` (mean gain share per horizon), ``predictions``
        (Polars DataFrame with y_true/y_pred/baselines), and ``artifacts``
        (final models + history/baseline tables; Python objects, not JSON).
    """
    horizons = [int(h) for h in horizons_min]
    params = dict(DEFAULT_LGBM_PARAMS)
    if lgbm_params:
        params.update(lgbm_params)
    model_card = _base_model_card(horizons, params, prior_weight, min_history_group)
    _require_columns(features, list(FEATURE_FRAME_SCHEMA), "features")

    def empty_result(status: str) -> dict[str, Any]:
        empty_preds = pl.DataFrame(
            schema={
                "fold_id": pl.Int64,
                "horizon_min": pl.Int64,
                "feed_key": pl.Utf8,
                "route_id": pl.Utf8,
                "stop_id": pl.Utf8,
                "trip_id": pl.Utf8,
                "service_date": pl.Date,
                "stop_sequence": pl.Int64,
                "sched_epoch": pl.Int64,
                "issue_epoch": pl.Int64,
                "hour_of_day": pl.Int32,
                "is_weekend": pl.Int8,
                "day_type": pl.Utf8,
                "hour_bucket": pl.Utf8,
                "y_true": pl.Float64,
                "y_pred": pl.Float64,
                "baseline_persistence": pl.Float64,
                "baseline_seasonal_naive": pl.Float64,
                "has_trip_pred": pl.Int8,
                "snap_age_sec": pl.Int64,
                "pred_delay_target": pl.Float64,
                "trend_delay_target": pl.Float64,
                "vehicle_current_stop_seq": pl.Float64,
            }
        )
        return {
            "status": status,
            "model_card": model_card,
            "folds": [],
            "metrics": {
                "overall": _default_empty_metrics(),
                "by_horizon": [],
                "by_feed": [],
                "by_horizon_feed": [],
                "by_horizon_day_type": [],
                "by_horizon_hour_bucket": [],
                "by_fold_horizon": [],
            },
            "diagnostics": {
                "error_by_horizon": [],
                "error_by_horizon_feed": [],
                "availability_by_horizon_feed": [],
            },
            "feature_importance": {str(h): [] for h in horizons},
            "predictions": empty_preds,
            "artifacts": None,
        }

    if features.is_empty():
        res = empty_result("empty")
        if fit_final_model:
            res["artifacts"] = _fit_artifacts(
                features,
                horizons=horizons,
                params=params,
                prior_weight=prior_weight,
                min_history_group=min_history_group,
                min_train_rows=min_train_rows,
                model_card=model_card,
            )
        return res

    feat = _normalize_service_date(features)
    feat = feat.filter(pl.col("horizon_min").is_in(horizons) & pl.col("y_true").is_not_null())
    if feat.is_empty():
        res = empty_result("empty")
        if fit_final_model:
            res["artifacts"] = _fit_artifacts(
                feat,
                horizons=horizons,
                params=params,
                prior_weight=prior_weight,
                min_history_group=min_history_group,
                min_train_rows=min_train_rows,
                model_card=model_card,
            )
        return res

    feat = feat.with_columns(pl.col("service_date").cast(pl.Datetime("us")).alias("_fold_time"))
    unique_dates = sorted(set(feat["service_date"].to_list()))
    fold_times = [datetime.combine(d, datetime.min.time()) for d in unique_dates]
    folds = rolling_origin_folds(
        fold_times,
        n_folds=n_folds,
        test_hours=test_hours,
        step_hours=step_hours,
        min_train_hours=min_train_hours,
    )
    if not folds:
        res = empty_result("insufficient_data")
        if fit_final_model:
            res["artifacts"] = _fit_artifacts(
                feat.drop("_fold_time"),
                horizons=horizons,
                params=params,
                prior_weight=prior_weight,
                min_history_group=min_history_group,
                min_train_rows=min_train_rows,
                model_card=model_card,
            )
        return res

    pred_schema: dict[str, pl.DataType] = {
        "fold_id": pl.Int64,
        "horizon_min": pl.Int64,
        "feed_key": pl.Utf8,
        "route_id": pl.Utf8,
        "stop_id": pl.Utf8,
        "trip_id": pl.Utf8,
        "service_date": pl.Date,
        "stop_sequence": pl.Int64,
        "sched_epoch": pl.Int64,
        "issue_epoch": pl.Int64,
        "hour_of_day": pl.Int32,
        "is_weekend": pl.Int8,
        "day_type": pl.Utf8,
        "hour_bucket": pl.Utf8,
        "y_true": pl.Float64,
        "y_pred": pl.Float64,
        "baseline_persistence": pl.Float64,
        "baseline_seasonal_naive": pl.Float64,
        "has_trip_pred": pl.Int8,
        "snap_age_sec": pl.Int64,
        "pred_delay_target": pl.Float64,
        "trend_delay_target": pl.Float64,
        "vehicle_current_stop_seq": pl.Float64,
    }
    pred_rows: list[pl.DataFrame] = []
    fold_records: list[dict[str, Any]] = []
    importances: dict[int, list[np.ndarray]] = {h: [] for h in horizons}

    for fold in folds:
        train_all = feat.filter(pl.col("_fold_time") < fold.test_start)
        test_all = feat.filter(
            (pl.col("_fold_time") >= fold.test_start) & (pl.col("_fold_time") < fold.test_end)
        )
        fold_rec: dict[str, Any] = {
            "fold_id": fold.fold_id,
            "train_start": fold.train_start.isoformat() if fold.train_start else None,
            "train_end": fold.train_end.isoformat(),
            "test_start": fold.test_start.isoformat(),
            "test_end": fold.test_end.isoformat(),
            "n_train_rows": int(train_all.height),
            "n_test_rows": int(test_all.height),
            "horizons": {},
        }
        if train_all.is_empty() or test_all.is_empty():
            fold_rec["status"] = "skipped_empty_split"
            fold_records.append(fold_rec)
            continue

        train_ev = train_all.unique(subset=TARGET_KEYS, keep="first").select(
            [*TARGET_KEYS, "stop_id", "route_id", "hour_of_day", "y_true"]
        )
        test_ev = test_all.unique(subset=TARGET_KEYS, keep="first").select(
            [*TARGET_KEYS, "stop_id", "route_id", "hour_of_day"]
        )
        if train_ev.is_empty() or test_ev.is_empty():
            fold_rec["status"] = "skipped_empty_events"
            fold_records.append(fold_rec)
            continue
        train_hist = build_history_features(
            train_ev,
            train_ev,
            use_prior_days=True,
            prior_weight=prior_weight,
        )
        test_hist = build_history_features(
            train_ev,
            test_ev,
            use_prior_days=False,
            prior_weight=prior_weight,
        )
        baseline_tables = fit_bus_baselines(train_ev, min_group=min_history_group)
        test_hist = apply_bus_baselines(test_hist, baseline_tables)
        train_all = train_all.join(
            train_hist.select([*TARGET_KEYS, *HISTORY_FEATURES]), on=TARGET_KEYS, how="left"
        )
        test_all = test_all.join(
            test_hist.select([*TARGET_KEYS, "baseline_seasonal_naive", *HISTORY_FEATURES]),
            on=TARGET_KEYS,
            how="left",
        )
        train_all = train_all.with_columns(
            pl.coalesce(
                [
                    pl.col("pred_delay_target"),
                    pl.col("hist_stop_hour_median"),
                    pl.col("hist_stop_median"),
                    pl.col("hist_feed_hour_median"),
                    pl.col("hist_feed_mean"),
                ]
            )
            .fill_null(0.0)
            .cast(pl.Float64)
            .alias("_anchor_train")
        )
        test_all = test_all.with_columns(
            pl.coalesce([pl.col("pred_delay_target"), pl.col("baseline_seasonal_naive")])
            .cast(pl.Float64)
            .alias("baseline_persistence")
        )
        fold_status = "skipped_no_qualifying_horizon"
        for h in horizons:
            tr_h = train_all.filter(pl.col("horizon_min") == h)
            te_h = test_all.filter(pl.col("horizon_min") == h)
            if tr_h.height < min_train_rows:
                fold_rec["horizons"][str(h)] = {
                    "status": "skipped_insufficient_train",
                    "n_train": int(tr_h.height),
                    "n_test": int(te_h.height),
                }
                continue
            if te_h.is_empty():
                fold_rec["horizons"][str(h)] = {
                    "status": "skipped_empty_test",
                    "n_train": int(tr_h.height),
                    "n_test": 0,
                }
                continue
            maps, tr_enc = _encode_categories(tr_h, tr_h, CATEGORICAL_SOURCES)
            _, te_enc = _encode_categories(None, te_h, CATEGORICAL_SOURCES, maps)
            X_train = _matrix(tr_enc, MODEL_FEATURES)
            anchor_train = tr_enc["_anchor_train"].cast(pl.Float64).to_numpy()
            y_train = tr_h["y_true"].cast(pl.Float64).to_numpy() - anchor_train
            X_test = _matrix(te_enc, MODEL_FEATURES)
            anchor_test = te_enc["baseline_persistence"].cast(pl.Float64).to_numpy()
            model = _new_lgbm(params)
            cat_idx = [MODEL_FEATURES.index(c) for c in CATEGORICAL_FEATURES]
            model.fit(X_train, y_train, categorical_feature=cat_idx)
            pred = anchor_test + model.predict(X_test).astype(np.float64)
            imp = np.asarray(
                model.booster_.feature_importance(importance_type="gain"), dtype=np.float64
            )
            importances[h].append(imp)
            te_enc = te_enc.with_columns(
                pl.Series("y_pred", pred, dtype=pl.Float64),
                pl.lit(int(fold.fold_id)).cast(pl.Int64).alias("fold_id"),
                pl.when(pl.col("is_weekend") == 1)
                .then(pl.lit("weekend"))
                .otherwise(pl.lit("weekday"))
                .alias("day_type"),
                pl.when(pl.col("hour_of_day") < 10)
                .then(pl.lit("morning_06_09"))
                .when(pl.col("hour_of_day") < 14)
                .then(pl.lit("midday_10_13"))
                .when(pl.col("hour_of_day") < 18)
                .then(pl.lit("afternoon_14_17"))
                .when(pl.col("hour_of_day") < 22)
                .then(pl.lit("evening_18_21"))
                .otherwise(pl.lit("night_00_05"))
                .alias("hour_bucket"),
            )
            p = te_enc.select(list(pred_schema)).with_columns(
                [pl.col(col).cast(dtype) for col, dtype in pred_schema.items()]
            )
            pred_rows.append(p)
            fold_rec["horizons"][str(h)] = {
                "status": "ok",
                "n_train": int(tr_h.height),
                "n_test": int(te_h.height),
            }
            fold_status = "ok"
        fold_rec["status"] = fold_status
        fold_records.append(fold_rec)

    if not pred_rows:
        res = empty_result("insufficient_data")
        res["folds"] = fold_records
        if fit_final_model:
            res["artifacts"] = _fit_artifacts(
                feat.drop("_fold_time"),
                horizons=horizons,
                params=params,
                prior_weight=prior_weight,
                min_history_group=min_history_group,
                min_train_rows=min_train_rows,
                model_card=model_card,
            )
        return res

    preds = pl.concat(pred_rows, how="vertical").with_columns(
        [pl.col(col).cast(dtype) for col, dtype in pred_schema.items()]
    )
    metrics = {
        "overall": _combined_metrics(preds, [])[0],
        "by_horizon": _combined_metrics(preds, ["horizon_min"]),
        "by_feed": _combined_metrics(preds, ["feed_key"]),
        "by_horizon_feed": _combined_metrics(preds, ["horizon_min", "feed_key"]),
        "by_horizon_day_type": _combined_metrics(preds, ["horizon_min", "day_type"]),
        "by_horizon_hour_bucket": _combined_metrics(preds, ["horizon_min", "hour_bucket"]),
        "by_fold_horizon": _combined_metrics(preds, ["fold_id", "horizon_min"]),
    }
    diagnostics = {
        "error_by_horizon": _error_diagnostics(preds, ["horizon_min"]),
        "error_by_horizon_feed": _error_diagnostics(preds, ["horizon_min", "feed_key"]),
        "availability_by_horizon_feed": _availability_diagnostics(preds),
    }
    feature_importance: dict[str, list[dict[str, Any]]] = {}
    for h in horizons:
        imps = importances.get(h, [])
        if not imps:
            feature_importance[str(h)] = []
            continue
        avg = np.mean(np.vstack(imps), axis=0)
        total = float(avg.sum())
        order = sorted(range(len(MODEL_FEATURES)), key=lambda i: (-avg[i], MODEL_FEATURES[i]))
        feature_importance[str(h)] = [
            {
                "feature": MODEL_FEATURES[i],
                "gain": _safe_float(avg[i]),
                "gain_share": _safe_float(avg[i] / total) if total > 0 else 0.0,
            }
            for i in order
        ]

    artifacts = None
    if fit_final_model:
        artifacts = _fit_artifacts(
            feat.drop("_fold_time"),
            horizons=horizons,
            params=params,
            prior_weight=prior_weight,
            min_history_group=min_history_group,
            min_train_rows=min_train_rows,
            model_card=model_card,
        )
    labelled = feat.filter(pl.col("y_true").is_not_null())
    model_card["n_labelled_rows"] = int(labelled.height)
    model_card["n_labelled_events"] = int(
        labelled.unique(subset=TARGET_KEYS).height if not labelled.is_empty() else 0
    )
    model_card["service_date_min"] = unique_dates[0].isoformat() if unique_dates else None
    model_card["service_date_max"] = unique_dates[-1].isoformat() if unique_dates else None
    model_card["final_model_trained"] = bool(artifacts is not None and artifacts.get("models"))
    if artifacts is not None:
        artifacts["model_card"] = model_card
    return {
        "status": "ok",
        "model_card": model_card,
        "folds": fold_records,
        "metrics": metrics,
        "diagnostics": diagnostics,
        "feature_importance": feature_importance,
        "predictions": preds,
        "artifacts": artifacts,
    }


def predict_next_horizons(
    features: pl.DataFrame,
    artifacts: dict[str, Any],
    *,
    as_of_epoch: int | None = None,
    top_n: int | None = None,
) -> list[dict[str, Any]]:
    """Predict upcoming/selected rows with serving artifacts.

    ``features`` must follow :data:`FEATURE_FRAME_SCHEMA` (rows may have null
    ``y_true``).  History features and seasonal-naive baselines are recomputed
    strictly from ``artifacts["history_reference"]`` (training labels), then
    the saved per-horizon models produce ``y_pred``.  ``as_of_epoch`` keeps
    rows with ``issue_epoch <= as_of_epoch <= sched_epoch``.  Rows are sorted by
    ``(sched_epoch, horizon_min, feed_key, trip_id, stop_sequence)`` and
    truncated to ``top_n`` when given.  Returns JSON-serializable dicts with
    prediction, baselines, target metadata and model name.
    """
    if artifacts is None or not artifacts.get("models"):
        return []
    _require_columns(
        features,
        ["feed_key", "trip_id", "service_date", "stop_sequence", "sched_epoch"],
        "features",
    )
    models: dict[int, lgb.LGBMRegressor] = artifacts["models"]
    if features.is_empty():
        return []
    work = _normalize_service_date(features)
    work = work.filter(pl.col("horizon_min").is_in(list(models.keys())))
    if work.is_empty():
        return []
    required_feat = list(BASE_NUMERIC_FEATURES) + ["stop_id", "route_id", "hour_of_day"]
    # Derived columns require calendar/static inputs; if caller supplied raw
    # rows without progress fields, compute them from available columns.
    if "progress_ratio" not in work.columns:
        work = work.with_columns(
            pl.when(pl.col("total_stops") > 0)
            .then(pl.col("stop_sequence").cast(pl.Float64) / pl.col("total_stops").cast(pl.Float64))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("progress_ratio")
        )
    if "stops_to_end" not in work.columns:
        work = work.with_columns(
            (pl.col("total_stops") - pl.col("stop_sequence")).cast(pl.Int64).alias("stops_to_end")
        )
    _require_columns(work, required_feat, "features")

    event_cols = [*TARGET_KEYS, "feed_key", "stop_id", "route_id", "hour_of_day"]
    event_cols = list(dict.fromkeys(event_cols))
    events = work.unique(subset=TARGET_KEYS, keep="first").select(event_cols)
    history_ref = artifacts.get("history_reference")
    if history_ref is None or history_ref.is_empty():
        for col in HISTORY_FEATURES:
            events = events.with_columns(pl.lit(0.0, dtype=pl.Float64).alias(col))
        events = apply_bus_baselines(
            events, artifacts.get("baseline_tables", fit_bus_baselines(pl.DataFrame()))
        )
    else:
        prior_weight = float(artifacts.get("prior_weight", DEFAULT_PRIOR_WEIGHT))
        events = build_history_features(
            history_ref,
            events,
            use_prior_days=False,
            prior_weight=prior_weight,
        )
        events = apply_bus_baselines(events, artifacts["baseline_tables"])
    work = work.drop(
        [
            c
            for c in ("baseline_seasonal_naive", "baseline_persistence", *HISTORY_FEATURES)
            if c in work.columns
        ]
    )
    work = work.join(
        events.select([*TARGET_KEYS, "baseline_seasonal_naive", *HISTORY_FEATURES]),
        on=TARGET_KEYS,
        how="left",
    )
    maps = artifacts.get("category_maps", {})
    feature_list = list(artifacts.get("features", MODEL_FEATURES))
    _maps, work = _encode_categories(None, work, CATEGORICAL_SOURCES, maps)
    work = work.with_columns(
        pl.coalesce([pl.col("pred_delay_target"), pl.col("baseline_seasonal_naive")])
        .cast(pl.Float64)
        .alias("baseline_persistence")
    )
    out_frames: list[pl.DataFrame] = []
    for h, model in models.items():
        work_h = work.filter(pl.col("horizon_min") == h)
        if work_h.is_empty():
            continue
        X = _matrix(work_h, feature_list)
        anchor = work_h["baseline_persistence"].cast(pl.Float64).to_numpy()
        pred = anchor + model.predict(X).astype(np.float64)
        work_h = work_h.with_columns(pl.Series("y_pred", pred, dtype=pl.Float64))
        out_frames.append(work_h)
    if not out_frames:
        return []
    out = pl.concat(out_frames, how="vertical_relaxed")
    if as_of_epoch is not None:
        out = out.filter(
            (pl.col("issue_epoch") <= as_of_epoch) & (pl.col("sched_epoch") >= as_of_epoch)
        )
    out = out.sort(["sched_epoch", "horizon_min", "feed_key", "trip_id", "stop_sequence"])
    if top_n is not None:
        out = out.head(int(top_n))
    model_name = artifacts.get("model_card", {}).get(
        "model_name", "LightGBM L1 (LGBMRegressor, objective=regression_l1)"
    )
    records: list[dict[str, Any]] = []
    for row in out.to_dicts():
        records.append(
            {
                "feed_key": row.get("feed_key"),
                "trip_id": row.get("trip_id"),
                "route_id": row.get("route_id"),
                "stop_id": row.get("stop_id"),
                "service_date": (
                    row["service_date"].isoformat()
                    if isinstance(row.get("service_date"), date)
                    else row.get("service_date")
                ),
                "stop_sequence": row.get("stop_sequence"),
                "horizon_min": row.get("horizon_min"),
                "issue_epoch": row.get("issue_epoch"),
                "issue_time": (
                    row["issue_time"].isoformat()
                    if isinstance(row.get("issue_time"), datetime)
                    else row.get("issue_time")
                ),
                "scheduled_epoch": row.get("sched_epoch"),
                "scheduled_time": (
                    row["scheduled_time"].isoformat()
                    if isinstance(row.get("scheduled_time"), datetime)
                    else row.get("scheduled_time")
                ),
                "y_pred": _jsonable_value(row.get("y_pred")),
                "baseline_persistence": _jsonable_value(row.get("baseline_persistence")),
                "baseline_seasonal_naive": _jsonable_value(row.get("baseline_seasonal_naive")),
                "y_true": _jsonable_value(row.get("y_true")),
                "model_name": model_name,
            }
        )
    return records


# ---------------------------------------------------------------------------
# Live evaluation + report rendering (read-only against local archive)
# ---------------------------------------------------------------------------


def _coverage_summary(features: pl.DataFrame, events: pl.DataFrame) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "rt_event_rows": int(events.height),
        "rt_feeds": sorted(set(events["feed_key"].to_list())) if not events.is_empty() else [],
        "rt_service_date_min": (
            events["service_date"].min().isoformat() if not events.is_empty() else None
        ),
        "rt_service_date_max": (
            events["service_date"].max().isoformat() if not events.is_empty() else None
        ),
        "feature_rows": int(features.height),
        "realized_target_events": (
            int(features.unique(subset=TARGET_KEYS).height) if not features.is_empty() else 0
        ),
        "by_horizon_feed": [],
        "delay_proxy_by_feed": [],
    }
    if features.is_empty():
        return summary
    avail = (
        features.group_by(["horizon_min", "feed_key"])
        .agg(
            pl.len().cast(pl.Int64).alias("n"),
            pl.col("has_trip_pred").cast(pl.Float64).mean().alias("frac_trip_pred_available"),
            pl.col("trend_delay_target")
            .is_not_null()
            .cast(pl.Float64)
            .mean()
            .alias("frac_trend_available"),
            pl.col("snap_age_sec").cast(pl.Float64).mean().alias("mean_feed_snapshot_age_sec"),
            pl.col("y_true").mean().alias("mean_y_true"),
            pl.col("y_true").median().alias("median_y_true"),
        )
        .sort(["horizon_min", "feed_key"])
    )
    summary["by_horizon_feed"] = [
        {k: _jsonable_value(v) for k, v in rec.items()} for rec in avail.to_dicts()
    ]
    events_df = features.unique(subset=TARGET_KEYS, keep="first")
    delay = (
        events_df.group_by("feed_key")
        .agg(
            pl.len().cast(pl.Int64).alias("n_events"),
            pl.col("y_true").mean().alias("mean_delay_sec"),
            pl.col("y_true").median().alias("median_delay_sec"),
            pl.col("y_true").quantile(0.1).alias("p10_delay_sec"),
            pl.col("y_true").quantile(0.9).alias("p90_delay_sec"),
            pl.col("y_true").min().alias("min_delay_sec"),
            pl.col("y_true").max().alias("max_delay_sec"),
        )
        .sort("feed_key")
    )
    summary["delay_proxy_by_feed"] = [
        {k: _jsonable_value(v) for k, v in rec.items()} for rec in delay.to_dicts()
    ]
    return summary


def _pct(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return "n/a"


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def render_bus_report(
    result: dict[str, Any],
    coverage: dict[str, Any],
    *,
    run_timestamp: str | None = None,
) -> str:
    """Render the human-readable Markdown report from backtest + coverage."""
    lines: list[str] = []
    mc = result.get("model_card", {})
    status = result.get("status", "unknown")
    lines.append("# Bus delay short-horizon forecast — Layer B backtest")
    lines.append("")
    if run_timestamp:
        lines.append(f"Run timestamp (UTC): **{run_timestamp}**")
        lines.append("")
    lines.append(
        f"Status: **{status} / exploratory research backtest** on the local GTFS-RT "
        "archive (read-only). Numbers below are computed from the archived predictions, "
        "not from observed bus arrivals. Results should be read with the limitations in "
        "the final section."
    )
    lines.append("")
    lines.append("## 1. Data coverage")
    lines.append("")
    feeds = ", ".join(f"`{f}`" for f in coverage.get("rt_feeds", []))
    lines.append(f"- RT stop-time update rows loaded: **{coverage.get('rt_event_rows', 0):,}**")
    lines.append(
        f"- Service dates in archive slice: **{coverage.get('rt_service_date_min')}** → "
        f"**{coverage.get('rt_service_date_max')}**"
    )
    lines.append(f"- Feeds: {feeds or 'n/a'}")
    lines.append(
        f"- Realized target events with complete issue-time features: "
        f"**{coverage.get('realized_target_events', 0):,}**"
    )
    lines.append(f"- Feature rows (events × horizons): **{coverage.get('feature_rows', 0):,}**")
    lines.append("")
    lines.append("Availability per horizon and feed:")
    lines.append("")
    lines.append(
        "| Horizon (min) | Feed | Rows | Trip prediction fresh at T | Trend available | "
        "Mean snapshot age (s) | Mean target delay proxy (s) | Median (s) |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
    for rec in coverage.get("by_horizon_feed", []):
        lines.append(
            f"| {rec.get('horizon_min')} | {rec.get('feed_key')} | {rec.get('n', 0):,} | "
            f"{_pct(rec.get('frac_trip_pred_available'))} | "
            f"{_pct(rec.get('frac_trend_available'))} | "
            f"{_fmt(rec.get('mean_feed_snapshot_age_sec'), 1)} | "
            f"{_fmt(rec.get('mean_y_true'), 1)} | {_fmt(rec.get('median_y_true'), 1)} |"
        )
    lines.append("")
    lines.append("Realized delay proxy distribution by feed (unique events):")
    lines.append("")
    lines.append(
        "| Feed | Events | Mean (s) | Median (s) | P10 (s) | P90 (s) | Min (s) | Max (s) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for rec in coverage.get("delay_proxy_by_feed", []):
        lines.append(
            f"| {rec.get('feed_key')} | {rec.get('n_events', 0):,} | "
            f"{_fmt(rec.get('mean_delay_sec'), 1)} | {_fmt(rec.get('median_delay_sec'), 1)} | "
            f"{_fmt(rec.get('p10_delay_sec'), 1)} | {_fmt(rec.get('p90_delay_sec'), 1)} | "
            f"{_fmt(rec.get('min_delay_sec'), 1)} | {_fmt(rec.get('max_delay_sec'), 1)} |"
        )
    lines.append("")
    lines.append("## 2. Target definition, exclusions and leakage safeguards")
    lines.append("")
    lines.append(
        "- **Target proxy (no observed-arrival ground truth):** for each scheduled stop event "
        "`(feed_key, trip_id, service_date, stop_sequence)`, realized delay is the delay in the "
        "**last pre-arrival GTFS-RT prediction** captured in "
        "`[scheduled_epoch - target_stale_sec, scheduled_epoch]` (`target_stale_sec = "
        "900 s`). The prediction time is `COALESCE(arrival_time, departure_time)` minus the "
        "matching static schedule time (`arrival_sec`, else `departure_sec`). Positive delay = "
        "late; unit is seconds."
    )
    lines.append(
        "- **Service date derivation:** feeds omit `start_date`; JST service date is derived "
        "from the predicted timestamp and static schedule seconds, including GTFS times ≥ "
        "24:00:00."
    )
    lines.append(
        "- **Exclusions:** rows with non-`SCHEDULED` schedule relationship, missing predicted "
        "time, missing static schedule match, conflicting `stop_id`, no pre-arrival prediction "
        "within 15 min before scheduled time, or no fresh feed snapshot at issue time T "
        "(`max_snapshot_age_sec = 600 s`) are excluded. Target-trip, trend-probe and vehicle "
        "state are treated as missing when their last snapshot at T is older than 600 s."
    )
    lines.append(
        "- **Issue time:** for horizon h minutes, `T = scheduled_epoch - 60·h`; features use "
        "only snapshots with `captured_epoch ≤ T` and static schedule data known in advance."
    )
    lines.append(
        "- **Fold separation:** rolling-origin folds are built on whole JST service dates "
        "(`rolling_origin_folds`); a trip/stop target (and all three horizons) lives entirely "
        "in one service date, so it cannot appear in both training and test. The newest "
        "service date is excluded from CV by the framework's `t_max`-exclusive anchor."
    )
    lines.append(
        "- **Training-only statistics:** historical delay features use strictly earlier "
        "training service dates for training rows and training-window labels only for test "
        "rows; category maps and seasonal-naive medians are fitted on training rows only. "
        "No hyperparameter tuning is performed on test folds."
    )
    lines.append("")
    lines.append("## 3. Method")
    lines.append("")
    lines.append(
        '- **Model:** LightGBM `LGBMRegressor(objective="regression_l1")` predicting the '
        "residual over an anchor: `y_pred = anchor + model`. At test/serving time the anchor is "
        "`baseline_persistence` (latest fresh target-stop prediction at T, else "
        "`baseline_seasonal_naive`); for training rows without a trip prediction the anchor is "
        "the strictly prior-day historical median/mean proxy (no label leakage). One model per "
        "horizon (15/30/60 min), fixed hyperparameters. Key parameters: "
        + ", ".join(
            f"`{k}={v}`"
            for k, v in mc.get("lgbm_params", {}).items()
            if k
            in (
                "n_estimators",
                "learning_rate",
                "num_leaves",
                "min_child_samples",
                "subsample",
                "colsample_bytree",
            )
        )
        + "."
    )
    lines.append(
        "- **Feature groups:** schedule/calendar (hour, minute, day-of-week, weekend, "
        "stop sequence, progress), snapshot freshness, target-stop predicted delay at T, "
        "trip-snapshot delay summary (mean/min/max/std/count and adjacent-stop deltas), "
        "prediction trend vs T−10 min (delay change and slope), vehicle position progress "
        "when available, and training-only hierarchical historical delay means/counts "
        "(feed/stop/route × hour, smoothed toward parent levels with "
        f"`prior_weight={mc.get('history_prior_weight')}`). Categorical features: feed, "
        "route, stop codes from training-only mappings."
    )
    lines.append(
        "- **Baselines:** `baseline_seasonal_naive` = training-only median delay by "
        "`(feed_key, stop_id, hour_of_day)` (≥5 training observations; fallback stop → feed → "
        "global median). `baseline_persistence` = latest fresh predicted delay at the target "
        "stop at T, otherwise the seasonal-naive baseline. MASE in tables uses the "
        "seasonal-naive scale (`y_naive = baseline_seasonal_naive`)."
    )
    lines.append(
        "- **Folds:** expanding-window rolling origin on service dates; test windows from "
        "`n_folds=4`, `test_hours=24`, `step_hours=24`, `min_train_hours=72` (unless a fold "
        "had too few rows). Shared metrics via `aichi_transit.models.forecast`."
    )
    lines.append("")
    lines.append("Fold summary:")
    lines.append("")
    lines.append("| Fold | Train window | Test window | Train rows | Test rows | Horizon status |")
    lines.append("|---:|---|---|---:|---:|---|")
    for fold in result.get("folds", []):
        hstatus = "; ".join(
            f"h{h}: {info.get('status')} (train {info.get('n_train')}, test {info.get('n_test')})"
            for h, info in fold.get("horizons", {}).items()
        )
        lines.append(
            f"| {fold.get('fold_id')} | {fold.get('train_start')} → {fold.get('train_end')} | "
            f"{fold.get('test_start')} → {fold.get('test_end')} | "
            f"{fold.get('n_train_rows', 0):,} | {fold.get('n_test_rows', 0):,} | {hstatus} |"
        )
    lines.append("")
    lines.append("## 4. Results")
    lines.append("")
    lines.append("### 4.1 Per horizon (pooled across feeds)")
    lines.append("")
    lines.append(
        "| Horizon (min) | n | Model MAE (s) | Model RMSE (s) | WAPE | sMAPE (%) | Model MASE "
        "(vs seasonal) | Persistence MAE (s) | Seasonal-naive MAE (s) | MAE improvement vs "
        "persistence | MAE improvement vs seasonal |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rec in result.get("metrics", {}).get("by_horizon", []):
        m = rec.get("model", {})
        p = rec.get("baseline_persistence", {})
        s = rec.get("baseline_seasonal_naive", {})
        imp = rec.get("improvement", {})
        lines.append(
            f"| {rec.get('horizon_min')} | {m.get('n', 0):,} | {_fmt(m.get('mae'))} | "
            f"{_fmt(m.get('rmse'))} | {_fmt(m.get('wape'), 3)} | {_fmt(m.get('smape'))} | "
            f"{_fmt(m.get('mase'), 3)} | {_fmt(p.get('mae'))} | {_fmt(s.get('mae'))} | "
            f"{_pct(imp.get('mae_vs_persistence'))} | {_pct(imp.get('mae_vs_seasonal_naive'))} |"
        )
    lines.append("")
    lines.append("### 4.2 Per horizon × feed")
    lines.append("")
    lines.append(
        "| Horizon | Feed | n | Model MAE | RMSE | WAPE | sMAPE (%) | MASE | Persistence "
        "MAE | Seasonal MAE | MAE improvement vs persistence | MAE improvement vs seasonal |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rec in result.get("metrics", {}).get("by_horizon_feed", []):
        m = rec.get("model", {})
        p = rec.get("baseline_persistence", {})
        s = rec.get("baseline_seasonal_naive", {})
        imp = rec.get("improvement", {})
        lines.append(
            f"| {rec.get('horizon_min')} | {rec.get('feed_key')} | {m.get('n', 0):,} | "
            f"{_fmt(m.get('mae'))} | {_fmt(m.get('rmse'))} | {_fmt(m.get('wape'), 3)} | "
            f"{_fmt(m.get('smape'))} | {_fmt(m.get('mase'), 3)} | {_fmt(p.get('mae'))} | "
            f"{_fmt(s.get('mae'))} | {_pct(imp.get('mae_vs_persistence'))} | "
            f"{_pct(imp.get('mae_vs_seasonal_naive'))} |"
        )
    lines.append("")
    lines.append("### 4.3 Segmentation: day type and time-of-day bucket")
    lines.append("")
    lines.append("Day type (weekday vs weekend/holiday schedule dates):")
    lines.append("")
    lines.append(
        "| Horizon | Day type | n | Model MAE | Persistence MAE | Seasonal MAE | MASE | MAE improvement vs persistence |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
    for rec in result.get("metrics", {}).get("by_horizon_day_type", []):
        m = rec.get("model", {})
        p = rec.get("baseline_persistence", {})
        s = rec.get("baseline_seasonal_naive", {})
        imp = rec.get("improvement", {})
        lines.append(
            f"| {rec.get('horizon_min')} | {rec.get('day_type')} | {m.get('n', 0):,} | "
            f"{_fmt(m.get('mae'))} | {_fmt(p.get('mae'))} | {_fmt(s.get('mae'))} | "
            f"{_fmt(m.get('mase'), 3)} | {_pct(imp.get('mae_vs_persistence'))} |"
        )
    lines.append("")
    lines.append("Time-of-day bucket:")
    lines.append("")
    lines.append(
        "| Horizon | Bucket | n | Model MAE | Persistence MAE | Seasonal MAE | MASE | MAE improvement vs persistence |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
    for rec in result.get("metrics", {}).get("by_horizon_hour_bucket", []):
        m = rec.get("model", {})
        p = rec.get("baseline_persistence", {})
        s = rec.get("baseline_seasonal_naive", {})
        imp = rec.get("improvement", {})
        lines.append(
            f"| {rec.get('horizon_min')} | {rec.get('hour_bucket')} | {m.get('n', 0):,} | "
            f"{_fmt(m.get('mae'))} | {_fmt(p.get('mae'))} | {_fmt(s.get('mae'))} | "
            f"{_fmt(m.get('mase'), 3)} | {_pct(imp.get('mae_vs_persistence'))} |"
        )
    lines.append("")
    lines.append("### 4.4 Error diagnostics")
    lines.append("")
    lines.append(
        "| Horizon | Feed | n | Bias (s) | Median AE (s) | P90 AE (s) | P95 AE (s) | Frac err > 120s | Frac err > 300s |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for rec in result.get("diagnostics", {}).get("error_by_horizon_feed", []):
        lines.append(
            f"| {rec.get('horizon_min')} | {rec.get('feed_key')} | {rec.get('n', 0):,} | "
            f"{_fmt(rec.get('bias'))} | {_fmt(rec.get('median_ae'))} | "
            f"{_fmt(rec.get('p90_ae'))} | {_fmt(rec.get('p95_ae'))} | "
            f"{_pct(rec.get('frac_abs_err_gt_120s'))} | "
            f"{_pct(rec.get('frac_abs_err_gt_300s'))} |"
        )
    lines.append("")
    lines.append("Per-fold stability (model MAE, s):")
    lines.append("")
    lines.append("| Fold | Horizon | n | Model MAE | Persistence MAE | Seasonal MAE |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for rec in result.get("metrics", {}).get("by_fold_horizon", []):
        m = rec.get("model", {})
        p = rec.get("baseline_persistence", {})
        s = rec.get("baseline_seasonal_naive", {})
        lines.append(
            f"| {rec.get('fold_id')} | {rec.get('horizon_min')} | {m.get('n', 0):,} | "
            f"{_fmt(m.get('mae'))} | {_fmt(p.get('mae'))} | {_fmt(s.get('mae'))} |"
        )
    lines.append("")
    lines.append("### 4.5 Feature importance (mean gain share across fold models)")
    lines.append("")
    for h in mc.get("horizons_min", []):
        imp = result.get("feature_importance", {}).get(str(h), [])
        lines.append(f"Horizon {h} min (top 12):")
        lines.append("")
        lines.append("| Rank | Feature | Mean gain | Gain share |")
        lines.append("|---:|---|---:|---:|")
        for i, item in enumerate(imp[:12], start=1):
            lines.append(
                f"| {i} | `{item.get('feature')}` | {_fmt(item.get('gain'), 1)} | "
                f"{_pct(item.get('gain_share'))} |"
            )
        lines.append("")
    lines.append("## 5. Interpretation and limitations")
    lines.append("")
    lines.append(
        "- **Proxy target, not ground truth.** GTFS-RT gives predictions, not observed stop "
        "passages. The realized delay proxy is the last pre-arrival prediction, so it shares "
        "feed/collector idiosyncrasies and cannot validate against actual bus arrivals. "
        "Absolute metric levels should be treated as proxy-based."
    )
    lines.append(
        "- **Short history and few feeds.** The archive slice covers ~10 days and three "
        "community-bus feeds; fold results are sensitive to a few days, weather, holidays and "
        "collection gaps. Only four full service dates are used as test windows."
    )
    lines.append(
        "- **Sparse trip-state availability.** Tokoname グルーン's RT feed publishes a trip's "
        "predictions mainly after the trip becomes active, so 30/60-min issue times often have "
        "no trip-level prediction; those forecasts rely on schedule/calendar and training-only "
        "historical statistics. This is a real data limitation, not a modelling error."
    )
    lines.append(
        "- **Stale/derived delay.** Service dates are inferred from predicted times (no "
        "`start_date`), delays are derived versus static schedule seconds, and repeated "
        "snapshots can contain stale predictions. Rows without a pre-arrival prediction within "
        "15 min or without a fresh feed snapshot at T are excluded."
    )
    lines.append(
        "- **Model scope.** A single lightweight LightGBM per horizon (fixed params, L1 "
        "objective) was used; no test-fold tuning, no uncertainty intervals, no alert/vehicle-"
        "distance features (speed is null across the archived feeds). Stop/route categories "
        "may overfit rare stops with only a few training days."
    )
    lines.append(
        "- **Drift.** Route schedules, service calendars, traffic and collection gaps can "
        "shift feature/label distributions; rolling-origin evaluation is a snapshot, not a "
        "guarantee of future performance."
    )
    lines.append("")
    lines.append("## 6. Next steps")
    lines.append("")
    lines.append(
        "- Accumulate longer GTFS-RT history and additional Aichi feeds to stabilise per-feed "
        "and per-stop effects; monitor drift with periodic rolling-origin reruns."
    )
    lines.append(
        "- Improve the realized-delay proxy with archived vehicle positions/stop passages or "
        "trip-completion evidence, and quantify proxy error."
    )
    lines.append(
        "- Add uncertainty intervals (quantile LightGBM or residual calibration) and "
        "alert/headway context for downstream anomaly and UI use."
    )
    lines.append(
        "- Wire `train_and_backtest_bus_forecast` artifacts and `predict_next_horizons` into "
        "the orchestrator/API layer for live upcoming-stop forecasts after further validation."
    )
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Run read-only live evaluation and write metrics JSON + Markdown report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rt-db", default=str(config.RT_DB_PATH))
    parser.add_argument("--static-db", default=str(config.DB_PATH))
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--report-out", default=None)
    parser.add_argument("--n-folds", type=int, default=4)
    parser.add_argument("--test-hours", type=float, default=24.0)
    parser.add_argument("--step-hours", type=float, default=24.0)
    parser.add_argument("--min-train-hours", type=float, default=72.0)
    args = parser.parse_args(list(argv) if argv is not None else None)
    root = Path(__file__).resolve().parents[3]
    json_out = (
        Path(args.json_out) if args.json_out else root / "docs/data/bus_forecast_metrics.json"
    )
    report_out = Path(args.report_out) if args.report_out else root / "reports/bus_forecast.md"

    events = load_bus_events(args.rt_db, args.static_db, AICHI_COMMUNITY_BUS_FEEDS)
    vehicles = load_bus_vehicle_positions(args.rt_db, AICHI_COMMUNITY_BUS_FEEDS)
    features = build_bus_feature_frame(
        events,
        horizons_min=DEFAULT_HORIZONS_MIN,
        max_snapshot_age_sec=DEFAULT_MAX_SNAPSHOT_AGE_SEC,
        target_stale_sec=DEFAULT_TARGET_STALE_SEC,
        trend_lag_sec=DEFAULT_TREND_LAG_SEC,
        vehicle_positions=vehicles,
    )
    result = train_and_backtest_bus_forecast(
        features,
        horizons_min=DEFAULT_HORIZONS_MIN,
        n_folds=args.n_folds,
        test_hours=args.test_hours,
        step_hours=args.step_hours,
        min_train_hours=args.min_train_hours,
        prior_weight=DEFAULT_PRIOR_WEIGHT,
        min_history_group=DEFAULT_MIN_HISTORY_GROUP,
        fit_final_model=True,
    )
    coverage = _coverage_summary(features, events)
    run_ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    # JSON payload excludes prediction rows and model objects; keeps aggregates.
    payload = {
        "schema_version": "1.0",
        "generated_by": "aichi_transit.models.forecast_bus",
        "run_timestamp_utc": run_ts,
        "status": result.get("status"),
        "data_coverage": coverage,
        "model_card": result.get("model_card"),
        "folds": result.get("folds"),
        "metrics": result.get("metrics"),
        "diagnostics": result.get("diagnostics"),
        "feature_importance": result.get("feature_importance"),
        "limitations": [
            "Target is a last-pre-arrival-prediction proxy, not observed bus arrival delay.",
            "Short archive (~10 days) and three community-bus feeds; exploratory.",
            "Tokoname has little trip-level RT prediction coverage at 30/60 min issue times.",
            "Derived service dates and delays depend on static schedule matching and snapshot freshness.",
            "No ground-truth validation of the proxy; absolute errors should not be over-interpreted.",
        ],
    }
    payload = _jsonable_value(payload)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_md = render_bus_report(result, coverage, run_timestamp=run_ts)
    report_out.write_text(
        report_md + ("\n" if not report_md.endswith("\n") else ""), encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    main()
