"""Model A2 baseline: robust z-score schedule-delay and headway anomalies.

The baseline groups observations by feed, stop and hour of day (JST), computes a
median/MAD robust z-score, and flags observations beyond a threshold. When a
group has fewer than ``min_group`` observations, it falls back to the feed-wide
median/MAD. If MAD is zero (e.g. mostly on-time observations), scale falls back
to standard deviation, then 1.0 second, so zeros never cause division errors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from .. import config

JST_OFFSET_SEC = 9 * 3600
DELAY_GROUP_COLS = ("feed_key", "stop_id", "hour_of_day")


def _query_polars(con: duckdb.DuckDBPyConnection, sql: str) -> pl.DataFrame:
    cur = con.execute(sql)
    columns = [d[0] for d in cur.description] if cur.description else []
    rows = cur.fetchall()
    if not rows:
        return pl.DataFrame()
    # Build column-wise: row-wise construction infers a builder from early NULLs
    # and can reject later non-null values (e.g. sparse stop_id).
    data = {
        name: pl.Series(name, list(values))
        for name, values in zip(columns, zip(*rows, strict=True), strict=True)
    }
    return pl.DataFrame(data)


BASELINE_STATS = ("median", "mad", "std", "n")
_ALL_FEEDS_KEY = "_all"


def _stats_by(df: pl.DataFrame, keys: list[str], value_col: str) -> pl.DataFrame:
    """Compute median, MAD, std and n per key combination."""
    return df.group_by(keys).agg(
        [
            pl.col(value_col).median().cast(pl.Float64).alias("median"),
            (pl.col(value_col) - pl.col(value_col).median())
            .abs()
            .median()
            .cast(pl.Float64)
            .alias("mad"),
            pl.col(value_col).std().cast(pl.Float64).alias("std"),
            pl.len().cast(pl.Int64).alias("n"),
        ]
    )


def _stats_values(values: pl.Series) -> dict[str, Any]:
    """Compute median, MAD, std and n for a single series."""
    median = values.median()
    mad = (values - median).abs().median() if median is not None else None
    std = values.std()
    return {
        "median": None if median is None else float(median),
        "mad": None if mad is None else float(mad),
        "std": None if std is None else float(std),
        "n": int(values.len()),
    }


def _baseline_schema(train_df: pl.DataFrame, keys: list[str]) -> dict[str, pl.DataType]:
    key_cols = list(keys) if "feed_key" in keys else ["feed_key", *keys]
    schema: dict[str, pl.DataType] = {"level": pl.String}
    for col in key_cols:
        schema[col] = train_df.schema.get(col, pl.String)
    schema.update({"median": pl.Float64, "mad": pl.Float64, "std": pl.Float64, "n": pl.Int64})
    return schema


def fit_robust_baseline(
    train_df: pl.DataFrame,
    value_col: str,
    group_cols: tuple[str, ...] | list[str] = DELAY_GROUP_COLS,
    min_group: int = 5,
) -> pl.DataFrame:
    """Fit robust baseline statistics on training rows only.

    Returns a tidy baseline frame with columns ``level`` (``"group"`` or
    ``"feed"``), the key columns, ``median``, ``mad``, ``std`` and ``n``.
    Group rows are kept only when ``n >= min_group``; low-count groups are
    therefore served by the feed-level fallback in
    :func:`apply_robust_baseline`. Feed-level rows carry ``feed_key`` (one per
    feed, plus a global ``_all`` row) and nulls for the other key columns.
    """
    if value_col not in train_df.columns:
        raise ValueError(f"required value column missing: {value_col}")
    keys = list(group_cols)
    if not keys:
        raise ValueError("group_cols must not be empty")
    missing = [k for k in keys if k not in train_df.columns]
    if missing:
        raise ValueError(f"missing group columns: {missing}")

    schema = _baseline_schema(train_df, keys)
    out_cols = list(schema)
    if train_df.is_empty():
        return pl.DataFrame(schema=schema)

    frames: list[pl.DataFrame] = []
    groups = _stats_by(train_df, keys, value_col).filter(pl.col("n") >= min_group)
    if "feed_key" not in keys:
        groups = groups.with_columns(pl.lit(None, dtype=schema["feed_key"]).alias("feed_key"))
    groups = groups.with_columns(pl.lit("group").alias("level")).select(out_cols)
    if not groups.is_empty():
        frames.append(groups)

    if "feed_key" in train_df.columns:
        feeds = _stats_by(train_df, ["feed_key"], value_col).with_columns(
            pl.lit("feed").alias("level")
        )
        for key in keys:
            if key != "feed_key" and key not in feeds.columns:
                feeds = feeds.with_columns(pl.lit(None, dtype=schema[key]).alias(key))
        feeds = feeds.select(out_cols)
        if not feeds.is_empty():
            frames.append(feeds)

    all_stats = _stats_values(train_df[value_col])
    all_row: dict[str, Any] = {}
    for col in out_cols:
        if col == "level":
            all_row[col] = "feed"
        elif col == "feed_key":
            all_row[col] = _ALL_FEEDS_KEY
        elif col in BASELINE_STATS:
            all_row[col] = all_stats[col]
        else:
            all_row[col] = None
    frames.append(pl.DataFrame([all_row], schema=schema, strict=False))
    return pl.concat(frames, how="vertical").select(out_cols)


def _align_join_keys(
    stats: pl.DataFrame, target_schema: dict[str, pl.DataType], keys: list[str]
) -> pl.DataFrame:
    casts = [
        pl.col(key).cast(target_schema[key])
        for key in keys
        if key in stats.columns and key in target_schema and stats.schema[key] != target_schema[key]
    ]
    return stats.with_columns(casts) if casts else stats


def apply_robust_baseline(
    test_df: pl.DataFrame,
    baseline: pl.DataFrame,
    value_col: str,
    group_cols: tuple[str, ...] | list[str] = DELAY_GROUP_COLS,
    min_group: int = 5,
    threshold: float = 3.5,
    z_col: str = "robust_z",
    anomaly_col: str = "is_anomaly",
) -> pl.DataFrame:
    """Score test rows against fitted training baseline statistics.

    Group baselines from ``baseline`` are used when the group was seen in
    training and its training count is at least ``min_group``. Unseen or
    low-count groups fall back to the training feed-level median/MAD, then the
    global training row (``_all``) when the feed is unseen. MAD=0 falls back to
    the training std, then 1.0, so zero MAD never divides by zero.
    """
    if value_col not in test_df.columns:
        raise ValueError(f"required value column missing: {value_col}")
    if test_df.is_empty():
        return test_df.with_columns(
            [
                pl.lit(None, dtype=pl.Float64).alias("baseline_median"),
                pl.lit(None, dtype=pl.Float64).alias("baseline_mad"),
                pl.lit(None, dtype=pl.Float64).alias(z_col),
                pl.lit(False).alias(anomaly_col),
            ]
        )

    keys = list(group_cols)
    missing = [k for k in keys if k not in test_df.columns]
    if missing:
        raise ValueError(f"missing group columns: {missing}")

    work = test_df.with_row_index("_a2_row_nr")
    if baseline.is_empty():
        work = work.with_columns(
            [
                pl.lit(None, dtype=pl.Int64).alias("_n_g"),
                pl.lit(None, dtype=pl.Float64).alias("_median_g"),
                pl.lit(None, dtype=pl.Float64).alias("_mad_g"),
                pl.lit(None, dtype=pl.Float64).alias("_std_g"),
                pl.lit(None, dtype=pl.Float64).alias("_median_f"),
                pl.lit(None, dtype=pl.Float64).alias("_mad_f"),
                pl.lit(None, dtype=pl.Float64).alias("_std_f"),
            ]
        )
    else:
        required_baseline = ["level", "feed_key", *keys, *BASELINE_STATS]
        missing_baseline = [c for c in required_baseline if c not in baseline.columns]
        if missing_baseline:
            raise ValueError(f"missing baseline columns: {missing_baseline}")
        group_stats = (
            baseline.filter(pl.col("level") == "group")
            .select([*keys, "median", "mad", "std", "n"])
            .rename({"median": "_median_g", "mad": "_mad_g", "std": "_std_g", "n": "_n_g"})
        )
        group_stats = _align_join_keys(group_stats, test_df.schema, keys)
        work = work.join(group_stats, on=keys, how="left")

        feed_stats = baseline.filter(pl.col("level") == "feed")
        all_rows = feed_stats.filter(pl.col("feed_key") == _ALL_FEEDS_KEY)
        all_row = all_rows.row(0, named=True) if all_rows.height else None
        if all_row is None:
            work = work.with_columns(
                [
                    pl.lit(None, dtype=pl.Float64).alias("_median_f"),
                    pl.lit(None, dtype=pl.Float64).alias("_mad_f"),
                    pl.lit(None, dtype=pl.Float64).alias("_std_f"),
                ]
            )
        else:
            work = work.with_columns(
                [
                    pl.lit(
                        None if all_row["median"] is None else float(all_row["median"]),
                        dtype=pl.Float64,
                    ).alias("_median_f"),
                    pl.lit(
                        None if all_row["mad"] is None else float(all_row["mad"]),
                        dtype=pl.Float64,
                    ).alias("_mad_f"),
                    pl.lit(
                        None if all_row["std"] is None else float(all_row["std"]),
                        dtype=pl.Float64,
                    ).alias("_std_f"),
                ]
            )

        if "feed_key" in work.columns:
            per_feed = (
                feed_stats.filter(pl.col("feed_key") != _ALL_FEEDS_KEY)
                .select(["feed_key", "median", "mad", "std"])
                .rename({"median": "_median_ff", "mad": "_mad_ff", "std": "_std_ff"})
            )
            per_feed = _align_join_keys(per_feed, test_df.schema, ["feed_key"])
            work = work.join(per_feed, on="feed_key", how="left")
            work = work.with_columns(
                [
                    pl.coalesce([pl.col("_median_ff"), pl.col("_median_f")]).alias("_median_f"),
                    pl.coalesce([pl.col("_mad_ff"), pl.col("_mad_f")]).alias("_mad_f"),
                    pl.coalesce([pl.col("_std_ff"), pl.col("_std_f")]).alias("_std_f"),
                ]
            ).drop(["_median_ff", "_mad_ff", "_std_ff"])

    use_group = (pl.col("_n_g") >= min_group).fill_null(False)
    median_expr = (
        pl.when(use_group).then(pl.col("_median_g")).otherwise(pl.col("_median_f"))
    ).cast(pl.Float64)
    mad_expr = (pl.when(use_group).then(pl.col("_mad_g")).otherwise(pl.col("_mad_f"))).cast(
        pl.Float64
    )
    std_expr = (pl.when(use_group).then(pl.col("_std_g")).otherwise(pl.col("_std_f"))).cast(
        pl.Float64
    )
    scale_expr = (
        pl.when(mad_expr > 0)
        .then(mad_expr * 1.4826)
        .when(std_expr > 0)
        .then(std_expr)
        .otherwise(1.0)
    )
    z_expr = (pl.col(value_col).cast(pl.Float64) - median_expr) / scale_expr
    work = work.with_columns(
        [
            median_expr.alias("baseline_median"),
            mad_expr.alias("baseline_mad"),
            z_expr.alias(z_col),
            (z_expr.abs() > threshold).fill_null(False).alias(anomaly_col),
        ]
    )
    added = ["baseline_median", "baseline_mad", z_col, anomaly_col]
    keep = [c for c in test_df.columns if c not in added] + added
    return work.sort("_a2_row_nr").select(keep)


def add_robust_z(
    df: pl.DataFrame,
    value_col: str,
    group_cols: tuple[str, ...] | list[str] = DELAY_GROUP_COLS,
    min_group: int = 5,
    threshold: float = 3.5,
    z_col: str = "robust_z",
    anomaly_col: str = "is_anomaly",
) -> pl.DataFrame:
    """Add baseline_median, baseline_mad, robust_z and anomaly flag columns."""
    if value_col not in df.columns:
        raise ValueError(f"required value column missing: {value_col}")
    if df.is_empty():
        return apply_robust_baseline(
            df,
            pl.DataFrame(),
            value_col,
            group_cols=group_cols,
            min_group=min_group,
            threshold=threshold,
            z_col=z_col,
            anomaly_col=anomaly_col,
        )
    baseline = fit_robust_baseline(df, value_col, group_cols=group_cols, min_group=min_group)
    return apply_robust_baseline(
        df,
        baseline,
        value_col,
        group_cols=group_cols,
        min_group=min_group,
        threshold=threshold,
        z_col=z_col,
        anomaly_col=anomaly_col,
    )


def score_delays(
    df: pl.DataFrame,
    min_group: int = 5,
    threshold: float = 3.5,
) -> pl.DataFrame:
    """Score schedule delay (seconds) per feed/stop/hour of day."""
    if not df.is_empty() and "delay_sec" not in df.columns:
        delay_cols = [c for c in ("departure_delay", "arrival_delay") if c in df.columns]
        if not delay_cols:
            raise ValueError("delay_sec, departure_delay or arrival_delay column is required")
        expr = pl.coalesce([pl.col(c) for c in delay_cols])
        df = df.with_columns(expr.alias("delay_sec"))
    if not df.is_empty() and "hour_of_day" not in df.columns:
        if "scheduled_departure_sec" in df.columns:
            df = df.with_columns(
                ((pl.col("scheduled_departure_sec") // 3600) % 24)
                .cast(pl.Int32)
                .alias("hour_of_day")
            )
        elif "captured_at" in df.columns:
            df = df.with_columns(
                pl.col("captured_at")
                .dt.convert_time_zone("Asia/Tokyo")
                .dt.hour()
                .alias("hour_of_day")
            )
        else:
            df = df.with_columns(pl.lit(0, dtype=pl.Int32).alias("hour_of_day"))
    return add_robust_z(
        df,
        "delay_sec",
        group_cols=DELAY_GROUP_COLS,
        min_group=min_group,
        threshold=threshold,
        z_col="robust_z",
        anomaly_col="is_anomaly",
    )


def score_headways(
    events: pl.DataFrame,
    min_group: int = 5,
    threshold: float = 3.5,
) -> pl.DataFrame:
    """Compute observed headway between predicted arrivals and flag deviations.

    ``events`` must contain feed_key, route_id, direction_id, stop_id, start_date
    and predicted_arrival (POSIX seconds). Headways are computed within each
    (feed, route, direction, stop, service date) and scored per feed/stop/hour.
    """
    if events.is_empty():
        empty = events.with_columns(
            [
                pl.lit(None, dtype=pl.Float64).alias("headway_sec"),
                pl.lit(None, dtype=pl.Int32).alias("hour_of_day"),
                pl.lit(None, dtype=pl.Float64).alias("baseline_median"),
                pl.lit(None, dtype=pl.Float64).alias("baseline_mad"),
                pl.lit(None, dtype=pl.Float64).alias("robust_z"),
                pl.lit(False).alias("is_anomaly"),
            ]
        )
        return empty
    required = [
        "feed_key",
        "route_id",
        "direction_id",
        "stop_id",
        "start_date",
        "predicted_arrival",
    ]
    missing = [c for c in required if c not in events.columns]
    if missing:
        raise ValueError(f"missing headway columns: {missing}")
    group_keys = ["feed_key", "route_id", "direction_id", "stop_id", "start_date"]
    out = events.sort([*group_keys, "predicted_arrival"], nulls_last=True).with_columns(
        pl.col("predicted_arrival").diff().over(group_keys).cast(pl.Float64).alias("headway_sec")
    )
    out = out.filter(pl.col("headway_sec").is_not_null() & (pl.col("headway_sec") >= 0))
    out = out.with_columns(
        (((pl.col("predicted_arrival") + JST_OFFSET_SEC) % 86400) // 3600)
        .cast(pl.Int32)
        .alias("hour_of_day")
    )
    if out.is_empty():
        return out.with_columns(
            [
                pl.lit(None, dtype=pl.Float64).alias("baseline_median"),
                pl.lit(None, dtype=pl.Float64).alias("baseline_mad"),
                pl.lit(None, dtype=pl.Float64).alias("robust_z"),
                pl.lit(False).alias("is_anomaly"),
            ]
        )
    return add_robust_z(
        out,
        "headway_sec",
        group_cols=DELAY_GROUP_COLS,
        min_group=min_group,
        threshold=threshold,
        z_col="robust_z",
        anomaly_col="is_anomaly",
    )


def summarize_scores(
    scored: pl.DataFrame,
    anomaly_col: str = "is_anomaly",
) -> dict[str, Any]:
    n = scored.height
    anomalies = int(scored.filter(pl.col(anomaly_col)).height) if n else 0
    by_feed: dict[str, dict[str, Any]] = {}
    if n and "feed_key" in scored.columns:
        for key, group in scored.partition_by("feed_key", as_dict=True).items():
            feed_key = key[0] if isinstance(key, tuple) else key
            count = group.height
            flagged = int(group.filter(pl.col(anomaly_col)).height)
            by_feed[str(feed_key)] = {
                "observations": count,
                "anomalies": flagged,
                "anomaly_rate": (flagged / count) if count else None,
            }
    return {
        "observations": n,
        "anomalies": anomalies,
        "anomaly_rate": (anomalies / n) if n else None,
        "by_feed": by_feed,
    }


def load_stop_time_delays(
    rt_db_path: Path | str = config.RT_DB_PATH,
    static_db_path: Path | str = config.DB_PATH,
) -> pl.DataFrame:
    """Load latest delay per trip/stop/service-date joined to static schedule times.

    Some feeds send explicit ``arrival_delay``/``departure_delay``; the Aichi RT feeds
    tested so far only send predicted absolute ``arrival_time``/``departure_time``
    (and omit ``start_date``). For those we derive delay as predicted time minus the
    scheduled time, inferring the service date in JST from the predicted timestamp
    and the static schedule seconds (handles GTFS times >= 24:00:00).
    """
    rt_path = Path(rt_db_path)
    static_path = Path(static_db_path)
    if not rt_path.exists():
        raise FileNotFoundError(f"RT DuckDB not found: {rt_path}. Run `aichi-transit extract-rt`.")
    if not static_path.exists():
        raise FileNotFoundError(
            f"Static DuckDB not found: {static_path}. Run `aichi-transit ingest`."
        )
    con = duckdb.connect(static_path.as_posix(), read_only=True)
    try:
        escaped = rt_path.resolve().as_posix().replace("'", "''")
        con.execute(f"ATTACH '{escaped}' AS rt (READ_ONLY)")
        sql = """
            WITH joined AS (
                SELECT u.feed_key,
                       CAST(u.captured_at AS TIMESTAMP) AS captured_at,
                       u.trip_id, u.route_id, u.stop_id, u.stop_sequence,
                       u.arrival_delay, u.departure_delay,
                       u.start_date AS raw_start_date, u.start_time, u.entity_id,
                       st.arrival_sec AS scheduled_arrival_sec,
                       st.departure_sec AS scheduled_departure_sec,
                       CASE
                           WHEN u.departure_time IS NOT NULL
                                AND st.departure_sec IS NOT NULL
                               THEN u.departure_time
                           WHEN u.arrival_time IS NOT NULL
                                AND st.arrival_sec IS NOT NULL
                               THEN u.arrival_time
                           ELSE NULL
                       END AS pred_epoch,
                       CASE
                           WHEN u.departure_time IS NOT NULL
                                AND st.departure_sec IS NOT NULL
                               THEN st.departure_sec
                           WHEN u.arrival_time IS NOT NULL
                                AND st.arrival_sec IS NOT NULL
                               THEN st.arrival_sec
                           ELSE NULL
                       END AS sched_sec
                FROM rt.rt_stop_time_updates u
                LEFT JOIN stop_times_typed st
                  ON st.feed_key = u.feed_key
                 AND st.trip_id = u.trip_id
                 AND TRY_CAST(st.stop_sequence AS BIGINT) = u.stop_sequence
                 AND (u.stop_id IS NULL OR st.stop_id = u.stop_id)
                WHERE COALESCE(u.departure_delay, u.arrival_delay) IS NOT NULL
                   OR (u.departure_time IS NOT NULL AND st.departure_sec IS NOT NULL)
                   OR (u.arrival_time IS NOT NULL AND st.arrival_sec IS NOT NULL)
            ),
            derived AS (
                SELECT *,
                       CASE
                           WHEN pred_epoch IS NOT NULL AND sched_sec IS NOT NULL THEN
                               CAST(timezone('Asia/Tokyo', to_timestamp(pred_epoch)) AS DATE)
                               - CAST(FLOOR(sched_sec / 86400.0) AS INTEGER)
                           ELSE NULL
                       END AS derived_service_date
                FROM joined
            ),
            calculated AS (
                SELECT *,
                       CASE
                           WHEN pred_epoch IS NOT NULL AND sched_sec IS NOT NULL THEN
                               pred_epoch - (
                                   EPOCH(CAST(derived_service_date AS TIMESTAMP))
                                   - 32400 + sched_sec
                               )
                           ELSE NULL
                       END AS derived_delay_sec
                FROM derived
            )
            SELECT feed_key,
                   captured_at,
                   trip_id, route_id, stop_id, stop_sequence,
                   arrival_delay, departure_delay,
                   COALESCE(departure_delay, arrival_delay, derived_delay_sec) AS delay_sec,
                   scheduled_departure_sec,
                   scheduled_arrival_sec,
                   CAST(COALESCE(
                       derived_service_date,
                       CAST(strptime(raw_start_date, '%Y%m%d') AS DATE),
                       CAST(timezone('Asia/Tokyo', CAST(captured_at AS TIMESTAMPTZ)) AS DATE)
                   ) AS VARCHAR) AS service_date,
                   CAST(
                       FLOOR(
                           COALESCE(
                               CAST(scheduled_departure_sec AS BIGINT),
                               CAST(scheduled_arrival_sec AS BIGINT),
                               TRY_CAST(split_part(start_time, ':', 1) AS BIGINT) * 3600
                           ) / 3600.0
                       ) % 24 AS INTEGER
                   ) AS hour_of_day,
                   raw_start_date AS start_date, start_time, entity_id
            FROM calculated
            WHERE COALESCE(departure_delay, arrival_delay, derived_delay_sec) IS NOT NULL
        """
        df = _query_polars(con, sql)
    finally:
        con.close()
    if df.is_empty():
        return df
    subset = ["feed_key", "trip_id", "service_date", "stop_sequence"]
    subset = [c for c in subset if c in df.columns]
    return df.sort("captured_at").unique(subset=subset, keep="last")


def load_predicted_arrivals(
    rt_db_path: Path | str = config.RT_DB_PATH,
    static_db_path: Path | str | None = config.DB_PATH,
) -> pl.DataFrame:
    """Load latest predicted stop arrival per trip/stop/service-date from TripUpdates.

    Enriches with the static schedule when available: fills missing stop_id (e.g.
    Owariasahi publishes only trip_id + stop_sequence), fills missing route_id, and
    infers the service date (feeds omit start_date) from the predicted timestamp and
    static schedule seconds, including GTFS times >= 24:00:00.
    """
    rt_path = Path(rt_db_path)
    if not rt_path.exists():
        raise FileNotFoundError(f"RT DuckDB not found: {rt_path}. Run `aichi-transit extract-rt`.")
    static_path = Path(static_db_path) if static_db_path is not None else None
    use_static = bool(static_path and static_path.exists())
    con = duckdb.connect(rt_path.as_posix(), read_only=True)
    try:
        if use_static:
            escaped = static_path.resolve().as_posix().replace("'", "''")
            con.execute(f"ATTACH '{escaped}' AS st_db (READ_ONLY)")
            sql = """
                WITH joined AS (
                    SELECT u.feed_key,
                           CAST(u.captured_at AS TIMESTAMP) AS captured_at,
                           u.trip_id,
                           COALESCE(u.route_id, tc.route_id) AS route_id,
                           u.direction_id,
                           COALESCE(u.stop_id, st.stop_id) AS stop_id,
                           u.stop_sequence,
                           u.start_date AS raw_start_date,
                           COALESCE(u.arrival_time, u.departure_time) AS predicted_arrival,
                           COALESCE(st.arrival_sec, st.departure_sec) AS sched_sec
                    FROM rt_stop_time_updates u
                    LEFT JOIN st_db.stop_times_typed st
                      ON st.feed_key = u.feed_key
                     AND st.trip_id = u.trip_id
                     AND TRY_CAST(st.stop_sequence AS BIGINT) = u.stop_sequence
                     AND (u.stop_id IS NULL OR st.stop_id = u.stop_id)
                    LEFT JOIN st_db.trips_current tc
                      ON tc.feed_key = u.feed_key AND tc.trip_id = u.trip_id
                    WHERE COALESCE(u.arrival_time, u.departure_time) IS NOT NULL
                ),
                dated AS (
                    SELECT *,
                           CASE
                               WHEN predicted_arrival IS NOT NULL AND sched_sec IS NOT NULL THEN
                                   CAST(
                                       timezone('Asia/Tokyo', to_timestamp(predicted_arrival))
                                       AS DATE
                                   ) - CAST(FLOOR(sched_sec / 86400.0) AS INTEGER)
                               ELSE NULL
                           END AS derived_service_date
                    FROM joined
                )
                SELECT feed_key, captured_at, trip_id, route_id, direction_id,
                       stop_id, stop_sequence, predicted_arrival,
                       CAST(COALESCE(
                           derived_service_date,
                           CAST(strptime(raw_start_date, '%Y%m%d') AS DATE),
                           CAST(timezone('Asia/Tokyo', CAST(captured_at AS TIMESTAMPTZ)) AS DATE)
                       ) AS VARCHAR) AS start_date,
                       CAST(COALESCE(
                           derived_service_date,
                           CAST(strptime(raw_start_date, '%Y%m%d') AS DATE),
                           CAST(timezone('Asia/Tokyo', CAST(captured_at AS TIMESTAMPTZ)) AS DATE)
                       ) AS VARCHAR) AS service_date
                FROM dated
                WHERE stop_id IS NOT NULL
            """
        else:
            sql = """
                SELECT feed_key, CAST(captured_at AS TIMESTAMP) AS captured_at,
                       trip_id, route_id, direction_id, stop_id, stop_sequence,
                       COALESCE(arrival_time, departure_time) AS predicted_arrival,
                       start_date, start_date AS service_date
                FROM rt_stop_time_updates
                WHERE COALESCE(arrival_time, departure_time) IS NOT NULL
                  AND stop_id IS NOT NULL
            """
        df = _query_polars(con, sql)
    finally:
        con.close()
    if df.is_empty():
        return df
    subset = ["feed_key", "trip_id", "start_date", "stop_sequence"]
    subset = [c for c in subset if c in df.columns]
    return df.sort("captured_at").unique(subset=subset, keep="last")
