"""Read-only data audit for bus GTFS-RT delay/headway and traffic forecasting.

Opens DuckDB databases with ``read_only=True`` (never writes to ``data/``), attaches
them from an in-memory connection with an explicit ``Asia/Tokyo`` time zone, and
writes a machine-readable JSON audit plus a short text summary on stdout.

The audit answers three feasibility questions:

* What is actually in the local GTFS-RT archive (rows, snapshots, coverage, field
  quirks, stale/duplicate behaviour)?
* How many leakage-safe supervised samples exist for 15/30/60-minute horizons
  under explicit target definitions?
* Are any xROAD (traffic) or weather (JMA) data present locally (files / env key
  names only, never values)?
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import sys
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb

JST = timezone(timedelta(hours=9), "Asia/Tokyo")
HORIZONS_MIN = (15, 30, 60)
DEFAULT_RT_DB = "data/aichi_rt.duckdb"
DEFAULT_STATIC_DB = "data/aichi.duckdb"
DEFAULT_RAW_RT_DIR = "data/raw_rt"
DEFAULT_OUT_JSON = "docs/data/forecast_data_audit.json"

METHODOLOGY = {
    "timezone": "Asia/Tokyo (JST) for service dates, hours and reporting; "
    "captured_at stored/compared as UTC epoch seconds",
    "prediction_field": "departure-preferred: departure_time when both departure_time and "
    "static departure_sec exist, else arrival_time with static arrival_sec "
    "(matches models/anomaly.py load_stop_time_delays)",
    "service_date": "date_JST(predicted_time) - floor(sched_sec / 86400); all feeds omit "
    "start_date, so it is inferred from the predicted absolute time and static schedule",
    "delay_sec": "predicted absolute epoch minus scheduled epoch for the inferred service date",
    "event_key": "(feed_key, service_date, trip_id, stop_sequence); one stop-time event per "
    "trip occurrence and stop",
    "final_pre_arrival_target": "delay of the last snapshot with captured_at <= predicted "
    "time at that stop (strict pre-arrival proxy target; actual arrival is not observed)",
    "last_observed_target": "delay of the last snapshot containing the event regardless of "
    "whether the prediction time is already in the past (not recommended; shown for contrast)",
    "horizon_schedule_anchored": "sample cutoff = scheduled stop epoch - h minutes; latest "
    "snapshot at/before cutoff is the feature snapshot; usable only if the final "
    "pre-arrival target snapshot occurs strictly after that cutoff (strict no-leakage)",
    "horizon_target_anchored": "sample cutoff = final pre-arrival predicted time - h minutes; "
    "latest snapshot at/before cutoff; usable only if the target snapshot is strictly after "
    "the cutoff (uses future target time for selection; upper-bound/sensitivity count)",
    "rows_sched_ahead": "joined prediction rows whose static scheduled time is at least h "
    "minutes after the snapshot capture time",
    "headway": "difference between consecutive final pre-arrival predicted times within "
    "(feed_key, route_id, direction_id, stop_id, service_date), different trips only; "
    "route/direction filled from static trips_current",
    "headway_horizons": "schedule-anchored cutoff = current trip scheduled stop epoch - h "
    "(target-anchored uses current final pre-arrival predicted time - h); "
    "both_seen_before_cutoff requires both events to have appeared by the cutoff; "
    "current_target_after_cutoff additionally requires the current event's final pre-arrival "
    "snapshot after the cutoff; both_targets_after_cutoff requires both final snapshots after "
    "the cutoff (rarer for long headways when the preceding bus has already passed)",
    "empty_snapshot_estimate": "raw trip_update files with timestamp <= max DB trip_update "
    "capture that have no row in rt_trip_updates; files newer than the latest DB extract "
    "are reported separately as pending, not as empty",
}


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _iso_jst(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return datetime.fromtimestamp(float(epoch), JST).isoformat(timespec="seconds")


def _iso_utc_now(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="seconds")


def _round(value: Any, ndigits: int = 1) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, ndigits)


def _share(numerator: float, denominator: float, ndigits: int = 4) -> float | None:
    if not denominator:
        return None
    return round(float(numerator) / float(denominator), ndigits)


def _int(value: Any) -> int:
    return 0 if value is None else int(value)


def _jsonable(obj: Any) -> Any:
    """Convert DuckDB/Python values into strict JSON-compatible types."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "item"):
        return _jsonable(obj.item())
    return str(obj)


def _rows(con: duckdb.DuckDBPyConnection, sql: str, params: list[Any] | None = None) -> list[dict]:
    cur = con.execute(sql, params or [])
    columns = [d[0] for d in cur.description] if cur.description else []
    return [dict(zip(columns, row, strict=True)) for row in cur.fetchall()]


def _one(
    con: duckdb.DuckDBPyConnection, sql: str, params: list[Any] | None = None
) -> dict[str, Any]:
    rows = _rows(con, sql, params)
    return rows[0] if rows else {}


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _gaps(epochs: list[int]) -> list[int]:
    ordered = sorted(set(epochs))
    return [b - a for a, b in itertools.pairwise(ordered) if b >= a]


def _gap_stats(epochs: list[int], within_sec: int | None = None) -> dict[str, Any]:
    gaps = _gaps(epochs)
    if within_sec is not None:
        filtered = [g for g in gaps if 0 < g <= within_sec]
        base = filtered
    else:
        filtered = []
        base = gaps
    return {
        "n_gaps": len(base),
        "median_sec": _round(_quantile([float(g) for g in base], 0.5), 1) if base else None,
        "p90_sec": _round(_quantile([float(g) for g in base], 0.9), 1) if base else None,
        "p99_sec": _round(_quantile([float(g) for g in base], 0.99), 1) if base else None,
        "max_sec": max(base) if base else None,
        "gaps_gt_300s": sum(1 for g in filtered if g > 300) if within_sec else None,
        "max_sec_all": max(gaps) if gaps else None,
        "gaps_gt_300s_all": sum(1 for g in gaps if g > 300),
        "gaps_gt_3600s_all": sum(1 for g in gaps if g > 3600),
    }


def _raw_snapshot_scan(raw_dir: Path) -> tuple[dict[str, Any], dict[str, list[int]]]:
    """Count raw archived .pb.gz files and collect trip_update timestamps (read-only)."""
    result: dict[str, Any] = {}
    trip_ts: dict[str, list[int]] = {}
    if not raw_dir.is_dir():
        return result, trip_ts
    for feed_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        feed_key = feed_dir.name
        files_by_kind: dict[str, int] = {}
        timestamps: list[int] = []
        for kind in ("trip_update", "vehicle_position", "alert"):
            kind_dir = feed_dir / kind
            if not kind_dir.is_dir():
                continue
            count = 0
            for day_dir in kind_dir.iterdir():
                if not day_dir.is_dir():
                    continue
                try:
                    entries = list(os.scandir(day_dir))
                except OSError:
                    continue
                for entry in entries:
                    if not entry.is_file() or not entry.name.endswith(".pb.gz"):
                        continue
                    count += 1
                    if kind == "trip_update":
                        stem = entry.name.split(".", 1)[0]
                        try:
                            parsed = datetime.strptime(stem, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
                            timestamps.append(int(parsed.timestamp()))
                        except ValueError:
                            continue
            files_by_kind[kind] = count
        result[feed_key] = {
            "files_by_kind": files_by_kind,
            "trip_update_timestamps": sorted(set(timestamps)),
        }
        trip_ts[feed_key] = sorted(set(timestamps))
    return result, trip_ts


def _snapshot_sets(
    con: duckdb.DuckDBPyConnection,
) -> dict[str, dict[str, set[int]]]:
    """Distinct captured_at epochs per feed for each RT table (single snapshot read)."""
    tables = [
        "rt_stop_time_updates",
        "rt_trip_updates",
        "rt_vehicle_positions",
        "rt_alerts",
    ]
    out: dict[str, dict[str, set[int]]] = {}
    for table in tables:
        rows = _rows(
            con,
            f"""
            SELECT feed_key, epoch(captured_at) AS cap_epoch
            FROM (SELECT DISTINCT feed_key, captured_at FROM rt.{table}) t
            ORDER BY 1, 2
            """,
        )
        per: dict[str, set[int]] = {}
        for row in rows:
            per.setdefault(str(row["feed_key"]), set()).add(round(float(row["cap_epoch"])))
        out[table] = per
    return out


def _delay_stats_sql(inner_sql: str, value_col: str) -> str:
    return f"""
        SELECT
            count(*) AS n,
            CAST(avg({value_col}) AS DOUBLE) AS mean,
            CAST(median({value_col}) AS DOUBLE) AS median,
            CAST(quantile_cont({value_col}, 0.05) AS DOUBLE) AS p05,
            CAST(quantile_cont({value_col}, 0.25) AS DOUBLE) AS p25,
            CAST(quantile_cont({value_col}, 0.75) AS DOUBLE) AS p75,
            CAST(quantile_cont({value_col}, 0.90) AS DOUBLE) AS p90,
            CAST(quantile_cont({value_col}, 0.95) AS DOUBLE) AS p95,
            CAST(min({value_col}) AS DOUBLE) AS min,
            CAST(max({value_col}) AS DOUBLE) AS max,
            CAST(count(*) FILTER (WHERE {value_col} > 300) * 1.0
                 / NULLIF(count(*), 0) AS DOUBLE) AS share_gt_300s,
            CAST(count(*) FILTER (WHERE {value_col} > 900) * 1.0
                 / NULLIF(count(*), 0) AS DOUBLE) AS share_gt_900s,
            CAST(count(*) FILTER (WHERE {value_col} < 0) * 1.0
                 / NULLIF(count(*), 0) AS DOUBLE) AS share_negative
        FROM ({inner_sql}) t
        WHERE {value_col} IS NOT NULL
    """


def _round_delay_stats(raw: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": _int(raw.get("n"))}
    for key in ("mean", "median", "p05", "p25", "p75", "p90", "p95", "min", "max"):
        out[key] = _round(raw.get(key), 1)
    for key in ("share_gt_300s", "share_gt_900s", "share_negative"):
        out[key] = _round(raw.get(key), 4)
    return out


def _local_presence(root: Path) -> dict[str, Any]:
    """Check read-only whether xROAD/weather data or env key names exist (no values)."""
    pattern = re.compile(r"(xroad|jartic|traffic|weather|jma|amedas)", re.IGNORECASE)
    data_dir = root / "data"
    candidate_dirs = [data_dir, data_dir / "raw", data_dir / "parquet"]
    matches: list[str] = []
    for directory in candidate_dirs:
        if not directory.is_dir():
            continue
        try:
            for entry in sorted(directory.iterdir()):
                if pattern.search(entry.name):
                    matches.append(entry.relative_to(root).as_posix())
        except OSError:
            continue
    env_names = sorted(k for k in os.environ if pattern.search(k))
    dotenv_names: list[str] = []
    dotenv = root / ".env"
    if dotenv.is_file():
        try:
            for line in dotenv.read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                key = stripped.split("=", 1)[0].strip()
                if pattern.search(key):
                    dotenv_names.append(key)
        except OSError:
            pass
    return {
        "searched": [
            "data/ top-level entries",
            "data/raw/ top-level entries",
            "data/parquet/ top-level entries",
            "environment variable names (not values)",
            ".env key names (not values)",
        ],
        "files_matching": matches,
        "env_keys_matching": env_names,
        "dotenv_keys_matching": sorted(set(dotenv_names)),
        "local_data_present": bool(matches),
    }


def _per_feed_table_quirks(
    con: duckdb.DuckDBPyConnection, feed: str
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    stu = _one(
        con,
        """
        SELECT
            count(*) AS rows,
            count(*) FILTER (WHERE arrival_delay IS NOT NULL
                                  OR departure_delay IS NOT NULL) AS explicit_delay_rows,
            count(arrival_delay) AS arrival_delay_nonnull,
            count(departure_delay) AS departure_delay_nonnull,
            count(arrival_time) AS arrival_time_nonnull,
            count(departure_time) AS departure_time_nonnull,
            count(stop_id) AS stop_id_nonnull,
            count(route_id) AS route_id_nonnull,
            count(direction_id) AS direction_id_nonnull,
            count(start_date) AS start_date_nonnull,
            count(start_time) AS start_time_nonnull,
            count(vehicle_id) AS vehicle_id_nonnull,
            count(stop_sequence) AS stop_sequence_nonnull,
            count(entity_id) AS entity_id_nonnull,
            count(distinct trip_id) AS distinct_trips,
            count(distinct stop_id) AS distinct_stops_raw,
            count(distinct route_id) AS distinct_routes_raw,
            count(distinct captured_at) AS distinct_snapshots,
            min(epoch(captured_at)) AS min_cap_epoch,
            max(epoch(captured_at)) AS max_cap_epoch,
            count(*) FILTER (WHERE arrival_time IS NULL
                                  AND departure_time IS NULL) AS rows_without_predicted_time,
            count(*) - count(distinct (trip_id, stop_sequence, captured_at))
                AS duplicate_event_snapshot_rows
        FROM rt.rt_stop_time_updates
        WHERE feed_key = ?
        """,
        [feed],
    )
    stop_rel = {
        str(r["value"]): _int(r["n"])
        for r in _rows(
            con,
            """
            SELECT stop_schedule_relationship AS value, count(*) AS n
            FROM rt.rt_stop_time_updates WHERE feed_key = ? GROUP BY 1 ORDER BY 2 DESC
            """,
            [feed],
        )
    }
    sched_rel = {
        str(r["value"]): _int(r["n"])
        for r in _rows(
            con,
            """
            SELECT schedule_relationship AS value, count(*) AS n
            FROM rt.rt_stop_time_updates WHERE feed_key = ? GROUP BY 1 ORDER BY 2 DESC
            """,
            [feed],
        )
    }
    tu = _one(
        con,
        """
        SELECT
            count(*) AS rows,
            count(route_id) AS route_id_nonnull,
            count(direction_id) AS direction_id_nonnull,
            count(start_date) AS start_date_nonnull,
            count(start_time) AS start_time_nonnull,
            count(vehicle_id) AS vehicle_id_nonnull,
            count(trip_timestamp) AS trip_timestamp_nonnull,
            count(delay) AS delay_nonnull,
            count(distinct trip_id) AS distinct_trips,
            count(distinct captured_at) AS distinct_snapshots,
            min(epoch(captured_at)) AS min_cap_epoch,
            max(epoch(captured_at)) AS max_cap_epoch
        FROM rt.rt_trip_updates
        WHERE feed_key = ?
        """,
        [feed],
    )
    vp = _one(
        con,
        """
        SELECT
            count(*) AS rows,
            count(latitude) AS latitude_nonnull,
            count(longitude) AS longitude_nonnull,
            count(speed) AS speed_nonnull,
            count(stop_id) AS stop_id_nonnull,
            count(route_id) AS route_id_nonnull,
            count(trip_id) AS trip_id_nonnull,
            count(vehicle_id) AS vehicle_id_nonnull,
            count(position_timestamp) AS position_timestamp_nonnull,
            count(distinct trip_id) AS distinct_trips,
            count(distinct captured_at) AS distinct_snapshots,
            min(epoch(captured_at)) AS min_cap_epoch,
            max(epoch(captured_at)) AS max_cap_epoch
        FROM rt.rt_vehicle_positions
        WHERE feed_key = ?
        """,
        [feed],
    )
    vp_status = {
        str(r["value"]): _int(r["n"])
        for r in _rows(
            con,
            """
            SELECT current_status AS value, count(*) AS n
            FROM rt.rt_vehicle_positions WHERE feed_key = ? GROUP BY 1 ORDER BY 2 DESC
            """,
            [feed],
        )
    }
    alerts = _one(
        con,
        """
        SELECT
            count(*) AS rows,
            count(distinct entity_id) AS distinct_entities,
            count(distinct header_text) AS distinct_header_texts,
            min(epoch(captured_at)) AS min_cap_epoch,
            max(epoch(captured_at)) AS max_cap_epoch
        FROM rt.rt_alerts
        WHERE feed_key = ?
        """,
        [feed],
    )
    return (
        {
            "rows": stu,
            "schedule_relationship": sched_rel,
            "stop_schedule_relationship": stop_rel,
        },
        tu,
        {"rows": vp, "current_status": vp_status, "alerts": alerts},
    )


def _delay_breakdowns(
    con: duckdb.DuckDBPyConnection, feed: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    hour_rows = _rows(
        con,
        """
        SELECT
            CAST(floor(sched_sec / 3600.0) AS INTEGER) % 24 AS hour,
            count(*) AS n,
            CAST(avg(final_delay_sec) AS DOUBLE) AS mean,
            CAST(median(final_delay_sec) AS DOUBLE) AS median,
            CAST(quantile_cont(final_delay_sec, 0.90) AS DOUBLE) AS p90,
            CAST(count(*) FILTER (WHERE final_delay_sec > 300) * 1.0
                 / NULLIF(count(*), 0) AS DOUBLE) AS share_gt_300s
        FROM events
        WHERE feed_key = ? AND has_pre = 1 AND final_delay_sec IS NOT NULL
        GROUP BY 1 ORDER BY 1
        """,
        [feed],
    )
    by_hour = [
        {
            "hour": _int(r["hour"]),
            "n": _int(r["n"]),
            "mean_sec": _round(r["mean"], 1),
            "median_sec": _round(r["median"], 1),
            "p90_sec": _round(r["p90"], 1),
            "share_gt_300s": _round(r["share_gt_300s"], 4),
        }
        for r in hour_rows
    ]
    date_rows = _rows(
        con,
        """
        SELECT
            CAST(service_date AS VARCHAR) AS service_date,
            count(*) AS n,
            CAST(avg(final_delay_sec) AS DOUBLE) AS mean,
            CAST(median(final_delay_sec) AS DOUBLE) AS median,
            CAST(quantile_cont(final_delay_sec, 0.90) AS DOUBLE) AS p90,
            CAST(count(*) FILTER (WHERE final_delay_sec > 300) * 1.0
                 / NULLIF(count(*), 0) AS DOUBLE) AS share_gt_300s
        FROM events
        WHERE feed_key = ? AND has_pre = 1 AND final_delay_sec IS NOT NULL
        GROUP BY 1 ORDER BY 1
        """,
        [feed],
    )
    by_date = [
        {
            "service_date": str(r["service_date"]),
            "n": _int(r["n"]),
            "mean_sec": _round(r["mean"], 1),
            "median_sec": _round(r["median"], 1),
            "p90_sec": _round(r["p90"], 1),
            "share_gt_300s": _round(r["share_gt_300s"], 4),
        }
        for r in date_rows
    ]
    return by_hour, by_date


def _forecast_samples(con: duckdb.DuckDBPyConnection, feed: str, events_n: int, pre_n: int):
    horizons: dict[str, Any] = {}
    for minutes in HORIZONS_MIN:
        cutoff_offset = minutes * 60
        sched_anchored = _one(
            con,
            """
            WITH s AS (
                SELECT e.final_cap_epoch,
                    (SELECT max(j.cap_epoch) FROM joined j
                     WHERE j.feed_key = e.feed_key AND j.service_date = e.service_date
                       AND j.trip_id = e.trip_id AND j.stop_sequence = e.stop_sequence
                       AND j.cap_epoch <= e.sched_epoch - ?) AS t0
                FROM events e
                WHERE e.feed_key = ? AND e.has_pre = 1
            )
            SELECT
                count(*) AS final_pre_events,
                count(*) FILTER (WHERE t0 IS NOT NULL) AS events_with_snapshot_before_cutoff,
                count(*) FILTER (WHERE t0 IS NOT NULL AND final_cap_epoch > t0)
                    AS usable_events
            FROM s
            """,
            [cutoff_offset, feed],
        )
        target_anchored = _one(
            con,
            """
            WITH s AS (
                SELECT e.final_cap_epoch,
                    (SELECT max(j.cap_epoch) FROM joined j
                     WHERE j.feed_key = e.feed_key AND j.service_date = e.service_date
                       AND j.trip_id = e.trip_id AND j.stop_sequence = e.stop_sequence
                       AND j.cap_epoch <= e.final_pred_epoch - ?) AS t0
                FROM events e
                WHERE e.feed_key = ? AND e.has_pre = 1
            )
            SELECT
                count(*) AS final_pre_events,
                count(*) FILTER (WHERE t0 IS NOT NULL) AS events_with_snapshot_before_cutoff,
                count(*) FILTER (WHERE t0 IS NOT NULL AND final_cap_epoch > t0)
                    AS usable_events
            FROM s
            """,
            [cutoff_offset, feed],
        )
        rows_ahead = _one(
            con,
            """
            SELECT
                count(*) AS rows,
                count(distinct (service_date, trip_id, stop_sequence)) AS events
            FROM joined
            WHERE feed_key = ? AND sched_epoch - cap_epoch >= ?
            """,
            [feed, cutoff_offset],
        )
        horizons[str(minutes)] = {
            "schedule_anchored": {k: _int(v) for k, v in sched_anchored.items()},
            "target_anchored": {k: _int(v) for k, v in target_anchored.items()},
            "rows_sched_ahead": {k: _int(v) for k, v in rows_ahead.items()},
        }
    return {
        "event_universe": events_n,
        "final_pre_arrival_target_events": pre_n,
        "last_observed_target_events": events_n,
        "horizons": horizons,
    }


def _headway_stats(con: duckdb.DuckDBPyConnection, feed: str) -> dict[str, Any]:
    raw = _one(
        con,
        """
        SELECT
            count(*) AS pairs,
            CAST(median(headway_sec) AS DOUBLE) AS median_headway_sec,
            CAST(quantile_cont(headway_sec, 0.10) AS DOUBLE) AS p10_headway_sec,
            CAST(quantile_cont(headway_sec, 0.90) AS DOUBLE) AS p90_headway_sec,
            count(*) FILTER (WHERE headway_sec = 0) AS zero_headway_pairs,
            count(*) FILTER (WHERE headway_sec < 300) AS lt_300s_pairs,
            count(*) FILTER (WHERE headway_sec < 600) AS lt_600s_pairs,
            count(*) FILTER (
                WHERE sched_headway_sec > 0 AND headway_sec < 0.5 * sched_headway_sec
            ) AS lt_half_scheduled_pairs,
            count(*) FILTER (
                WHERE sched_headway_sec > 0 AND headway_sec > 1.5 * sched_headway_sec
            ) AS gt_1_5x_scheduled_pairs,
            count(*) FILTER (
                WHERE sched_headway_sec > 0 AND headway_sec > 2.0 * sched_headway_sec
            ) AS gt_2x_scheduled_pairs,
            CAST(median(CASE WHEN sched_headway_sec > 0
                              THEN headway_sec * 1.0 / sched_headway_sec END)
                 AS DOUBLE) AS median_observed_to_scheduled_ratio,
            CAST(median(abs(headway_sec - sched_headway_sec)) AS DOUBLE) AS median_abs_dev_sec
        FROM headway_pairs
        WHERE feed_key = ?
        """,
        [feed],
    )
    pairs = _int(raw.get("pairs"))
    horizons: dict[str, Any] = {}
    for minutes in HORIZONS_MIN:
        cutoff_offset = minutes * 60
        entry: dict[str, Any] = {}
        for label, anchor in (
            ("schedule_anchored", "sched_epoch"),
            ("target_anchored", "final_pred_epoch"),
        ):
            row = _one(
                con,
                f"""
                WITH p AS (
                    SELECT *, {anchor} - ? AS cut FROM headway_pairs WHERE feed_key = ?
                )
                SELECT
                    count(*) AS pairs,
                    count(*) FILTER (
                        WHERE first_cap_epoch <= cut AND prev_first_cap_epoch <= cut
                    ) AS both_seen_before_cutoff,
                    count(*) FILTER (
                        WHERE first_cap_epoch <= cut AND prev_first_cap_epoch <= cut
                          AND final_cap_epoch > cut
                    ) AS current_target_after_cutoff,
                    count(*) FILTER (
                        WHERE first_cap_epoch <= cut AND prev_first_cap_epoch <= cut
                          AND final_cap_epoch > cut AND prev_final_cap_epoch > cut
                    ) AS both_targets_after_cutoff
                FROM p
                """,
                [cutoff_offset, feed],
            )
            entry[label] = {k: _int(v) for k, v in row.items()}
        horizons[str(minutes)] = entry
    return {
        "pairs": pairs,
        "median_headway_sec": _round(raw.get("median_headway_sec"), 1),
        "p10_headway_sec": _round(raw.get("p10_headway_sec"), 1),
        "p90_headway_sec": _round(raw.get("p90_headway_sec"), 1),
        "zero_headway_pairs": _int(raw.get("zero_headway_pairs")),
        "lt_300s_pairs": _int(raw.get("lt_300s_pairs")),
        "lt_300s_share": _share(_int(raw.get("lt_300s_pairs")), pairs, 4),
        "lt_600s_pairs": _int(raw.get("lt_600s_pairs")),
        "lt_half_scheduled_pairs": _int(raw.get("lt_half_scheduled_pairs")),
        "gt_1_5x_scheduled_pairs": _int(raw.get("gt_1_5x_scheduled_pairs")),
        "gt_2x_scheduled_pairs": _int(raw.get("gt_2x_scheduled_pairs")),
        "median_observed_to_scheduled_ratio": _round(
            raw.get("median_observed_to_scheduled_ratio"), 3
        ),
        "median_abs_dev_sec": _round(raw.get("median_abs_dev_sec"), 1),
        "horizons": horizons,
    }


def _audit_bus(rt_path: Path, static_path: Path, raw_dir: Path, audit_epoch: float) -> dict:
    if not rt_path.is_file() or not static_path.is_file():
        missing = []
        if not rt_path.is_file():
            missing.append(f"RT DuckDB not found: {rt_path}")
        if not static_path.is_file():
            missing.append(f"static DuckDB not found: {static_path}")
        return {
            "status": "unavailable",
            "reason": "; ".join(missing),
            "feeds": {},
            "totals": {},
            "methodology": METHODOLOGY,
        }

    con = duckdb.connect()
    con.execute("SET TimeZone = 'Asia/Tokyo'")
    con.execute("PRAGMA threads = 4")
    escaped_rt = rt_path.resolve().as_posix().replace("'", "''")
    escaped_static = static_path.resolve().as_posix().replace("'", "''")
    con.execute(f"ATTACH '{escaped_static}' AS st (READ_ONLY)")
    con.execute(f"ATTACH '{escaped_rt}' AS rt (READ_ONLY)")

    # Freeze static helpers and the joined analysis table once so every query sees
    # the same in-memory snapshot of the live views.
    con.execute(
        """
        CREATE TEMP TABLE static_stop_times AS
        SELECT feed_key, trip_id, CAST(stop_sequence AS BIGINT) AS stop_sequence,
               ANY_VALUE(stop_id) AS stop_id,
               ANY_VALUE(arrival_sec) AS arrival_sec,
               ANY_VALUE(departure_sec) AS departure_sec
        FROM st.stop_times_typed
        GROUP BY 1, 2, 3
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE static_trips AS
        SELECT feed_key, trip_id, ANY_VALUE(route_id) AS route_id,
               ANY_VALUE(direction_id) AS direction_id,
               ANY_VALUE(service_id) AS service_id
        FROM st.trips_current
        GROUP BY 1, 2
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE static_active_dates AS
        SELECT DISTINCT feed_key, service_id, service_date
        FROM st.service_active_dates
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE joined AS
        WITH base AS (
            SELECT
                u.feed_key,
                u.captured_at,
                epoch(u.captured_at) AS cap_epoch,
                u.header_timestamp,
                u.trip_id,
                CAST(u.stop_sequence AS BIGINT) AS stop_sequence,
                COALESCE(u.stop_id, s.stop_id) AS stop_id,
                COALESCE(u.route_id, t.route_id) AS route_id,
                COALESCE(u.direction_id, t.direction_id) AS direction_id,
                t.service_id,
                s.arrival_sec,
                s.departure_sec,
                CASE
                    WHEN u.departure_time IS NOT NULL
                         AND s.departure_sec IS NOT NULL THEN u.departure_time
                    WHEN u.arrival_time IS NOT NULL
                         AND s.arrival_sec IS NOT NULL THEN u.arrival_time
                END AS pred_epoch,
                CASE
                    WHEN u.departure_time IS NOT NULL
                         AND s.departure_sec IS NOT NULL THEN s.departure_sec
                    WHEN u.arrival_time IS NOT NULL
                         AND s.arrival_sec IS NOT NULL THEN s.arrival_sec
                END AS sched_sec,
                u.arrival_time,
                u.departure_time,
                u.arrival_delay,
                u.departure_delay,
                u.start_date,
                u.stop_id AS rt_stop_id,
                u.route_id AS rt_route_id,
                u.stop_schedule_relationship
            FROM rt.rt_stop_time_updates u
            LEFT JOIN static_stop_times s
              ON s.feed_key = u.feed_key
             AND s.trip_id = u.trip_id
             AND s.stop_sequence = CAST(u.stop_sequence AS BIGINT)
             AND (u.stop_id IS NULL OR s.stop_id = u.stop_id)
            LEFT JOIN static_trips t
              ON t.feed_key = u.feed_key AND t.trip_id = u.trip_id
            WHERE COALESCE(u.departure_time, u.arrival_time) IS NOT NULL
              AND u.stop_sequence IS NOT NULL
        ),
        dated AS (
            SELECT *,
                CASE
                    WHEN pred_epoch IS NOT NULL AND sched_sec IS NOT NULL THEN
                        CAST(
                            timezone('Asia/Tokyo', to_timestamp(pred_epoch)) AS DATE
                        ) - CAST(FLOOR(sched_sec / 86400.0) AS INTEGER)
                END AS derived_service_date
            FROM base
        )
        SELECT
            feed_key, captured_at, cap_epoch, header_timestamp, trip_id,
            stop_sequence, stop_id, route_id, direction_id, service_id,
            arrival_sec, departure_sec, pred_epoch, sched_sec,
            arrival_time, departure_time, arrival_delay, departure_delay,
            start_date, rt_stop_id, rt_route_id, stop_schedule_relationship,
            derived_service_date AS service_date,
            CASE
                WHEN pred_epoch IS NOT NULL AND sched_sec IS NOT NULL
                     AND derived_service_date IS NOT NULL THEN
                    pred_epoch - (
                        epoch(CAST(derived_service_date AS TIMESTAMP)) - 32400 + sched_sec
                    )
            END AS delay_sec,
            CASE
                WHEN sched_sec IS NOT NULL AND derived_service_date IS NOT NULL THEN
                    epoch(CAST(derived_service_date AS TIMESTAMP)) - 32400 + sched_sec
            END AS sched_epoch
        FROM dated
        WHERE pred_epoch IS NOT NULL
          AND sched_sec IS NOT NULL
          AND derived_service_date IS NOT NULL
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE events AS
        WITH ranked AS (
            SELECT *,
                row_number() OVER (
                    PARTITION BY feed_key, service_date, trip_id, stop_sequence
                    ORDER BY captured_at DESC
                ) AS rn_last,
                row_number() OVER (
                    PARTITION BY feed_key, service_date, trip_id, stop_sequence
                    ORDER BY CASE WHEN cap_epoch <= pred_epoch THEN captured_at END DESC
                             NULLS LAST
                ) AS rn_pre
            FROM joined
        )
        SELECT
            feed_key, service_date, trip_id, stop_sequence,
            ANY_VALUE(service_id) AS service_id,
            ANY_VALUE(stop_id) AS stop_id,
            ANY_VALUE(route_id) AS route_id,
            ANY_VALUE(direction_id) AS direction_id,
            ANY_VALUE(sched_epoch) AS sched_epoch,
            ANY_VALUE(sched_sec) AS sched_sec,
            count(*) AS n_rows,
            count(DISTINCT captured_at) AS n_snaps,
            min(cap_epoch) AS first_cap_epoch,
            max(cap_epoch) AS last_cap_epoch,
            max(CASE WHEN rn_last = 1 THEN pred_epoch END) AS last_pred_epoch,
            max(CASE WHEN rn_last = 1 THEN delay_sec END) AS last_delay_sec,
            max(CASE WHEN rn_last = 1 THEN cap_epoch END) AS last_cap_epoch_obs,
            max(CASE WHEN rn_pre = 1 THEN pred_epoch END) AS final_pred_epoch,
            max(CASE WHEN rn_pre = 1 THEN delay_sec END) AS final_delay_sec,
            max(CASE WHEN rn_pre = 1 THEN cap_epoch END) AS final_cap_epoch,
            count(*) FILTER (WHERE rn_pre = 1) AS has_pre
        FROM ranked
        GROUP BY 1, 2, 3, 4
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE headway_pairs AS
        WITH ordered AS (
            SELECT *,
                lag(final_pred_epoch) OVER w AS prev_pred,
                lag(trip_id) OVER w AS prev_trip_id,
                lag(stop_sequence) OVER w AS prev_stop_sequence,
                lag(sched_epoch) OVER w AS prev_sched_epoch,
                lag(first_cap_epoch) OVER w AS prev_first_cap_epoch,
                lag(final_cap_epoch) OVER w AS prev_final_cap_epoch
            FROM events
            WHERE has_pre = 1
              AND route_id IS NOT NULL
              AND direction_id IS NOT NULL
              AND stop_id IS NOT NULL
            WINDOW w AS (
                PARTITION BY feed_key, route_id, direction_id, stop_id, service_date
                ORDER BY final_pred_epoch, trip_id, stop_sequence
            )
        )
        SELECT
            feed_key, service_date, route_id, direction_id, stop_id,
            trip_id, stop_sequence, prev_trip_id, prev_stop_sequence,
            sched_epoch, prev_sched_epoch, final_pred_epoch, prev_pred,
            first_cap_epoch, prev_first_cap_epoch,
            final_cap_epoch, prev_final_cap_epoch,
            final_pred_epoch - prev_pred AS headway_sec,
            sched_epoch - prev_sched_epoch AS sched_headway_sec
        FROM ordered
        WHERE prev_pred IS NOT NULL
          AND trip_id <> prev_trip_id
          AND final_pred_epoch - prev_pred >= 0
        """
    )

    feeds = [
        str(r[0])
        for r in con.execute(
            "SELECT DISTINCT feed_key FROM rt.rt_stop_time_updates ORDER BY 1"
        ).fetchall()
    ]
    snapshot_sets = _snapshot_sets(con)
    raw_scan, raw_trip_ts = _raw_snapshot_scan(raw_dir) if raw_dir.is_dir() else ({}, {})

    static_active_map: dict[str, set[str]] = {}
    for row in _rows(
        con,
        "SELECT DISTINCT feed_key, CAST(service_date AS VARCHAR) AS d FROM static_active_dates",
    ):
        static_active_map.setdefault(str(row["feed_key"]), set()).add(str(row["d"]))
    mismatch_counts = {
        str(r["feed_key"]): _int(r["n"])
        for r in _rows(
            con,
            """
            SELECT e.feed_key, count(*) AS n
            FROM events e
            LEFT JOIN static_active_dates sa
              ON sa.feed_key = e.feed_key
             AND sa.service_id = e.service_id
             AND sa.service_date = e.service_date
            WHERE sa.service_date IS NULL
            GROUP BY 1
            """,
        )
    }

    coverage_rows = _rows(
        con,
        """
        SELECT feed_key, CAST(service_date AS VARCHAR) AS service_date,
               count(*) AS stu_rows, count(DISTINCT captured_at) AS snapshots,
               count(DISTINCT trip_id) AS trips, count(DISTINCT stop_id) AS stops,
               count(DISTINCT route_id) AS routes
        FROM joined GROUP BY 1, 2 ORDER BY 1, 2
        """,
    )
    coverage_events = _rows(
        con,
        """
        SELECT feed_key, CAST(service_date AS VARCHAR) AS service_date,
               count(*) AS events,
               count(*) FILTER (WHERE has_pre = 1) AS final_pre_events,
               CAST(median(final_delay_sec) AS DOUBLE) AS median_final_delay_sec,
               CAST(quantile_cont(final_delay_sec, 0.90) AS DOUBLE) AS p90_final_delay_sec
        FROM events GROUP BY 1, 2 ORDER BY 1, 2
        """,
    )
    cov_join: dict[tuple[str, str], dict[str, Any]] = {}
    for row in coverage_rows:
        key = (str(row["feed_key"]), str(row["service_date"]))
        cov_join[key] = {
            "service_date": key[1],
            "stu_rows": _int(row["stu_rows"]),
            "snapshots": _int(row["snapshots"]),
            "trips": _int(row["trips"]),
            "stops": _int(row["stops"]),
            "routes": _int(row["routes"]),
        }
    for row in coverage_events:
        key = (str(row["feed_key"]), str(row["service_date"]))
        entry = cov_join.setdefault(key, {"service_date": key[1]})
        entry.update(
            {
                "events": _int(row["events"]),
                "final_pre_events": _int(row["final_pre_events"]),
                "median_final_delay_sec": _round(row["median_final_delay_sec"], 1),
                "p90_final_delay_sec": _round(row["p90_final_delay_sec"], 1),
            }
        )

    headway_horizon_rows: dict[str, dict[str, Any]] = {}
    headway_totals = _headway_total(con)

    feeds_out: dict[str, Any] = {}
    for feed in feeds:
        quirks_raw, tu, vp_alerts = _per_feed_table_quirks(con, feed)
        stu = quirks_raw["rows"]
        vp = vp_alerts["rows"]
        alerts = vp_alerts["alerts"]
        static_counts = _one(
            con,
            """
            SELECT
                (SELECT count(*) FROM static_stop_times WHERE feed_key = ?) AS stop_times_rows,
                (SELECT count(DISTINCT trip_id) FROM static_stop_times
                 WHERE feed_key = ?) AS stop_times_trips,
                (SELECT count(DISTINCT stop_id) FROM static_stop_times
                 WHERE feed_key = ?) AS stop_times_stops,
                (SELECT count(*) FROM static_trips WHERE feed_key = ?) AS trips_current,
                (SELECT count(DISTINCT route_id) FROM static_trips
                 WHERE feed_key = ?) AS trips_routes,
                (SELECT count(*) FROM st.routes_current WHERE feed_key = ?) AS routes_current,
                (SELECT count(*) FROM st.stops_typed WHERE feed_key = ?) AS stops_typed,
                (SELECT count(DISTINCT service_date) FROM st.service_active_dates
                 WHERE feed_key = ?) AS active_dates
            """,
            [feed] * 8,
        )
        static_join = _one(
            con,
            """
            SELECT
                count(*) AS rows,
                count(*) FILTER (WHERE s.stop_id IS NOT NULL) AS matched_rows,
                count(*) FILTER (WHERE u.stop_id IS NULL) AS null_stop_id_rows,
                count(*) FILTER (WHERE s.stop_id IS NULL) AS unmatched_rows,
                count(DISTINCT u.trip_id) FILTER (WHERE s.stop_id IS NULL)
                    AS unmatched_trips,
                count(DISTINCT u.stop_id) FILTER (WHERE s.stop_id IS NULL)
                    AS unmatched_stops
            FROM rt.rt_stop_time_updates u
            LEFT JOIN static_stop_times s
              ON s.feed_key = u.feed_key
             AND s.trip_id = u.trip_id
             AND s.stop_sequence = CAST(u.stop_sequence AS BIGINT)
             AND (u.stop_id IS NULL OR s.stop_id = u.stop_id)
            WHERE u.feed_key = ?
            """,
            [feed],
        )
        static_trips_without_rt = _one(
            con,
            """
            SELECT count(*) AS n
            FROM static_trips t
            WHERE t.feed_key = ?
              AND NOT EXISTS (
                  SELECT 1 FROM rt.rt_stop_time_updates u
                  WHERE u.feed_key = t.feed_key AND u.trip_id = t.trip_id
              )
            """,
            [feed],
        )["n"]
        enriched = _one(
            con,
            """
            SELECT count(DISTINCT trip_id) AS trips, count(DISTINCT stop_id) AS stops,
                   count(DISTINCT route_id) AS routes,
                   count(DISTINCT direction_id) AS directions
            FROM events WHERE feed_key = ?
            """,
            [feed],
        )
        derived_rows = _one(
            con,
            """
            SELECT count(*) AS joined_rows, count(delay_sec) AS delay_rows,
                   count(*) - count(DISTINCT (service_date, trip_id, stop_sequence,
                                              captured_at)) AS duplicate_event_snapshot_rows
            FROM joined WHERE feed_key = ?
            """,
            [feed],
        )

        # Raw polling / empty snapshot estimates for this feed.
        raw_info = raw_scan.get(feed, {})
        raw_ts = raw_trip_ts.get(feed, [])
        tu_snaps = sorted(snapshot_sets["rt_trip_updates"].get(feed, set()))
        stu_snaps = sorted(snapshot_sets["rt_stop_time_updates"].get(feed, set()))
        vp_snaps = sorted(snapshot_sets["rt_vehicle_positions"].get(feed, set()))
        alert_snaps = sorted(snapshot_sets["rt_alerts"].get(feed, set()))
        raw_polling: dict[str, Any] = {
            "raw_archive_available": bool(raw_info),
            "files_by_kind": raw_info.get("files_by_kind", {}),
            "nonempty_snapshots": {
                "trip_update": len(tu_snaps),
                "stop_time_update": len(stu_snaps),
                "vehicle_position": len(vp_snaps),
                "alert": len(alert_snaps),
            },
        }
        if raw_info and raw_ts:
            db_max = max(tu_snaps) if tu_snaps else None
            eligible = [t for t in raw_ts if db_max is not None and t <= db_max]
            trip_set = snapshot_sets["rt_trip_updates"].get(feed, set())
            empty_est = sum(1 for t in eligible if t not in trip_set)
            pending = sum(1 for t in raw_ts if t > db_max) if db_max is not None else len(raw_ts)
            raw_polling.update(
                {
                    "trip_update_files": len(raw_ts),
                    "raw_first_captured_at": _iso_jst(raw_ts[0]),
                    "raw_last_captured_at": _iso_jst(raw_ts[-1]),
                    "estimated_empty_trip_update_snapshots": empty_est,
                    "raw_trip_update_files_after_db_max": pending,
                    "polling_interval_sec": _gap_stats(raw_ts, within_sec=3600),
                }
            )
        else:
            raw_polling.update(
                {
                    "trip_update_files": 0,
                    "raw_first_captured_at": None,
                    "raw_last_captured_at": None,
                    "estimated_empty_trip_update_snapshots": None,
                    "raw_trip_update_files_after_db_max": None,
                    "polling_interval_sec": None,
                }
            )
        nonempty_cadence = _gap_stats(tu_snaps)

        min_cap = stu.get("min_cap_epoch")
        max_cap = stu.get("max_cap_epoch")
        rows_n = _int(stu.get("rows"))
        # Delay distributions.
        row_stats = _round_delay_stats(
            _one(
                con,
                _delay_stats_sql("SELECT delay_sec FROM joined WHERE feed_key = ?", "delay_sec"),
                [feed],
            )
        )
        event_stats = _round_delay_stats(
            _one(
                con,
                _delay_stats_sql(
                    "SELECT final_delay_sec AS delay_sec FROM events "
                    "WHERE feed_key = ? AND has_pre = 1",
                    "delay_sec",
                ),
                [feed],
            )
        )
        by_hour, by_date = _delay_breakdowns(con, feed)

        # Staleness / duplicate quantification.
        stale = _one(
            con,
            """
            WITH ordered AS (
                SELECT feed_key, service_date, trip_id, stop_sequence,
                       cap_epoch, pred_epoch, header_timestamp,
                       lag(pred_epoch) OVER (
                           PARTITION BY feed_key, service_date, trip_id, stop_sequence
                           ORDER BY captured_at
                       ) AS prev_pred
                FROM joined WHERE feed_key = ?
            )
            SELECT
                count(*) AS rows,
                count(*) FILTER (WHERE prev_pred IS NOT NULL) AS transitions,
                count(*) FILTER (WHERE prev_pred IS NOT NULL AND pred_epoch = prev_pred)
                    AS unchanged_transitions,
                count(*) FILTER (
                    WHERE prev_pred IS NOT NULL AND pred_epoch < prev_pred
                ) AS earlier_transitions,
                count(*) FILTER (
                    WHERE prev_pred IS NOT NULL AND pred_epoch > prev_pred
                ) AS later_transitions,
                count(*) FILTER (WHERE cap_epoch > pred_epoch) AS cap_after_pred_rows,
                count(*) FILTER (WHERE cap_epoch - pred_epoch > 60)
                    AS cap_gt60_after_pred_rows,
                count(*) FILTER (WHERE header_timestamp IS NULL) AS header_timestamp_null_rows,
                CAST(median(header_timestamp - cap_epoch) AS DOUBLE)
                    AS median_header_minus_cap_sec,
                CAST(quantile_cont(header_timestamp - cap_epoch, 0.05) AS DOUBLE)
                    AS p05_header_minus_cap_sec,
                CAST(quantile_cont(header_timestamp - cap_epoch, 0.95) AS DOUBLE)
                    AS p95_header_minus_cap_sec
            FROM ordered
            """,
            [feed],
        )
        ev_stale = _one(
            con,
            """
            SELECT
                count(*) AS events,
                count(*) FILTER (WHERE has_pre = 1) AS final_pre_events,
                count(*) FILTER (WHERE has_pre = 0) AS events_without_final_pre,
                CAST(median(n_snaps) AS DOUBLE) AS median_snapshots_per_event,
                CAST(quantile_cont(n_snaps, 0.90) AS DOUBLE)
                    AS p90_snapshots_per_event,
                max(n_snaps) AS max_snapshots_per_event,
                count(*) FILTER (WHERE last_pred_epoch <> final_pred_epoch)
                    AS events_last_vs_final_pre_pred_differs,
                count(*) FILTER (WHERE last_delay_sec <> final_delay_sec)
                    AS events_last_vs_final_pre_delay_differs,
                CAST(median(last_cap_epoch_obs - final_cap_epoch) AS DOUBLE)
                    AS median_last_obs_minus_final_pre_sec,
                CAST(median(last_delay_sec - final_delay_sec) AS DOUBLE)
                    AS median_last_minus_final_delay_sec,
                CAST(median(final_pred_epoch - final_cap_epoch) AS DOUBLE)
                    AS median_final_pre_lead_sec,
                CAST(quantile_cont(final_pred_epoch - final_cap_epoch, 0.05) AS DOUBLE)
                    AS p05_final_pre_lead_sec,
                CAST(quantile_cont(final_pred_epoch - final_cap_epoch, 0.95) AS DOUBLE)
                    AS p95_final_pre_lead_sec,
                count(*) FILTER (WHERE final_pred_epoch - final_cap_epoch <= 0)
                    AS final_pre_lead_nonpositive,
                CAST(median(sched_epoch - first_cap_epoch) AS DOUBLE)
                    AS median_first_seen_lead_sec,
                CAST(quantile_cont(sched_epoch - first_cap_epoch, 0.10) AS DOUBLE)
                    AS p10_first_seen_lead_sec,
                CAST(quantile_cont(sched_epoch - first_cap_epoch, 0.25) AS DOUBLE)
                    AS p25_first_seen_lead_sec,
                CAST(quantile_cont(sched_epoch - first_cap_epoch, 0.75) AS DOUBLE)
                    AS p75_first_seen_lead_sec,
                CAST(quantile_cont(sched_epoch - first_cap_epoch, 0.90) AS DOUBLE)
                    AS p90_first_seen_lead_sec,
                count(*) FILTER (WHERE sched_epoch - first_cap_epoch >= 900)
                    AS first_seen_ge_15m,
                count(*) FILTER (WHERE sched_epoch - first_cap_epoch >= 1800)
                    AS first_seen_ge_30m,
                count(*) FILTER (WHERE sched_epoch - first_cap_epoch >= 3600)
                    AS first_seen_ge_60m
            FROM events WHERE feed_key = ?
            """,
            [feed],
        )

        # Service-date coverage.
        feed_cov = [dict(v) for (fk, _d), v in sorted(cov_join.items()) if fk == feed]
        observed_dates = {str(r["service_date"]) for r in feed_cov}
        active_all = static_active_map.get(feed, set())
        if observed_dates:
            lo, hi = min(observed_dates), max(observed_dates)
            active_in_range = {d for d in active_all if lo <= d <= hi}
            missing_active = sorted(active_in_range - observed_dates)
            observed_not_static = sorted(observed_dates - active_all)
        else:
            active_in_range, missing_active, observed_not_static = set(), [], []
        for row in feed_cov:
            row["static_calendar_active"] = str(row["service_date"]) in active_all
        calendar = {
            "observed_service_dates": len(observed_dates),
            "static_active_dates_in_observed_range": len(active_in_range),
            "static_active_dates_without_rt": missing_active,
            "observed_dates_not_static_active": observed_not_static,
            "events_service_id_calendar_mismatch": mismatch_counts.get(feed, 0),
        }

        horizons = {
            "event_universe": _int(ev_stale.get("events")),
            "final_pre_arrival_target_events": _int(ev_stale.get("final_pre_events")),
            "last_observed_target_events": _int(ev_stale.get("events")),
        }
        samples = _forecast_samples(
            con, feed, _int(ev_stale.get("events")), _int(ev_stale.get("final_pre_events"))
        )
        horizons.update({"horizons": samples["horizons"]})

        headway = _headway_stats(con, feed)

        # Field-quirk notes.
        notes: list[str] = []
        if _int(stu.get("explicit_delay_rows")) == 0:
            notes.append(
                "No explicit arrival_delay/departure_delay populated; delays must be derived "
                "from predicted absolute times minus static schedule."
            )
        if _int(stu.get("start_date_nonnull")) == 0:
            notes.append(
                "start_date absent in all STU rows; service date inferred in JST from predicted "
                "time and static schedule seconds."
            )
        if _int(stu.get("stop_id_nonnull")) == 0 and rows_n:
            notes.append(
                "stop_id is null in all STU rows; filled from static stop_times by "
                "(trip_id, stop_sequence)."
            )
        elif _int(stu.get("stop_id_nonnull")) < rows_n:
            notes.append(
                f"stop_id null in {rows_n - _int(stu.get('stop_id_nonnull'))} rows; filled from "
                "static schedule."
            )
        if _int(stu.get("route_id_nonnull")) == 0 and rows_n:
            notes.append(
                "route_id is null in all STU rows; filled from static trips_current by trip_id."
            )
        if _int(stu.get("departure_time_nonnull")) == 0 and _int(stu.get("arrival_time_nonnull")):
            notes.append("departure_time absent; only arrival_time predicted.")
        if _int(static_join.get("unmatched_rows")) > 0:
            notes.append(
                f"{int(static_join['unmatched_rows'])} STU rows "
                f"({_int(static_join['unmatched_rows']) / max(rows_n, 1):.2%}) match no static "
                f"stop_times row ({int(static_join['unmatched_trips'])} trips, "
                f"{int(static_join['unmatched_stops'])} stop_ids); excluded from delay/forecast "
                "tables."
            )
        if _int(stu.get("rows_without_predicted_time")) > 0:
            notes.append(
                f"{int(stu['rows_without_predicted_time'])} STU rows have neither arrival_time "
                "nor departure_time (includes NO_DATA schedule relationship rows)."
            )
        stop_rel = quirks_raw["stop_schedule_relationship"]
        if stop_rel.get("NO_DATA", 0) > 0:
            notes.append(f"stop_schedule_relationship NO_DATA rows: {stop_rel['NO_DATA']}.")
        if _int(ev_stale.get("events_last_vs_final_pre_pred_differs")) > 0:
            notes.append(
                "Last observed prediction differs from the final pre-arrival prediction in "
                f"{int(ev_stale['events_last_vs_final_pre_pred_differs'])}/"
                f"{int(ev_stale['events'])} events; last-observed snapshots are largely "
                "post-arrival."
            )
        if _int(stu.get("duplicate_event_snapshot_rows")) > 0:
            notes.append(
                f"Duplicate rows within an event-snapshot: "
                f"{int(stu['duplicate_event_snapshot_rows'])}."
            )

        quirks = {
            "rt_stop_time_updates": {
                "rows": rows_n,
                "explicit_delay_rows": _int(stu.get("explicit_delay_rows")),
                "nonnull_counts": {
                    key: _int(stu.get(f"{key}_nonnull"))
                    for key in (
                        "arrival_delay",
                        "departure_delay",
                        "arrival_time",
                        "departure_time",
                        "stop_id",
                        "route_id",
                        "direction_id",
                        "start_date",
                        "start_time",
                        "vehicle_id",
                        "stop_sequence",
                        "entity_id",
                    )
                },
                "rows_without_predicted_time": _int(stu.get("rows_without_predicted_time")),
                "distinct_trips_raw": _int(stu.get("distinct_trips")),
                "distinct_stops_raw": _int(stu.get("distinct_stops_raw")),
                "distinct_routes_raw": _int(stu.get("distinct_routes_raw")),
                "distinct_snapshots": _int(stu.get("distinct_snapshots")),
                "schedule_relationship": quirks_raw["schedule_relationship"],
                "stop_schedule_relationship": quirks_raw["stop_schedule_relationship"],
                "static_join": {
                    "rows": _int(static_join.get("rows")),
                    "matched_rows": _int(static_join.get("matched_rows")),
                    "unmatched_rows": _int(static_join.get("unmatched_rows")),
                    "unmatched_pct": _share(
                        _int(static_join.get("unmatched_rows")), _int(static_join.get("rows"))
                    ),
                    "null_stop_id_rows": _int(static_join.get("null_stop_id_rows")),
                    "unmatched_trips": _int(static_join.get("unmatched_trips")),
                    "unmatched_stops": _int(static_join.get("unmatched_stops")),
                },
                "derived_rows": {
                    "joined_rows": _int(derived_rows.get("joined_rows")),
                    "delay_rows": _int(derived_rows.get("delay_rows")),
                    "duplicate_event_snapshot_rows_joined": _int(
                        derived_rows.get("duplicate_event_snapshot_rows")
                    ),
                },
            },
            "rt_trip_updates": {
                "rows": _int(tu.get("rows")),
                "nonnull_counts": {
                    key: _int(tu.get(f"{key}_nonnull"))
                    for key in (
                        "route_id",
                        "direction_id",
                        "start_date",
                        "start_time",
                        "vehicle_id",
                        "trip_timestamp",
                        "delay",
                    )
                },
                "distinct_trips": _int(tu.get("distinct_trips")),
                "distinct_snapshots": _int(tu.get("distinct_snapshots")),
            },
            "rt_vehicle_positions": {
                "rows": _int(vp.get("rows")),
                "nonnull_counts": {
                    key: _int(vp.get(f"{key}_nonnull"))
                    for key in (
                        "latitude",
                        "longitude",
                        "speed",
                        "stop_id",
                        "route_id",
                        "trip_id",
                        "vehicle_id",
                        "position_timestamp",
                    )
                },
                "current_status": vp_alerts["current_status"],
                "distinct_trips": _int(vp.get("distinct_trips")),
                "distinct_snapshots": _int(vp.get("distinct_snapshots")),
            },
            "rt_alerts": {
                "rows": _int(alerts.get("rows")),
                "distinct_entities": _int(alerts.get("distinct_entities")),
                "distinct_header_texts": _int(alerts.get("distinct_header_texts")),
            },
            "static_counts": {
                "stop_times_rows": _int(static_counts.get("stop_times_rows")),
                "stop_times_trips": _int(static_counts.get("stop_times_trips")),
                "stop_times_stops": _int(static_counts.get("stop_times_stops")),
                "trips_current": _int(static_counts.get("trips_current")),
                "trips_routes": _int(static_counts.get("trips_routes")),
                "routes_current": _int(static_counts.get("routes_current")),
                "stops_typed": _int(static_counts.get("stops_typed")),
                "service_active_dates": _int(static_counts.get("active_dates")),
                "static_trips_without_rt": _int(static_trips_without_rt),
            },
            "enriched_unique_counts": {
                "trips": _int(enriched.get("trips")),
                "stops": _int(enriched.get("stops")),
                "routes": _int(enriched.get("routes")),
                "directions": _int(enriched.get("directions")),
            },
            "notes": notes,
        }

        transitions = _int(stale.get("transitions"))
        stale_rows = _int(stale.get("rows"))
        last_vs_pre_n = _int(ev_stale.get("events_last_vs_final_pre_pred_differs"))
        events_n = _int(ev_stale.get("events"))
        missingness = {
            "explicit_delay_rows": _int(stu.get("explicit_delay_rows")),
            "rows_without_predicted_time": _int(stu.get("rows_without_predicted_time")),
            "duplicate_event_snapshot_rows_raw": _int(stu.get("duplicate_event_snapshot_rows")),
            "duplicate_event_snapshot_rows_joined": _int(
                derived_rows.get("duplicate_event_snapshot_rows")
            ),
            "events": events_n,
            "final_pre_events": _int(ev_stale.get("final_pre_events")),
            "events_without_final_pre": _int(ev_stale.get("events_without_final_pre")),
            "snapshots_per_event": {
                "median": _round(ev_stale.get("median_snapshots_per_event"), 1),
                "p90": _round(ev_stale.get("p90_snapshots_per_event"), 1),
                "max": _int(ev_stale.get("max_snapshots_per_event")),
            },
            "consecutive_prediction_transitions": transitions,
            "unchanged_prediction_transitions": _int(stale.get("unchanged_transitions")),
            "unchanged_prediction_share": _share(
                _int(stale.get("unchanged_transitions")), transitions
            ),
            "prediction_moved_earlier_share": _share(
                _int(stale.get("earlier_transitions")), transitions
            ),
            "prediction_moved_later_share": _share(
                _int(stale.get("later_transitions")), transitions
            ),
            "rows_captured_after_predicted_time": _int(stale.get("cap_after_pred_rows")),
            "rows_captured_after_predicted_time_share": _share(
                _int(stale.get("cap_after_pred_rows")), stale_rows
            ),
            "rows_captured_gt60s_after_predicted_time": _int(stale.get("cap_gt60_after_pred_rows")),
            "rows_captured_gt60s_after_predicted_time_share": _share(
                _int(stale.get("cap_gt60_after_pred_rows")), stale_rows
            ),
            "header_timestamp_null_rows": _int(stale.get("header_timestamp_null_rows")),
            "header_minus_captured_sec": {
                "median": _round(stale.get("median_header_minus_cap_sec"), 1),
                "p05": _round(stale.get("p05_header_minus_cap_sec"), 1),
                "p95": _round(stale.get("p95_header_minus_cap_sec"), 1),
            },
            "final_pre_lead_time_sec": {
                "median": _round(ev_stale.get("median_final_pre_lead_sec"), 1),
                "p05": _round(ev_stale.get("p05_final_pre_lead_sec"), 1),
                "p95": _round(ev_stale.get("p95_final_pre_lead_sec"), 1),
                "nonpositive_count": _int(ev_stale.get("final_pre_lead_nonpositive")),
            },
            "first_seen_lead_time_sec": {
                "median": _round(ev_stale.get("median_first_seen_lead_sec"), 1),
                "p10": _round(ev_stale.get("p10_first_seen_lead_sec"), 1),
                "p25": _round(ev_stale.get("p25_first_seen_lead_sec"), 1),
                "p75": _round(ev_stale.get("p75_first_seen_lead_sec"), 1),
                "p90": _round(ev_stale.get("p90_first_seen_lead_sec"), 1),
                "events_ge_15m": _int(ev_stale.get("first_seen_ge_15m")),
                "events_ge_30m": _int(ev_stale.get("first_seen_ge_30m")),
                "events_ge_60m": _int(ev_stale.get("first_seen_ge_60m")),
            },
            "last_observed_vs_final_pre": {
                "events_pred_differs": last_vs_pre_n,
                "events_pred_differs_share": _share(last_vs_pre_n, events_n),
                "events_delay_differs": _int(
                    ev_stale.get("events_last_vs_final_pre_delay_differs")
                ),
                "median_last_obs_minus_final_pre_cap_sec": _round(
                    ev_stale.get("median_last_obs_minus_final_pre_sec"), 1
                ),
                "median_last_minus_final_delay_sec": _round(
                    ev_stale.get("median_last_minus_final_delay_sec"), 1
                ),
            },
        }

        freshness_sec = round(audit_epoch - float(max_cap), 1) if max_cap is not None else None
        feeds_out[feed] = {
            "table_rows": {
                "rt_stop_time_updates": rows_n,
                "rt_trip_updates": _int(tu.get("rows")),
                "rt_vehicle_positions": _int(vp.get("rows")),
                "rt_alerts": _int(alerts.get("rows")),
            },
            "captured_at": {
                "stu_min": _iso_jst(min_cap),
                "stu_max": _iso_jst(max_cap),
                "freshness_sec": freshness_sec,
                "freshness_min": _round(freshness_sec / 60.0, 1)
                if freshness_sec is not None
                else None,
            },
            "raw_polling": raw_polling,
            "nonempty_snapshot_cadence_trip_updates_sec": nonempty_cadence,
            "unique_counts": {
                "rt_raw_stu": {
                    "trips": _int(stu.get("distinct_trips")),
                    "stops": _int(stu.get("distinct_stops_raw")),
                    "routes": _int(stu.get("distinct_routes_raw")),
                },
                "rt_enriched": {
                    "trips": _int(enriched.get("trips")),
                    "stops": _int(enriched.get("stops")),
                    "routes": _int(enriched.get("routes")),
                    "directions": _int(enriched.get("directions")),
                },
                "static": {
                    "trips": _int(static_counts.get("trips_current")),
                    "stops": _int(static_counts.get("stops_typed")),
                    "routes": _int(static_counts.get("routes_current")),
                    "stop_times_rows": _int(static_counts.get("stop_times_rows")),
                },
            },
            "field_quirks": quirks,
            "calendar": calendar,
            "coverage_by_service_date": feed_cov,
            "delay": {
                "row_level_all_stu_predictions": row_stats,
                "event_final_pre_arrival": event_stats,
                "by_hour_final_pre": by_hour,
                "by_service_date_final_pre": by_date,
            },
            "missingness_and_staleness": missingness,
            "forecast_samples": {
                "event_universe": _int(ev_stale.get("events")),
                "final_pre_arrival_target_events": _int(ev_stale.get("final_pre_events")),
                "last_observed_target_events": _int(ev_stale.get("events")),
                "horizons": samples["horizons"],
            },
            "headway": headway,
        }
        headway_horizon_rows[feed] = headway

    totals = _bus_totals(feeds_out, headway_totals)
    return {
        "status": "ok",
        "feeds": feeds_out,
        "totals": totals,
        "methodology": METHODOLOGY,
        "data_quality_notes": [
            (
                "All feeds predict absolute arrival/departure times only (no explicit delay "
                "fields, no start_date); delay and JST service date are derived and remain a "
                "proxy for actual arrival delay because no ground-truth arrival feed exists."
            ),
            (
                "Raw archive snapshot counts include empty polls; DB tables only contain "
                "non-empty snapshots, so raw files minus DB snapshots approximates empty polls."
            ),
            (
                "Last observed snapshot per event is often post-arrival (stale); use the final "
                "pre-arrival snapshot (captured_at <= predicted time) or a fixed cutoff snapshot."
            ),
            (
                "The live collector/extractor may add rows between runs; generated_at, "
                "captured_at maxima and provenance mtimes identify the snapshot audited here."
            ),
            "xROAD and weather data are absent locally; bus audit covers GTFS-RT only.",
        ],
    }


def _headway_total(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    row = _one(
        con,
        """
        SELECT count(*) AS pairs,
               count(*) FILTER (WHERE headway_sec < 300) AS lt_300s_pairs,
               CAST(median(headway_sec) AS DOUBLE) AS median_headway_sec
        FROM headway_pairs
        """,
    )
    return {
        "pairs": _int(row.get("pairs")),
        "lt_300s_pairs": _int(row.get("lt_300s_pairs")),
        "median_headway_sec": _round(row.get("median_headway_sec"), 1),
    }


def _bus_totals(feeds: dict[str, Any], headway_total: dict[str, Any]) -> dict[str, Any]:
    table_totals = {
        key: sum(int(f["table_rows"][key]) for f in feeds.values())
        for key in (
            "rt_stop_time_updates",
            "rt_trip_updates",
            "rt_vehicle_positions",
            "rt_alerts",
        )
    }
    events_total = sum(int(f["forecast_samples"]["event_universe"]) for f in feeds.values())
    final_pre_total = sum(
        int(f["forecast_samples"]["final_pre_arrival_target_events"]) for f in feeds.values()
    )
    horizons: dict[str, Any] = {}
    for minutes in HORIZONS_MIN:
        key = str(minutes)
        horizons[key] = {
            "schedule_anchored_usable_events": sum(
                int(f["forecast_samples"]["horizons"][key]["schedule_anchored"]["usable_events"])
                for f in feeds.values()
            ),
            "target_anchored_usable_events": sum(
                int(f["forecast_samples"]["horizons"][key]["target_anchored"]["usable_events"])
                for f in feeds.values()
            ),
            "rows_sched_ahead": sum(
                int(f["forecast_samples"]["horizons"][key]["rows_sched_ahead"]["rows"])
                for f in feeds.values()
            ),
        }
    raw_files = {
        kind: sum(int(f["raw_polling"]["files_by_kind"].get(kind, 0)) for f in feeds.values())
        for kind in ("trip_update", "vehicle_position", "alert")
    }
    events_without_final_pre = sum(
        int(f["missingness_and_staleness"]["events_without_final_pre"]) for f in feeds.values()
    )
    all_pairs = headway_total.get("pairs", 0)
    return {
        "feeds": len(feeds),
        "table_rows": table_totals,
        "raw_files_by_kind": raw_files,
        "event_universe": events_total,
        "final_pre_arrival_target_events": final_pre_total,
        "events_without_final_pre": events_without_final_pre,
        "horizons_usable_events": horizons,
        "headway": {
            "pairs": all_pairs,
            "lt_300s_pairs": headway_total.get("lt_300s_pairs", 0),
            "lt_300s_share": _share(headway_total.get("lt_300s_pairs", 0), all_pairs),
            "median_headway_sec": headway_total.get("median_headway_sec"),
        },
    }


def _empty_bus(status: str, reason: str) -> dict[str, Any]:
    return {
        "status": status,
        "reason": reason,
        "feeds": {},
        "totals": {},
        "methodology": METHODOLOGY,
    }


def build_audit(rt_path: Path, static_path: Path, raw_dir: Path, root: Path) -> dict[str, Any]:
    started = _utc_now()
    audit_epoch = started.timestamp()
    provenance: dict[str, Any] = {
        "script": "scripts/audit_forecast_data.py",
        "read_only": True,
        "paths": {
            "rt_db": rt_path.as_posix(),
            "static_db": static_path.as_posix(),
            "raw_rt_dir": raw_dir.as_posix(),
        },
        "exists": {
            "rt_db": rt_path.is_file(),
            "static_db": static_path.is_file(),
            "raw_rt_dir": raw_dir.is_dir(),
        },
        "mtimes": {},
    }
    for label, path in (("rt_db", rt_path), ("static_db", static_path)):
        if path.is_file():
            provenance["mtimes"][label] = datetime.fromtimestamp(
                path.stat().st_mtime, JST
            ).isoformat(timespec="seconds")

    try:
        bus = _audit_bus(rt_path, static_path, raw_dir, audit_epoch)
    except Exception as exc:  # noqa: BLE001 - keep JSON useful on live DB lock/parse failures
        bus = _empty_bus("error", f"{type(exc).__name__}: {exc}")

    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": _iso_utc_now(started),
        "generated_at_jst": datetime.fromtimestamp(audit_epoch, JST).isoformat(timespec="seconds"),
        "provenance": provenance,
        "bus_rt": bus,
        "external_data_presence": {
            "xroad": _local_presence(root),
            "weather_jma": _local_presence(root),
        },
        "external_research_notes": {
            "xroad": (
                "Web/API research is summarised in reports/forecast_data_audit.md; "
                "this JSON intentionally stores only local audit numbers."
            ),
            "weather_jma": (
                "Web research is summarised in reports/forecast_data_audit.md; "
                "this JSON intentionally stores only local audit numbers."
            ),
        },
    }
    return _jsonable(report)


def format_summary(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(
        f"Forecast data audit @ {report.get('generated_at_jst')} "
        f"(UTC {report.get('generated_at_utc')})"
    )
    prov = report.get("provenance", {})
    lines.append(
        f"paths: rt_db={prov.get('paths', {}).get('rt_db')} "
        f"static_db={prov.get('paths', {}).get('static_db')} "
        f"raw_rt={prov.get('paths', {}).get('raw_rt_dir')}"
    )
    bus = report.get("bus_rt", {})
    status = bus.get("status")
    lines.append(f"bus_rt status: {status}")
    if status != "ok":
        lines.append(f"  reason: {bus.get('reason')}")
    else:
        for feed, data in bus.get("feeds", {}).items():
            rows = data["table_rows"]["rt_stop_time_updates"]
            ev = data["forecast_samples"]["event_universe"]
            pre = data["forecast_samples"]["final_pre_arrival_target_events"]
            delay = data["delay"]["event_final_pre_arrival"]
            hz = data["forecast_samples"]["horizons"]
            usable = [str(hz[str(h)]["schedule_anchored"]["usable_events"]) for h in HORIZONS_MIN]
            raw_poll = data.get("raw_polling", {}).get("polling_interval_sec") or {}
            cadence = data.get("nonempty_snapshot_cadence_trip_updates_sec") or {}
            lines.append(
                f"- {feed}: STU rows={rows:,} events={ev:,} final_pre={pre:,} "
                f"delay_med={delay.get('median')}s p90={delay.get('p90')}s "
                f"usable 15/30/60m={'/'.join(usable)}"
            )
            lines.append(
                f"  raw_poll_med={raw_poll.get('median_sec')}s "
                f"nonempty_gap_med={cadence.get('median_sec')}s "
                f"raw_empty_est={data['raw_polling'].get('estimated_empty_trip_update_snapshots')} "
                f"last_vs_pre_differs="
                f"{data['missingness_and_staleness']['last_observed_vs_final_pre']['events_pred_differs_share']}"
            )
            for note in data["field_quirks"].get("notes", [])[:3]:
                lines.append(f"  quirk: {note}")
        totals = bus.get("totals", {})
        lines.append(
            "totals: rows={:,} events={:,} final_pre={:,} headway_pairs={:,} "
            "bunching(<300s)={}".format(
                int(totals.get("table_rows", {}).get("rt_stop_time_updates", 0)),
                int(totals.get("event_universe", 0)),
                int(totals.get("final_pre_arrival_target_events", 0)),
                int(totals.get("headway", {}).get("pairs", 0)),
                totals.get("headway", {}).get("lt_300s_pairs", 0),
            )
        )
        lines.append(
            "horizons usable events (schedule-anchored): "
            + ", ".join(
                f"{h}m={totals.get('horizons_usable_events', {}).get(str(h), {}).get('schedule_anchored_usable_events')}"
                for h in HORIZONS_MIN
            )
        )
    ext = report.get("external_data_presence", {})
    lines.append(
        "local external data present: xroad={} weather_jma={}".format(
            ext.get("xroad", {}).get("local_data_present"),
            ext.get("weather_jma", {}).get("local_data_present"),
        )
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rt-db", default=DEFAULT_RT_DB, help="read-only RT DuckDB path")
    parser.add_argument(
        "--static-db", default=DEFAULT_STATIC_DB, help="read-only static DuckDB path"
    )
    parser.add_argument(
        "--raw-rt-dir", default=DEFAULT_RAW_RT_DIR, help="raw GTFS-RT archive directory"
    )
    parser.add_argument(
        "--out-json", default=DEFAULT_OUT_JSON, help="JSON output path (default: %(default)s)"
    )
    parser.add_argument(
        "--no-write", action="store_true", help="print summary only; do not write JSON"
    )
    args = parser.parse_args(argv)

    root = Path.cwd()
    report = build_audit(Path(args.rt_db), Path(args.static_db), Path(args.raw_rt_dir), root)
    if not args.no_write:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"wrote {out_path}")
    print(format_summary(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
