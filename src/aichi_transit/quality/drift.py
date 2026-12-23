"""Read-only data-drift reports for the static GTFS-JP and GTFS-RT DuckDBs.

Reports are plain JSON-serialisable dicts so they can be written to disk, diffed
between runs, or attached to benchmark/anomaly evaluations. Missing database files
raise ``FileNotFoundError``; missing tables, views or columns inside an existing
database degrade to zeros and notes instead of crashing.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb

from .. import config

STATIC_TABLES = (
    "stops_current",
    "routes_current",
    "trips_current",
    "stop_times_current",
    "service_active_dates",
)
RT_TABLES = (
    "rt_trip_updates",
    "rt_stop_time_updates",
    "rt_vehicle_positions",
    "rt_alerts",
)
RT_STOP_TIME_UPDATE_FIELDS = (
    "arrival_delay",
    "departure_delay",
    "arrival_time",
    "departure_time",
    "stop_id",
    "route_id",
    "start_date",
    "arrival_uncertainty",
    "departure_uncertainty",
)
RT_TRIP_UPDATE_FIELDS = ("delay", "start_date", "route_id")
DEFAULT_STALE_AFTER_HOURS = 24.0


def _as_utc(value: Any) -> datetime | None:
    """Coerce a datetime/date/ISO string to an aware UTC datetime when possible."""
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    else:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _iso(value: Any) -> str | None:
    """Serialise a timestamp as ISO-8601 UTC, leaving already-string values intact."""
    dt = _as_utc(value)
    if dt is not None:
        return dt.isoformat()
    if value is None:
        return None
    return str(value)


def _relation_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    row = con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name = ?",
        [name],
    ).fetchone()
    return bool(row and row[0])


def _columns(con: duckdb.DuckDBPyConnection, name: str) -> set[str]:
    rows = con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name = ?",
        [name],
    ).fetchall()
    return {str(row[0]) for row in rows}


def _count_rows(con: duckdb.DuckDBPyConnection, table: str, notes: list[str]) -> int:
    if not _relation_exists(con, table):
        notes.append(f"{table} not found")
        return 0
    try:
        row = con.execute(f"SELECT count(*) FROM {table}").fetchone()
    except duckdb.Error as exc:
        notes.append(f"{table}: query failed: {exc}")
        return 0
    return int(row[0]) if row else 0


def static_drift_report(db_path: Path | str = config.DB_PATH) -> dict[str, Any]:
    """Summarise the static GTFS-JP database: current row counts and feed versions.

    ``current_versions`` keeps the newest ``downloaded_at`` row with
    ``rid='current'`` per ``feed_key``. ``feeds_count`` comes from the ``feeds``
    catalog table when present, otherwise from the loaded current feeds.
    """
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Static DuckDB not found: {path}. Run `aichi-transit ingest` first."
        )
    notes: list[str] = []
    con = duckdb.connect(path.as_posix(), read_only=True)
    try:
        table_row_counts = {table: _count_rows(con, table, notes) for table in STATIC_TABLES}

        feed_version_count = 0
        current_versions: dict[str, dict[str, Any]] = {}
        if _relation_exists(con, "feed_versions"):
            version_rows: list[tuple[Any, ...]] = []
            try:
                row = con.execute("SELECT count(*) FROM feed_versions").fetchone()
                feed_version_count = int(row[0]) if row else 0
                version_rows = con.execute(
                    """
                    SELECT feed_key, version, sha256, downloaded_at
                    FROM feed_versions
                    WHERE rid = 'current'
                    QUALIFY row_number() OVER (
                        PARTITION BY feed_key
                        ORDER BY downloaded_at DESC NULLS LAST, version DESC
                    ) = 1
                    ORDER BY feed_key
                    """
                ).fetchall()
            except duckdb.Error as exc:
                notes.append(f"feed_versions: query failed: {exc}")
            for feed_key, version, sha256, downloaded_at in version_rows:
                current_versions[str(feed_key)] = {
                    "version": version,
                    "sha256": sha256,
                    "downloaded_at": _iso(downloaded_at),
                }
        else:
            notes.append("feed_versions not found")

        if _relation_exists(con, "feeds"):
            try:
                row = con.execute("SELECT count(*) FROM feeds").fetchone()
                feeds_count = int(row[0]) if row else 0
            except duckdb.Error as exc:
                notes.append(f"feeds: query failed: {exc}")
                feeds_count = len(current_versions)
        else:
            feeds_count = len(current_versions)
            if not current_versions and _relation_exists(con, "stops_current"):
                try:
                    row = con.execute(
                        "SELECT count(DISTINCT feed_key) FROM stops_current"
                    ).fetchone()
                    feeds_count = int(row[0]) if row else 0
                except duckdb.Error as exc:
                    notes.append(f"stops_current feed count failed: {exc}")
            notes.append("feeds not found; feeds_count derived from loaded feeds")
    finally:
        con.close()

    return {
        "feeds_count": feeds_count,
        "stops_current_count": table_row_counts["stops_current"],
        "table_row_counts": table_row_counts,
        "feed_version_count": feed_version_count,
        "current_versions": current_versions,
        "notes": list(dict.fromkeys(notes)),
    }


def _rt_table_stats(con: duckdb.DuckDBPyConnection, table: str, notes: list[str]) -> dict[str, Any]:
    """Row count, capture-time bounds and per-feed stats for one RT table."""
    empty: dict[str, Any] = {"row_count": 0, "first": None, "last": None, "by_feed": {}}
    if not _relation_exists(con, table):
        notes.append(f"{table} not found")
        return empty
    cols = _columns(con, table)
    has_feed = "feed_key" in cols
    has_captured = "captured_at" in cols
    if not has_captured:
        notes.append(f"{table} missing captured_at column")
    first_expr = "min(captured_at)" if has_captured else "NULL"
    last_expr = "max(captured_at)" if has_captured else "NULL"
    try:
        if has_feed:
            rows = con.execute(
                f"SELECT COALESCE(feed_key, '<null>') AS feed_key, count(*) AS n, "
                f"{first_expr} AS first_at, {last_expr} AS last_at "
                f"FROM {table} GROUP BY 1 ORDER BY 1"
            ).fetchall()
            by_feed: dict[str, dict[str, Any]] = {}
            firsts: list[datetime] = []
            lasts: list[datetime] = []
            total = 0
            for feed_key, n, first_at, last_at in rows:
                n_int = int(n)
                total += n_int
                first_dt = _as_utc(first_at)
                last_dt = _as_utc(last_at)
                if first_dt is not None:
                    firsts.append(first_dt)
                if last_dt is not None:
                    lasts.append(last_dt)
                by_feed[str(feed_key)] = {"rows": n_int, "first": first_dt, "last": last_dt}
        else:
            notes.append(f"{table} missing feed_key column")
            row = con.execute(
                f"SELECT count(*) AS n, {first_expr} AS first_at, {last_expr} AS last_at "
                f"FROM {table}"
            ).fetchone()
            total = int(row[0]) if row else 0
            first_dt = _as_utc(row[1]) if row else None
            last_dt = _as_utc(row[2]) if row else None
            firsts = [first_dt] if first_dt is not None else []
            lasts = [last_dt] if last_dt is not None else []
            by_feed = {}
    except duckdb.Error as exc:
        notes.append(f"{table}: query failed: {exc}")
        return empty
    if total == 0:
        notes.append(f"{table} has no rows")
    return {
        "row_count": total,
        "first": min(firsts) if firsts else None,
        "last": max(lasts) if lasts else None,
        "by_feed": by_feed,
    }


def _field_coverage(
    con: duckdb.DuckDBPyConnection,
    table: str,
    fields: tuple[str, ...],
    notes: list[str],
) -> dict[str, Any]:
    """Non-null count and fraction per field, using a single scan per table."""
    zero_fields = {field: {"non_null": 0, "fraction": 0.0} for field in fields}
    if not _relation_exists(con, table):
        return {"row_count": 0, "fields": zero_fields}
    cols = _columns(con, table)
    exprs: list[str] = []
    for field in fields:
        if field in cols:
            exprs.append(f"count({field}) AS {field}")
        else:
            notes.append(f"{table} missing column {field}")
            exprs.append(f"0::BIGINT AS {field}")
    try:
        row = con.execute(f"SELECT count(*) AS total, {', '.join(exprs)} FROM {table}").fetchone()
    except duckdb.Error as exc:
        notes.append(f"{table} coverage query failed: {exc}")
        return {"row_count": 0, "fields": zero_fields}
    total = int(row[0]) if row else 0
    out_fields: dict[str, dict[str, Any]] = {}
    for index, field in enumerate(fields, start=1):
        non_null = int(row[index] or 0) if row else 0
        out_fields[field] = {
            "non_null": non_null,
            "fraction": (non_null / total) if total else 0.0,
        }
    return {"row_count": total, "fields": out_fields}


def _per_feed_missing_warnings(con: duckdb.DuckDBPyConnection, notes: list[str]) -> list[str]:
    """Warn when a feed has zero non-null stop_id or route_id in stop-time updates."""
    table = "rt_stop_time_updates"
    if not _relation_exists(con, table):
        return []
    cols = _columns(con, table)
    tracked = [field for field in ("stop_id", "route_id") if field in cols]
    if "feed_key" not in cols or not tracked:
        return []
    select = ", ".join(f"count({field}) AS {field}" for field in tracked)
    try:
        rows = con.execute(
            f"SELECT COALESCE(feed_key, '<null>') AS feed_key, count(*) AS n, {select} "
            f"FROM {table} GROUP BY 1 ORDER BY 1"
        ).fetchall()
    except duckdb.Error as exc:
        notes.append(f"{table} per-feed coverage query failed: {exc}")
        return []
    warnings: list[str] = []
    for row in rows:
        feed_key = str(row[0])
        total = int(row[1])
        for index, field in enumerate(tracked, start=2):
            if int(row[index] or 0) == 0:
                warnings.append(f"feed {feed_key}: {table}.{field} missing for all {total} rows")
    return warnings


def rt_drift_report(
    rt_db_path: Path | str = config.RT_DB_PATH,
    *,
    now: datetime | str | None = None,
    stale_after_hours: float = DEFAULT_STALE_AFTER_HOURS,
) -> dict[str, Any]:
    """Summarise archived GTFS-RT tables, field coverage, and drift warnings.

    Warnings cover zero-coverage monitored fields, feeds that never populate
    stop_id/route_id in stop-time updates, and archives with no recent captures
    (relative to ``now`` or the current UTC time).
    """
    path = Path(rt_db_path)
    if not path.exists():
        raise FileNotFoundError(
            f"RT DuckDB not found: {path}. Run `aichi-transit collect-rt` and "
            "`aichi-transit extract-rt` first."
        )
    notes: list[str] = []
    warnings: list[str] = []
    con = duckdb.connect(path.as_posix(), read_only=True)
    try:
        table_stats = {table: _rt_table_stats(con, table, notes) for table in RT_TABLES}
        coverage = {
            "rt_stop_time_updates": _field_coverage(
                con, "rt_stop_time_updates", RT_STOP_TIME_UPDATE_FIELDS, notes
            ),
            "rt_trip_updates": _field_coverage(
                con, "rt_trip_updates", RT_TRIP_UPDATE_FIELDS, notes
            ),
        }
        warnings.extend(_per_feed_missing_warnings(con, notes))
    finally:
        con.close()

    table_row_counts = {table: table_stats[table]["row_count"] for table in RT_TABLES}
    firsts = [table_stats[table]["first"] for table in RT_TABLES if table_stats[table]["first"]]
    lasts = [table_stats[table]["last"] for table in RT_TABLES if table_stats[table]["last"]]
    first_iso = _iso(min(firsts)) if firsts else None
    last_iso = _iso(max(lasts)) if lasts else None

    per_feed_counts: dict[str, dict[str, Any]] = {}
    for table in RT_TABLES:
        for feed_key, info in table_stats[table]["by_feed"].items():
            entry = per_feed_counts.setdefault(
                feed_key,
                {
                    "total": 0,
                    **{name: 0 for name in RT_TABLES},
                    "last_captured_at": None,
                },
            )
            entry[table] = info["rows"]
            entry["total"] += info["rows"]
            last_dt = info["last"]
            if last_dt is not None:
                previous = _as_utc(entry["last_captured_at"])
                if previous is None or last_dt > previous:
                    entry["last_captured_at"] = _iso(last_dt)
    per_feed_counts = dict(sorted(per_feed_counts.items()))

    for table, fields in (
        ("rt_stop_time_updates", RT_STOP_TIME_UPDATE_FIELDS),
        ("rt_trip_updates", RT_TRIP_UPDATE_FIELDS),
    ):
        cov = coverage[table]
        if cov["row_count"] == 0:
            continue
        for field in fields:
            info = cov["fields"][field]
            if info["non_null"] == 0:
                warnings.append(f"{table}.{field} has zero coverage (0/{cov['row_count']} rows)")

    reference = _as_utc(now) if now is not None else datetime.now(UTC)
    if reference is None:
        reference = datetime.now(UTC)
    if last_iso is None:
        warnings.append("no recent observations: no captured_at timestamps found")
    else:
        last_dt = _as_utc(last_iso)
        if last_dt is not None and reference - last_dt > timedelta(hours=stale_after_hours):
            age_hours = (reference - last_dt).total_seconds() / 3600
            warnings.append(
                f"no recent observations: latest captured_at {last_iso} is "
                f"{age_hours:.1f}h old (threshold {stale_after_hours:g}h)"
            )

    return {
        "table_row_counts": table_row_counts,
        "captured_at": {"first": first_iso, "last": last_iso},
        "per_feed_counts": per_feed_counts,
        "coverage": coverage,
        "warnings": sorted(set(warnings)),
        "notes": list(dict.fromkeys(notes)),
    }
