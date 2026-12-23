"""Deterministic tools over the Aichi GTFS-JP DuckDB views.

Each tool is a small, auditable SQL query. The CLI/agent/MCP server call the same
functions so benchmark answers and chat answers come from identical code paths.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import duckdb

from .. import config
from .planner import plan_journey as _plan_journey

JST = ZoneInfo("Asia/Tokyo")

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "list_feeds",
        "description": (
            "List available Aichi GTFS-JP feeds (feed_key, publisher, licence, dates, versions). "
            "Call this first to find the feed_key for a municipality or bus service."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "search_stops",
        "description": (
            "Search bus stops by Japanese/English name substring or exact stop_id. "
            "Returns stop_id, stop_name, coordinates and feed_key."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Stop name or stop_id to search"},
                "feed_key": {"type": "string", "description": "Optional feed filter"},
                "limit": {"type": "integer", "default": 10},
            },
            "required": ["query"],
        },
    },
    {
        "name": "list_routes",
        "description": "List routes in one feed with route names, type and trip counts.",
        "input_schema": {
            "type": "object",
            "properties": {
                "feed_key": {"type": "string"},
                "query": {"type": "string", "description": "Optional route name filter"},
            },
            "required": ["feed_key"],
        },
    },
    {
        "name": "departures_at_stop",
        "description": (
            "List scheduled departures from a stop on a service date at or after a time "
            "(GTFS times such as 25:10:00 are supported; default date is today in JST)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "feed_key": {"type": "string"},
                "stop_id": {"type": "string"},
                "service_date": {"type": "string", "description": "YYYY-MM-DD"},
                "after_time": {"type": "string", "description": "HH:MM or HH:MM:SS"},
                "limit": {"type": "integer", "default": 10},
            },
            "required": ["feed_key", "stop_id"],
        },
    },
    {
        "name": "find_trips",
        "description": (
            "Find scheduled trips from one stop to another on a service date, including "
            "departure/arrival times and travel minutes."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "feed_key": {"type": "string"},
                "from_stop_id": {"type": "string"},
                "to_stop_id": {"type": "string"},
                "service_date": {"type": "string", "description": "YYYY-MM-DD"},
                "after_time": {"type": "string", "description": "HH:MM or HH:MM:SS"},
                "limit": {"type": "integer", "default": 10},
            },
            "required": ["feed_key", "from_stop_id", "to_stop_id"],
        },
    },
    {
        "name": "trip_stops",
        "description": "List the ordered stop times of a specific trip_id.",
        "input_schema": {
            "type": "object",
            "properties": {
                "feed_key": {"type": "string"},
                "trip_id": {"type": "string"},
            },
            "required": ["feed_key", "trip_id"],
        },
    },
    {
        "name": "feed_diff",
        "description": (
            "Compare two stored versions of a feed: stops added/removed/renamed, and row "
            "counts for routes, trips and stop_times."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "feed_key": {"type": "string"},
                "version_a": {"type": "string", "description": "Older version hash (sha12)"},
                "version_b": {"type": "string", "description": "Newer version hash (sha12)"},
            },
            "required": ["feed_key", "version_a", "version_b"],
        },
    },
    {
        "name": "query_sql",
        "description": (
            "Run a read-only SELECT/WITH SQL query against the DuckDB views "
            "(stops_typed, routes_typed, stop_times_typed, trips_current, "
            "service_active_dates, feed_versions, feeds, rt_* tables). "
            "Results are capped at 200 rows. Use for questions the other tools cannot answer."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"sql": {"type": "string", "description": "Single SELECT query"}},
            "required": ["sql"],
        },
    },
    {
        "name": "plan_journey",
        "description": (
            "Plan time-dependent multi-leg journeys from an exact origin stop to an exact "
            "destination stop on a service date (static timetable, no real-time disruptions). "
            "Use search_stops first to resolve canonical feed_key/stop_id. Supports same-stop "
            "and nearby walking transfers (default 400 m), max 2 transfers, and GTFS times "
            ">= 24:00:00. Returns itineraries with transit/walk legs sorted by arrival."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "from_feed_key": {"type": "string"},
                "from_stop_id": {"type": "string"},
                "to_feed_key": {"type": "string"},
                "to_stop_id": {"type": "string"},
                "service_date": {"type": "string", "description": "YYYY-MM-DD"},
                "depart_after": {"type": "string", "description": "HH:MM or HH:MM:SS"},
                "max_transfers": {"type": "integer", "default": 2},
                "max_walk_m": {"type": "number", "default": 400.0},
                "max_results": {"type": "integer", "default": 3},
            },
            "required": [
                "from_feed_key",
                "from_stop_id",
                "to_feed_key",
                "to_stop_id",
                "service_date",
            ],
        },
    },
]

_TIME_RE = re.compile(r"^(\d{1,2}):([0-5]\d)(?::([0-5]\d))?$")
_FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|copy|attach|detach|pragma|install|"
    r"load|export|import|call|set|reset|vacuum|checkpoint|read_csv|read_csv_auto|read_parquet|"
    r"read_json|read_json_auto|read_ndjson|parquet_scan|csv_scan|glob|httpfs|sqlite_scan|"
    r"postgres_scan|mysql_scan|iceberg_scan|delta_scan)\b",
    re.IGNORECASE,
)


@contextmanager
def _connection(db_path: Path | str | None) -> Iterator[duckdb.DuckDBPyConnection]:
    path = Path(db_path) if db_path is not None else config.DB_PATH
    if not path.exists():
        raise FileNotFoundError(f"DuckDB database not found: {path}. Run `aichi-transit ingest`.")
    con = duckdb.connect(path.as_posix(), read_only=True)
    try:
        # Archived GTFS-RT lives in a separate DuckDB. Attach it read-only as rt_db so
        # query_sql can join RT observations to static schedule views.
        rt_path = Path(config.RT_DB_PATH)
        if rt_path.exists() and rt_path.resolve() != path.resolve():
            escaped = rt_path.resolve().as_posix().replace("'", "''")
            con.execute(f"ATTACH '{escaped}' AS rt_db (READ_ONLY)")
        yield con
    finally:
        con.close()


def _jsonable(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _rows(con: duckdb.DuckDBPyConnection, sql: str, params: list[Any]) -> list[dict[str, Any]]:
    cur = con.execute(sql, params)
    columns = [d[0] for d in cur.description] if cur.description else []
    return [dict(zip(columns, row, strict=True)) for row in cur.fetchall()]


def _table_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    row = con.execute(
        "SELECT count(*) FROM duckdb_tables() WHERE table_name = ?", [name]
    ).fetchone()
    return bool(row and row[0])


def _relation_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    row = con.execute(
        "SELECT (SELECT count(*) FROM duckdb_tables() WHERE table_name = ?) + "
        "(SELECT count(*) FROM duckdb_views() WHERE view_name = ? AND NOT internal)",
        [name, name],
    ).fetchone()
    return bool(row and row[0])


def _clamp_limit(limit: Any, default: int = 10, maximum: int = 50) -> int:
    try:
        value = int(limit)
    except (TypeError, ValueError):
        value = default
    return max(1, min(maximum, value))


def _norm_feed_text(value: Any) -> str:
    return unicodedata.normalize("NFKC", str(value)).strip().casefold()


def _feed_catalog(
    con: duckdb.DuckDBPyConnection,
) -> tuple[dict[str, tuple[str | None, str | None]], dict[str, set[str]]]:
    """Return ({canonical feed_key: (organization_name, feed_name)}, label -> keys).

    Labels are NFKC-normalized, trimmed and casefolded. When the feeds table is absent
    (or partial), canonical keys from stops_current / trips_current are still accepted.
    """
    labels: dict[str, tuple[str | None, str | None]] = {}
    by_label: dict[str, set[str]] = {}
    if _relation_exists(con, "feeds"):
        for row in _rows(con, "SELECT feed_key, organization_name, feed_name FROM feeds", []):
            key = row["feed_key"]
            if not key:
                continue
            labels[key] = (row["organization_name"], row["feed_name"])
            for value in (row["organization_name"], row["feed_name"]):
                if value:
                    by_label.setdefault(_norm_feed_text(value), set()).add(key)
    for table in ("stops_current", "trips_current"):
        if _relation_exists(con, table):
            for row in _rows(con, f"SELECT DISTINCT feed_key FROM {table}", []):
                key = row["feed_key"]
                if key:
                    labels.setdefault(key, (None, None))
    return labels, by_label


def _describe_feed(key: str, labels: dict[str, tuple[str | None, str | None]]) -> str:
    org, name = labels.get(key, (None, None))
    if org or name:
        return f"{key} [{org or '?'} / {name or '?'}]"
    return key


def _resolve_feed_key(con: duckdb.DuckDBPyConnection, feed_key: str | None) -> str | None:
    """Resolve a canonical feed_key or an exact publisher / service name.

    Accepts canonical feed_key (exact), or exact normalized organization_name / feed_name
    (NFKC + strip + casefold). A unique match returns the canonical feed_key; an ambiguous
    name raises ValueError listing candidates. Unknown canonical-looking keys (containing
    ``__``) pass through so filters keep returning empty results; other unknown names raise
    ValueError with known feed candidates. Empty/None values pass through unchanged.
    """
    if feed_key is None:
        return None
    text = str(feed_key).strip()
    if not text:
        return text
    labels, by_label = _feed_catalog(con)
    if not labels:
        return text
    if text in labels:
        return text
    matched = by_label.get(_norm_feed_text(text))
    if matched:
        if len(matched) == 1:
            return next(iter(matched))
        described = ", ".join(_describe_feed(key, labels) for key in sorted(matched)[:5])
        raise ValueError(
            f"ambiguous feed {feed_key!r} matches {len(matched)} feeds: {described}; "
            "pass a canonical feed_key"
        )
    if "__" in text:
        return text
    described = ", ".join(_describe_feed(key, labels) for key in sorted(labels)[:5])
    raise ValueError(
        f"unknown feed {feed_key!r}; known feeds (feed_key [publisher / service]): {described}"
    )


def _norm_date(service_date: str | None) -> date:
    if not service_date:
        return datetime.now(JST).date()
    try:
        return date.fromisoformat(str(service_date))
    except ValueError as exc:
        raise ValueError("service_date must be YYYY-MM-DD") from exc


def parse_gtfs_time(text: str) -> int:
    match = _TIME_RE.match(str(text).strip())
    if not match:
        raise ValueError(
            f"time must be HH:MM or HH:MM:SS (GTFS times like 25:10 allowed): {text!r}"
        )
    return int(match.group(1)) * 3600 + int(match.group(2)) * 60 + int(match.group(3) or 0)


def format_gtfs_time(seconds: int | None) -> str | None:
    if seconds is None:
        return None
    hours, rem = divmod(int(seconds), 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def list_feeds(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with _connection(db_path) as con:
        if not _table_exists(con, "feeds"):
            rows = _rows(con, "SELECT DISTINCT feed_key FROM stops_current ORDER BY 1", [])
            return [
                {
                    "feed_key": r["feed_key"],
                    "organization_name": None,
                    "feed_name": None,
                    "feed_license": None,
                    "has_rt": None,
                    "versions": [],
                }
                for r in rows
            ]
        rows = _rows(
            con,
            """
            SELECT feed_key, organization_name, feed_name, feed_license, feed_license_url,
                   feed_memo, has_rt, last_updated_at, latest_start_date,
                   latest_end_date, discontinued
            FROM feeds ORDER BY feed_key
            """,
            [],
        )
        versions: dict[str, list[dict[str, str]]] = {}
        if _table_exists(con, "feed_versions"):
            for v in _rows(
                con,
                "SELECT feed_key, version, rid FROM feed_versions ORDER BY feed_key, version, rid",
                [],
            ):
                versions.setdefault(v["feed_key"], []).append(
                    {"version": v["version"], "rid": v["rid"]}
                )
        for row in rows:
            row["versions"] = versions.get(row["feed_key"], [])
        return rows


def search_stops(
    query: str,
    feed_key: str | None = None,
    limit: int = 10,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    q = str(query).strip()
    if not q:
        raise ValueError("query must not be empty")
    with _connection(db_path) as con:
        resolved = _resolve_feed_key(con, feed_key)
        where = "(stop_name ILIKE '%' || ? || '%' OR lower(stop_id) = lower(?))"
        params: list[Any] = [q, q]
        if resolved:
            where += " AND feed_key = ?"
            params.append(resolved)
        params.extend([q, q, _clamp_limit(limit)])
        sql = f"""
            SELECT feed_key, stop_id, stop_name, lat AS stop_lat, lon AS stop_lon
            FROM stops_typed
            WHERE {where}
            ORDER BY CASE WHEN stop_name = ? THEN 0
                          WHEN lower(stop_id) = lower(?) THEN 1 ELSE 2 END,
                     length(stop_name), feed_key, stop_id
            LIMIT ?
        """
        return _rows(con, sql, params)


def list_routes(
    feed_key: str,
    query: str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    with _connection(db_path) as con:
        resolved = _resolve_feed_key(con, feed_key)
        where = "r.feed_key = ?"
        params: list[Any] = [resolved]
        if query:
            where += (
                " AND (COALESCE(r.route_short_name, '') ILIKE '%' || ? || '%'"
                " OR COALESCE(r.route_long_name, '') ILIKE '%' || ? || '%')"
            )
            params.extend([query, query])
        sql = f"""
            SELECT r.feed_key, r.route_id, r.route_short_name, r.route_long_name,
                   r.route_type_id AS route_type,
                   (SELECT count(*) FROM trips_current tc
                    WHERE tc.feed_key = r.feed_key AND tc.route_id = r.route_id) AS trip_count
            FROM routes_typed r
            WHERE {where}
            ORDER BY r.route_id
        """
        return _rows(con, sql, params)


_ACTIVE_CTE = """
WITH active AS (
    SELECT DISTINCT service_id
    FROM service_active_dates
    WHERE feed_key = ? AND service_date = ?
)
"""


def departures_at_stop(
    feed_key: str,
    stop_id: str,
    service_date: str | None = None,
    after_time: str = "00:00",
    limit: int = 10,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    day = _norm_date(service_date)
    after_sec = parse_gtfs_time(after_time) if after_time else 0
    sql = (
        _ACTIVE_CTE
        + """
        SELECT st.trip_id, t.route_id, r.route_short_name, r.route_long_name,
               t.trip_headsign,
               COALESCE(st.departure_sec, st.arrival_sec) AS dep_sec,
               st.stop_sequence, s.stop_name
        FROM stop_times_typed st
        JOIN trips_current t ON t.feed_key = st.feed_key AND t.trip_id = st.trip_id
        JOIN active a ON a.service_id = t.service_id
        LEFT JOIN routes_current r ON r.feed_key = t.feed_key AND r.route_id = t.route_id
        LEFT JOIN stops_current s ON s.feed_key = st.feed_key AND s.stop_id = st.stop_id
        WHERE st.feed_key = ? AND st.stop_id = ?
          AND COALESCE(st.departure_sec, st.arrival_sec) >= ?
        ORDER BY dep_sec, st.trip_id
        LIMIT ?
        """
    )
    with _connection(db_path) as con:
        resolved = _resolve_feed_key(con, feed_key)
        params: list[Any] = [
            resolved,
            day,
            resolved,
            stop_id,
            after_sec,
            _clamp_limit(limit),
        ]
        rows = _rows(con, sql, params)
    departures = [
        {
            "trip_id": row["trip_id"],
            "route_id": row["route_id"],
            "route_short_name": row["route_short_name"],
            "route_long_name": row["route_long_name"],
            "trip_headsign": row["trip_headsign"],
            "departure_time": format_gtfs_time(row["dep_sec"]),
            "departure_sec": row["dep_sec"],
            "stop_sequence": row["stop_sequence"],
            "stop_id": stop_id,
            "stop_name": row["stop_name"],
        }
        for row in rows
    ]
    return {
        "feed_key": resolved,
        "stop_id": stop_id,
        "service_date": day.isoformat(),
        "after_time": format_gtfs_time(after_sec),
        "departures": departures,
    }


def find_trips(
    feed_key: str,
    from_stop_id: str,
    to_stop_id: str,
    service_date: str | None = None,
    after_time: str = "00:00",
    limit: int = 10,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    day = _norm_date(service_date)
    after_sec = parse_gtfs_time(after_time) if after_time else 0
    sql = (
        _ACTIVE_CTE
        + """
        , dep AS (
            SELECT st.trip_id, st.stop_sequence AS from_seq,
                   COALESCE(st.departure_sec, st.arrival_sec) AS from_sec
            FROM stop_times_typed st
            WHERE st.feed_key = ? AND st.stop_id = ?
        )
        , arr AS (
            SELECT st.trip_id, st.stop_sequence AS to_seq,
                   COALESCE(st.arrival_sec, st.departure_sec) AS to_sec
            FROM stop_times_typed st
            WHERE st.feed_key = ? AND st.stop_id = ?
        )
        SELECT t.trip_id, t.route_id, r.route_short_name, r.route_long_name,
               t.trip_headsign, dep.from_sec, arr.to_sec,
               fn.stop_name AS from_stop_name, tn.stop_name AS to_stop_name
        FROM dep
        JOIN arr ON arr.trip_id = dep.trip_id
                AND TRY_CAST(arr.to_seq AS BIGINT) > TRY_CAST(dep.from_seq AS BIGINT)
        JOIN trips_current t ON t.feed_key = ? AND t.trip_id = dep.trip_id
        JOIN active a ON a.service_id = t.service_id
        LEFT JOIN routes_current r ON r.feed_key = t.feed_key AND r.route_id = t.route_id
        LEFT JOIN stops_current fn ON fn.feed_key = t.feed_key AND fn.stop_id = ?
        LEFT JOIN stops_current tn ON tn.feed_key = t.feed_key AND tn.stop_id = ?
        WHERE dep.from_sec >= ?
        ORDER BY dep.from_sec, t.trip_id
        LIMIT ?
        """
    )
    with _connection(db_path) as con:
        resolved = _resolve_feed_key(con, feed_key)
        params: list[Any] = [
            resolved,
            day,
            resolved,
            from_stop_id,
            resolved,
            to_stop_id,
            resolved,
            from_stop_id,
            to_stop_id,
            after_sec,
            _clamp_limit(limit),
        ]
        rows = _rows(con, sql, params)
    trips = [
        {
            "trip_id": row["trip_id"],
            "route_id": row["route_id"],
            "route_short_name": row["route_short_name"],
            "route_long_name": row["route_long_name"],
            "trip_headsign": row["trip_headsign"],
            "from_stop_id": from_stop_id,
            "from_stop_name": row["from_stop_name"],
            "departure_time": format_gtfs_time(row["from_sec"]),
            "to_stop_id": to_stop_id,
            "to_stop_name": row["to_stop_name"],
            "arrival_time": format_gtfs_time(row["to_sec"]),
            "travel_minutes": round((row["to_sec"] - row["from_sec"]) / 60, 1),
        }
        for row in rows
    ]
    return {
        "feed_key": resolved,
        "service_date": day.isoformat(),
        "after_time": format_gtfs_time(after_sec),
        "trips": trips,
    }


def trip_stops(
    feed_key: str,
    trip_id: str,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    sql = """
        SELECT t.trip_id, t.route_id, t.trip_headsign, t.service_id,
               st.stop_sequence, st.stop_id, s.stop_name,
               st.arrival_time, st.departure_time,
               st.arrival_sec, st.departure_sec
        FROM trips_current t
        JOIN stop_times_typed st ON st.feed_key = t.feed_key AND st.trip_id = t.trip_id
        LEFT JOIN stops_current s ON s.feed_key = t.feed_key AND s.stop_id = st.stop_id
        WHERE t.feed_key = ? AND t.trip_id = ?
        ORDER BY TRY_CAST(st.stop_sequence AS BIGINT), st.stop_sequence
    """
    with _connection(db_path) as con:
        resolved = _resolve_feed_key(con, feed_key)
        rows = _rows(con, sql, [resolved, trip_id])
    if not rows:
        raise ValueError(f"unknown trip_id {trip_id!r} for feed {resolved!r}")
    first = rows[0]
    return {
        "feed_key": resolved,
        "trip_id": first["trip_id"],
        "route_id": first["route_id"],
        "trip_headsign": first["trip_headsign"],
        "service_id": first["service_id"],
        "stops": [
            {
                "stop_sequence": row["stop_sequence"],
                "stop_id": row["stop_id"],
                "stop_name": row["stop_name"],
                "arrival_time": row["arrival_time"],
                "departure_time": row["departure_time"],
                "arrival_sec": row["arrival_sec"],
                "departure_sec": row["departure_sec"],
            }
            for row in rows
        ],
    }


def feed_diff(
    feed_key: str,
    version_a: str,
    version_b: str,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    with _connection(db_path) as con:
        resolved = _resolve_feed_key(con, feed_key)
        available = [
            r["version"]
            for r in _rows(
                con,
                "SELECT DISTINCT version FROM stops WHERE feed_key = ? ORDER BY 1",
                [resolved],
            )
        ]
        for version in (version_a, version_b):
            if version not in available:
                raise ValueError(
                    f"unknown version {version!r} for {resolved!r}; available: {available}"
                )
        counts: dict[str, dict[str, int]] = {}
        for table in ("stops", "routes", "trips", "stop_times"):
            per_version: dict[str, int] = {}
            for version in (version_a, version_b):
                per_version[version] = con.execute(
                    f"SELECT count(*) FROM {table} WHERE feed_key = ? AND version = ?",
                    [resolved, version],
                ).fetchone()[0]
            counts[table] = per_version

        def _stop_names(version: str) -> dict[str, str]:
            return {
                r["stop_id"]: r["stop_name"]
                for r in _rows(
                    con,
                    "SELECT stop_id, stop_name FROM stops WHERE feed_key = ? AND version = ?",
                    [resolved, version],
                )
            }

        names_a = _stop_names(version_a)
        names_b = _stop_names(version_b)
    added = sorted(set(names_b) - set(names_a))
    removed = sorted(set(names_a) - set(names_b))
    renamed = [
        {"stop_id": sid, "name_a": names_a[sid], "name_b": names_b[sid]}
        for sid in sorted(set(names_a) & set(names_b))
        if names_a[sid] != names_b[sid]
    ]
    cap = 50
    return {
        "feed_key": resolved,
        "version_a": version_a,
        "version_b": version_b,
        "counts": {
            table: {"a": counts[table][version_a], "b": counts[table][version_b]}
            for table in counts
        },
        "stops": {
            "added_count": len(added),
            "removed_count": len(removed),
            "renamed_count": len(renamed),
            "added": added[:cap],
            "removed": removed[:cap],
            "renamed": renamed[:cap],
            "truncated": max(len(added), len(removed), len(renamed)) > cap,
        },
    }


def query_sql(
    sql: str,
    db_path: Path | str | None = None,
    max_rows: int = 200,
) -> dict[str, Any]:
    statement = str(sql).strip()
    if statement.endswith(";"):
        statement = statement[:-1].strip()
    if not statement:
        raise ValueError("sql must not be empty")
    if ";" in statement:
        raise ValueError("only a single SQL statement is allowed")
    if not re.match(r"^(select|with|describe|show)\b", statement, re.IGNORECASE):
        raise ValueError("only read-only SELECT/WITH/DESCRIBE/SHOW queries are allowed")
    if _FORBIDDEN_SQL.search(statement):
        raise ValueError("query uses a forbidden keyword or file/network function")
    with _connection(db_path) as con:
        cur = con.execute(statement)
        columns = [d[0] for d in cur.description] if cur.description else []
        fetched = cur.fetchmany(max_rows + 1)
    truncated = len(fetched) > max_rows
    rows = fetched[:max_rows]
    return {
        "columns": columns,
        "rows": [dict(zip(columns, row, strict=True)) for row in rows],
        "row_count": len(rows),
        "truncated": truncated,
    }


def plan_journey(
    from_feed_key: str,
    from_stop_id: str,
    to_feed_key: str,
    to_stop_id: str,
    service_date: str,
    depart_after: str = "00:00",
    max_transfers: int = 2,
    max_walk_m: float = 400.0,
    max_results: int = 3,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Resolve feed names to canonical keys, then run the multi-leg static planner."""
    with _connection(db_path) as con:
        resolved_from = _resolve_feed_key(con, from_feed_key)
        resolved_to = _resolve_feed_key(con, to_feed_key)
    if not resolved_from or not resolved_to:
        raise ValueError("from_feed_key and to_feed_key must not be empty")
    return _plan_journey(
        db_path=Path(db_path) if db_path is not None else config.DB_PATH,
        from_feed_key=resolved_from,
        from_stop_id=from_stop_id,
        to_feed_key=resolved_to,
        to_stop_id=to_stop_id,
        service_date=service_date,
        depart_after=depart_after,
        max_transfers=max_transfers,
        max_walk_m=max_walk_m,
        max_results=max_results,
    )


_FUNCTIONS = {
    "list_feeds": list_feeds,
    "search_stops": search_stops,
    "list_routes": list_routes,
    "departures_at_stop": departures_at_stop,
    "find_trips": find_trips,
    "trip_stops": trip_stops,
    "feed_diff": feed_diff,
    "query_sql": query_sql,
    "plan_journey": plan_journey,
}


def dispatch(
    name: str,
    arguments: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
) -> Any:
    if name not in _FUNCTIONS:
        raise ValueError(f"unknown tool: {name}")
    args = dict(arguments or {})
    args.pop("db_path", None)
    fn = _FUNCTIONS[name]
    if name == "list_feeds":
        return fn(db_path=db_path)
    return fn(db_path=db_path, **args)


def execute_tool(
    name: str,
    arguments: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
) -> tuple[str, bool]:
    """Run a tool, returning (JSON text, is_error). Never raises."""
    try:
        result = dispatch(name, arguments, db_path)
        return json.dumps(_jsonable(result), ensure_ascii=False), False
    except Exception as exc:  # noqa: BLE001 - tool boundary must return errors to the model
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), True
