"""Benchmark v1: benchmark v0 plus harder multi-step/temporal/aggregate questions.

Adds 50 mirrored JA/EN pairs (100 questions) computed by code from DuckDB:
  stop_routes_count        how many routes serve a stop (not just the unique-route case)
  stops_named_count        duplicate stop names within a feed
  trips_on_date            distinct trips active on a service date (calendar exceptions)
  longest_trip_stop_count  max stops on any active trip in a feed/date
  earliest_pair_departure  earliest scheduled departure from stop A to stop B on a date
  stop_pair_trip_count     number of trips from A to B on a date
Total v1: 114 pairs / 228 questions on the full Aichi database.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb

from .. import config
from ..agent.tools import format_gtfs_time
from .build import (
    DEFAULT_SERVICE_DATE,
    BuildResult,
    _feed_names,
    _load_feeds,
    _round_robin,
    _rows,
    _spread,
    build_benchmark,
)

DEFAULT_V1_SERVICE_DATE = "2026-12-21"

V1_PAIR_COUNTS = {
    "stop_routes_count": 10,
    "stops_named_count": 6,
    "trips_on_date": 8,
    "longest_trip_stop_count": 6,
    "earliest_pair_departure": 10,
    "stop_pair_trip_count": 10,
}


def build_benchmark_v1(
    db_path: Path | str = config.DB_PATH,
    service_date: str = DEFAULT_V1_SERVICE_DATE,
    v0_service_date: str = DEFAULT_SERVICE_DATE,
    counts: dict[str, int] | None = None,
) -> BuildResult:
    periods = dict(V1_PAIR_COUNTS)
    if counts:
        periods.update(counts)
    result = build_benchmark(db_path=db_path, service_date=v0_service_date)
    day = date.fromisoformat(service_date)
    date_iso = day.isoformat()
    con = duckdb.connect(Path(db_path).as_posix(), read_only=True)
    try:
        feeds = _load_feeds(con)
        feed_names = _feed_names(feeds)

        # 1. Number of distinct routes serving each stop.
        stop_routes = _rows(
            con,
            """
            WITH stop_routes AS (
                SELECT st.feed_key, st.stop_id, count(DISTINCT t.route_id) AS route_count
                FROM stop_times_typed st
                JOIN trips_current t
                  ON t.feed_key = st.feed_key AND t.trip_id = st.trip_id
                WHERE t.route_id IS NOT NULL
                GROUP BY 1, 2
            )
            SELECT sr.feed_key, sr.stop_id, s.stop_name, sr.route_count
            FROM stop_routes sr
            JOIN stops_current s
              ON s.feed_key = sr.feed_key AND s.stop_id = sr.stop_id
            WHERE s.stop_name IS NOT NULL AND trim(s.stop_name) <> ''
              AND sr.route_count > 0
            ORDER BY sr.feed_key, sr.stop_id
            """,
        )
        for row in _round_robin(stop_routes, periods["stop_routes_count"], offset=0):
            feed_key = row["feed_key"]
            feed_name = feed_names.get(feed_key, feed_key)
            stop_name = str(row["stop_name"]).strip()
            answer = int(row["route_count"])
            result.add_pair(
                "stop_routes_count",
                f"「{feed_name}」の「{stop_name}」停留所（stop_id: {row['stop_id']}）"
                f"に乗り入れている路線は何本ありますか？",
                f'How many routes serve the stop "{stop_name}" '
                f'(stop_id: {row["stop_id"]}) in the feed "{feed_name}"?',
                answer,
                "number",
                feed_key=feed_key,
                service_date=None,
                params={"stop_id": row["stop_id"], "route_count": answer},
            )

        # 2. Duplicate stop names within a feed (distinct stop_ids sharing a name).
        named = _rows(
            con,
            """
            SELECT feed_key, stop_name, count(DISTINCT stop_id) AS stop_count
            FROM stops_typed
            WHERE stop_name IS NOT NULL AND trim(stop_name) <> ''
            GROUP BY 1, 2
            HAVING count(DISTINCT stop_id) >= 2
            ORDER BY feed_key, stop_name
            """,
        )
        for row in _round_robin(named, periods["stops_named_count"], offset=0):
            feed_key = row["feed_key"]
            feed_name = feed_names.get(feed_key, feed_key)
            stop_name = str(row["stop_name"]).strip()
            answer = int(row["stop_count"])
            result.add_pair(
                "stops_named_count",
                f"「{feed_name}」に「{stop_name}」という名前の停留所"
                f"（stop_id の種類）は何個ありますか？",
                f'In the feed "{feed_name}", how many distinct stop_ids are named "{stop_name}"?',
                answer,
                "number",
                feed_key=feed_key,
                service_date=None,
                params={"stop_name": stop_name, "stop_count": answer},
            )

        # 3. Distinct trips active in each feed on the service date.
        trip_counts = _rows(
            con,
            """
            WITH active AS (
                SELECT DISTINCT feed_key, service_id
                FROM service_active_dates WHERE service_date = ?
            )
            SELECT t.feed_key, count(DISTINCT st.trip_id) AS trip_count
            FROM stop_times_typed st
            JOIN trips_current t
              ON t.feed_key = st.feed_key AND t.trip_id = st.trip_id
            JOIN active a
              ON a.feed_key = t.feed_key AND a.service_id = t.service_id
            GROUP BY 1 ORDER BY 1
            """,
            [day],
        )
        for row in _spread(trip_counts, periods["trips_on_date"]):
            feed_key = row["feed_key"]
            feed_name = feed_names.get(feed_key, feed_key)
            answer = int(row["trip_count"])
            result.add_pair(
                "trips_on_date",
                f"「{feed_name}」で{date_iso}に運行する便（trip_id の種類）は何本ありますか？",
                f'How many distinct trips are scheduled in the feed "{feed_name}" on {date_iso}?',
                answer,
                "number",
                feed_key=feed_key,
                service_date=date_iso,
                params={"trip_count": answer},
            )

        # 4. Longest trip (most stops) active in each feed on the service date.
        longest = _rows(
            con,
            """
            WITH active AS (
                SELECT DISTINCT feed_key, service_id
                FROM service_active_dates WHERE service_date = ?
            ),
            per_trip AS (
                SELECT st.feed_key, st.trip_id, count(*) AS stop_count
                FROM stop_times_typed st
                JOIN trips_current t
                  ON t.feed_key = st.feed_key AND t.trip_id = st.trip_id
                JOIN active a
                  ON a.feed_key = t.feed_key AND a.service_id = t.service_id
                GROUP BY 1, 2
            )
            SELECT feed_key, max(stop_count) AS longest_stop_count
            FROM per_trip GROUP BY 1 ORDER BY 1
            """,
            [day],
        )
        for row in _spread(longest, periods["longest_trip_stop_count"], offset=1):
            feed_key = row["feed_key"]
            feed_name = feed_names.get(feed_key, feed_key)
            answer = int(row["longest_stop_count"])
            result.add_pair(
                "longest_trip_stop_count",
                f"「{feed_name}」で{date_iso}に運行する便のうち、"
                f"最も多くの停留所に停まる便は何箇所に停まりますか？",
                f'In the feed "{feed_name}" on {date_iso}, what is the largest number '
                f"of stops served by any single trip?",
                answer,
                "number",
                feed_key=feed_key,
                service_date=date_iso,
                params={"longest_stop_count": answer},
            )

        # Pair candidates: first/last stop of active trips on the service date.
        pair_candidates = _rows(
            con,
            """
            WITH active AS (
                SELECT DISTINCT feed_key, service_id
                FROM service_active_dates WHERE service_date = ?
            ),
            trip_rows AS (
                SELECT st.feed_key, st.trip_id, st.stop_id,
                       COALESCE(st.departure_sec, st.arrival_sec) AS dep_sec,
                       row_number() OVER (
                           PARTITION BY st.feed_key, st.trip_id
                           ORDER BY TRY_CAST(st.stop_sequence AS BIGINT)
                       ) AS rn_first,
                       row_number() OVER (
                           PARTITION BY st.feed_key, st.trip_id
                           ORDER BY TRY_CAST(st.stop_sequence AS BIGINT) DESC
                       ) AS rn_last
                FROM stop_times_typed st
                JOIN trips_current t
                  ON t.feed_key = st.feed_key AND t.trip_id = st.trip_id
                JOIN active a
                  ON a.feed_key = t.feed_key AND a.service_id = t.service_id
            ),
            bounds AS (
                SELECT feed_key, trip_id,
                       max(CASE WHEN rn_first = 1 THEN stop_id END) AS from_stop_id,
                       max(CASE WHEN rn_last = 1 THEN stop_id END) AS to_stop_id
                FROM trip_rows GROUP BY 1, 2
            )
            SELECT b.feed_key, b.from_stop_id, b.to_stop_id,
                   fn.stop_name AS from_stop_name, tn.stop_name AS to_stop_name
            FROM bounds b
            JOIN stops_current fn
              ON fn.feed_key = b.feed_key AND fn.stop_id = b.from_stop_id
            JOIN stops_current tn
              ON tn.feed_key = b.feed_key AND tn.stop_id = b.to_stop_id
            WHERE b.from_stop_id <> b.to_stop_id
              AND fn.stop_name IS NOT NULL AND trim(fn.stop_name) <> ''
              AND tn.stop_name IS NOT NULL AND trim(tn.stop_name) <> ''
            GROUP BY 1, 2, 3, 4, 5
            ORDER BY b.feed_key, b.from_stop_id, b.to_stop_id
            """,
            [day],
        )

        pair_stats_cache: dict[tuple[str, str, str], tuple[int, int | None]] = {}

        def pair_stats(feed_key: str, from_stop: str, to_stop: str) -> tuple[int, int | None]:
            key = (feed_key, from_stop, to_stop)
            if key in pair_stats_cache:
                return pair_stats_cache[key]
            stats = _rows(
                con,
                """
                WITH active AS (
                    SELECT DISTINCT feed_key, service_id
                    FROM service_active_dates WHERE service_date = ?
                ),
                froms AS (
                    SELECT st.trip_id, TRY_CAST(st.stop_sequence AS BIGINT) AS from_seq,
                           COALESCE(st.departure_sec, st.arrival_sec) AS from_sec
                    FROM stop_times_typed st
                    JOIN trips_current t
                      ON t.feed_key = st.feed_key AND t.trip_id = st.trip_id
                    JOIN active a
                      ON a.feed_key = t.feed_key AND a.service_id = t.service_id
                    WHERE st.feed_key = ? AND st.stop_id = ?
                ),
                tos AS (
                    SELECT st.trip_id, TRY_CAST(st.stop_sequence AS BIGINT) AS to_seq
                    FROM stop_times_typed st
                    JOIN trips_current t
                      ON t.feed_key = st.feed_key AND t.trip_id = st.trip_id
                    JOIN active a
                      ON a.feed_key = t.feed_key AND a.service_id = t.service_id
                    WHERE st.feed_key = ? AND st.stop_id = ?
                )
                SELECT count(DISTINCT f.trip_id) AS trip_count,
                       min(f.from_sec) AS earliest_dep_sec
                FROM froms f
                JOIN tos o ON o.trip_id = f.trip_id AND o.to_seq > f.from_seq
                """,
                [day, feed_key, from_stop, feed_key, to_stop],
            )
            row = stats[0] if stats else {"trip_count": 0, "earliest_dep_sec": None}
            value = (int(row["trip_count"] or 0), row["earliest_dep_sec"])
            pair_stats_cache[key] = value
            return value

        # 5. Earliest departure from A to B among active trips on the date.
        for row in _round_robin(pair_candidates, periods["earliest_pair_departure"], offset=0):
            trip_count, earliest_sec = pair_stats(
                row["feed_key"], row["from_stop_id"], row["to_stop_id"]
            )
            if trip_count <= 0 or earliest_sec is None:
                continue
            feed_key = row["feed_key"]
            feed_name = feed_names.get(feed_key, feed_key)
            from_name = str(row["from_stop_name"]).strip()
            to_name = str(row["to_stop_name"]).strip()
            answer = format_gtfs_time(int(earliest_sec))
            result.add_pair(
                "earliest_pair_departure",
                f"「{feed_name}」で{date_iso}に「{from_name}」（{row['from_stop_id']}）"
                f"から「{to_name}」（{row['to_stop_id']}）へ向かう便の中で、"
                f"最も早い発車時刻は何時ですか？",
                f'In the feed "{feed_name}" on {date_iso}, what is the earliest '
                f'scheduled departure time for a trip from "{from_name}" '
                f'({row["from_stop_id"]}) to "{to_name}" ({row["to_stop_id"]})?',
                answer,
                "time",
                feed_key=feed_key,
                service_date=date_iso,
                params={
                    "from_stop_id": row["from_stop_id"],
                    "to_stop_id": row["to_stop_id"],
                    "earliest_sec": int(earliest_sec),
                },
            )

        # 6. Number of trips from A to B on the date.
        for row in _round_robin(pair_candidates, periods["stop_pair_trip_count"], offset=2):
            trip_count, _ = pair_stats(row["feed_key"], row["from_stop_id"], row["to_stop_id"])
            if trip_count <= 0:
                continue
            feed_key = row["feed_key"]
            feed_name = feed_names.get(feed_key, feed_key)
            from_name = str(row["from_stop_name"]).strip()
            to_name = str(row["to_stop_name"]).strip()
            result.add_pair(
                "stop_pair_trip_count",
                f"「{feed_name}」で{date_iso}に「{from_name}」（{row['from_stop_id']}）"
                f"から「{to_name}」（{row['to_stop_id']}）へ向かう便は何本ありますか？",
                f'How many trips in the feed "{feed_name}" on {date_iso} go from '
                f'"{from_name}" ({row["from_stop_id"]}) to "{to_name}" '
                f"({row['to_stop_id']})?",
                trip_count,
                "number",
                feed_key=feed_key,
                service_date=date_iso,
                params={
                    "from_stop_id": row["from_stop_id"],
                    "to_stop_id": row["to_stop_id"],
                    "trip_count": trip_count,
                },
            )
    finally:
        con.close()
    return result


if __name__ == "__main__":  # pragma: no cover
    from .build import write_jsonl

    output = Path("benchmark/benchmark_v1.jsonl")
    built = build_benchmark_v1()
    write_jsonl(built.items, output)
    print(f"wrote {len(built.items)} questions to {output}")
