"""Generate the bilingual Aichi GTFS-JP benchmark from the loaded DuckDB.

Every question's expected answer is computed directly from SQL/Python over the
DuckDB views; nothing is hand-written or produced by an LLM. Questions are
generated as mirrored JA/EN pairs from the same underlying row so language
comparison is apples-to-apples.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import duckdb

from .. import config
from ..agent.tools import format_gtfs_time

DEFAULT_SERVICE_DATE = "2026-12-17"

# Counts per category; 64 semantic pairs -> 128 questions (64 JA + 64 EN).
DEFAULT_PAIR_COUNTS = {
    "feed_count": 1,
    "feed_operator": 5,
    "feed_license": 5,
    "stop_count": 5,
    "route_count": 5,
    "stop_search_name": 6,
    "stop_name_by_id": 6,
    "departure_count": 6,
    "earliest_departure": 5,
    "latest_departure": 5,
    "travel_time": 5,
    "stop_sequence_count": 5,
    "route_serve_stop": 5,
}


@dataclass
class BuildResult:
    items: list[dict[str, Any]] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)

    def add_pair(
        self,
        category: str,
        question_ja: str,
        question_en: str,
        answer: Any,
        answer_type: str,
        *,
        feed_key: str | None = None,
        service_date: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        pair_number = len(self.items) // 2 + 1
        pair_id = f"q{pair_number:04d}"
        common = {
            "pair_id": pair_id,
            "category": category,
            "answer": answer,
            "answer_type": answer_type,
            "feed_key": feed_key,
            "service_date": service_date,
            "params": params or {},
        }
        self.items.append({**common, "id": f"{pair_id}_ja", "lang": "ja", "question": question_ja})
        self.items.append({**common, "id": f"{pair_id}_en", "lang": "en", "question": question_en})


def _table_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    row = con.execute(
        "SELECT count(*) FROM duckdb_tables() WHERE table_name = ?", [name]
    ).fetchone()
    return bool(row and row[0])


def _rows(con: duckdb.DuckDBPyConnection, sql: str, params: list[Any] | None = None):
    cur = con.execute(sql, params or [])
    columns = [d[0] for d in cur.description] if cur.description else []
    return [dict(zip(columns, row, strict=True)) for row in cur.fetchall()]


def _spread(rows: list[dict[str, Any]], n: int, offset: int = 0) -> list[dict[str, Any]]:
    """Deterministically pick up to n rows spread across the full ordered list."""
    if not rows or n <= 0:
        return []
    if offset:
        k = offset % len(rows)
        rows = rows[k:] + rows[:k]
    if n >= len(rows):
        return list(rows)
    if n == 1:
        return [rows[0]]
    indices = [round(i * (len(rows) - 1) / (n - 1)) for i in range(n)]
    picked: list[dict[str, Any]] = []
    seen: set[int] = set()
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            picked.append(rows[idx])
    # Fill any gap caused by rounding duplicates.
    for idx, row in enumerate(rows):
        if len(picked) >= n:
            break
        if idx not in seen:
            seen.add(idx)
            picked.append(row)
    return picked


def _round_robin(rows: list[dict[str, Any]], n: int, offset: int = 0) -> list[dict[str, Any]]:
    """Pick up to n rows cycling across feed_key groups for cross-feed diversity."""
    if not rows or n <= 0:
        return []
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["feed_key"])].append(row)
    for key in list(groups):
        group = groups[key]
        if offset:
            k = offset % len(group)
            groups[key] = group[k:] + group[:k]
    picked: list[dict[str, Any]] = []
    idx = 0
    keys = sorted(groups)
    while len(picked) < n:
        progressed = False
        for key in keys:
            group = groups[key]
            if idx < len(group):
                picked.append(group[idx])
                progressed = True
                if len(picked) >= n:
                    break
        if not progressed:
            break
        idx += 1
    return picked


def _load_feeds(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    if _table_exists(con, "feeds"):
        return _rows(
            con,
            "SELECT feed_key, organization_name, feed_name, feed_license "
            "FROM feeds WHERE COALESCE(discontinued, FALSE) = FALSE ORDER BY feed_key",
        )
    keys = [
        r["feed_key"] for r in _rows(con, "SELECT DISTINCT feed_key FROM stops_typed ORDER BY 1")
    ]
    return [
        {
            "feed_key": k,
            "organization_name": None,
            "feed_name": k,
            "feed_license": None,
        }
        for k in keys
    ]


def _feed_names(feeds: list[dict[str, Any]]) -> dict[str, str]:
    return {f["feed_key"]: (f["feed_name"] or f["feed_key"]) for f in feeds}


def build_benchmark(
    db_path: Path | str = config.DB_PATH,
    service_date: str = DEFAULT_SERVICE_DATE,
    pair_counts: dict[str, int] | None = None,
) -> BuildResult:
    day = date.fromisoformat(service_date)
    date_iso = day.isoformat()
    counts = dict(DEFAULT_PAIR_COUNTS)
    if pair_counts:
        counts.update(pair_counts)
    result = BuildResult()
    con = duckdb.connect(Path(db_path).as_posix(), read_only=True)
    try:
        feeds = _load_feeds(con)
        feed_names = _feed_names(feeds)
        if not feeds:
            raise ValueError("no feeds found in database")

        # 1. Total feed count.
        if counts.get("feed_count", 0) > 0:
            result.add_pair(
                "feed_count",
                "愛知県のGTFS-JPフィードは全部でいくつありますか？",
                "How many GTFS-JP feeds are available for Aichi Prefecture in total?",
                len(feeds),
                "number",
            )

        # 2. Organization publishing a feed.
        n = counts.get("feed_operator", 0)
        candidates = [f for f in feeds if f.get("organization_name")]
        for row in _spread(candidates, n):
            feed_key, feed_name = row["feed_key"], feed_names[row["feed_key"]]
            org = row["organization_name"]
            result.add_pair(
                "feed_operator",
                f"GTFS-JPフィード「{feed_name}」を公開している組織はどこですか？",
                f'Which organization publishes the GTFS-JP feed "{feed_name}"?',
                org,
                "text",
                feed_key=feed_key,
                params={"organization_name": org},
            )

        # 3. Feed licence.
        n = counts.get("feed_license", 0)
        candidates = [f for f in feeds if f.get("feed_license") and str(f["feed_license"]).strip()]
        for row in _spread(candidates, n, offset=5):
            feed_key, feed_name = row["feed_key"], feed_names[row["feed_key"]]
            lic = row["feed_license"]
            result.add_pair(
                "feed_license",
                f"GTFS-JPフィード「{feed_name}」のデータライセンスは何ですか？",
                f'Under which licence is the GTFS-JP feed "{feed_name}" published?',
                lic,
                "text",
                feed_key=feed_key,
                params={"feed_license": lic},
            )

        # 4. Stop count per feed.
        n = counts.get("stop_count", 0)
        stop_counts = _rows(
            con,
            "SELECT feed_key, count(DISTINCT stop_id) AS n FROM stops_typed GROUP BY 1 ORDER BY 1",
        )
        for row in _spread(stop_counts, n):
            feed_key = row["feed_key"]
            feed_name = feed_names.get(feed_key, feed_key)
            result.add_pair(
                "stop_count",
                f"「{feed_name}」には何個の停留所（stop_id）がありますか？",
                f'How many stops (distinct stop_id) does the feed "{feed_name}" contain?',
                int(row["n"]),
                "number",
                feed_key=feed_key,
                params={"expected": int(row["n"])},
            )

        # 5. Route count per feed.
        n = counts.get("route_count", 0)
        route_counts = _rows(
            con,
            "SELECT feed_key, count(DISTINCT route_id) AS n FROM routes_typed "
            "GROUP BY 1 ORDER BY 1",
        )
        for row in _spread(route_counts, n, offset=3):
            feed_key = row["feed_key"]
            feed_name = feed_names.get(feed_key, feed_key)
            result.add_pair(
                "route_count",
                f"「{feed_name}」には何本の路線（route_id）がありますか？",
                f'How many routes (distinct route_id) does the feed "{feed_name}" contain?',
                int(row["n"]),
                "number",
                feed_key=feed_key,
                params={"expected": int(row["n"])},
            )

        # 6/7. Unique stop names -> stop_id lookup and reverse.
        unique_stops = _rows(
            con,
            """
            WITH u AS (
                SELECT feed_key, stop_name, min(stop_id) AS stop_id,
                       count(DISTINCT stop_id) AS id_count
                FROM stops_typed
                WHERE stop_name IS NOT NULL AND trim(stop_name) <> ''
                GROUP BY 1, 2
            )
            SELECT feed_key, stop_name, stop_id
            FROM u WHERE id_count = 1
            ORDER BY feed_key, stop_name
            """,
        )
        n = counts.get("stop_search_name", 0)
        for row in _round_robin(unique_stops, n, offset=0):
            feed_key = row["feed_key"]
            feed_name = feed_names.get(feed_key, feed_key)
            stop_name, stop_id = row["stop_name"].strip(), row["stop_id"]
            result.add_pair(
                "stop_search_name",
                f"「{feed_name}」の「{stop_name}」停留所のstop_idは何ですか？",
                f'What is the stop_id of the stop named "{stop_name}" in the feed "{feed_name}"?',
                stop_id,
                "text",
                feed_key=feed_key,
                params={"stop_name": stop_name, "stop_id": stop_id},
            )
        n = counts.get("stop_name_by_id", 0)
        for row in _round_robin(unique_stops, n, offset=1):
            feed_key = row["feed_key"]
            feed_name = feed_names.get(feed_key, feed_key)
            stop_name, stop_id = row["stop_name"].strip(), row["stop_id"]
            result.add_pair(
                "stop_name_by_id",
                f"「{feed_name}」のstop_id「{stop_id}」の停留所名は何ですか？",
                f'What is the stop name for stop_id "{stop_id}" in the feed "{feed_name}"?',
                stop_name,
                "text",
                feed_key=feed_key,
                params={"stop_name": stop_name, "stop_id": stop_id},
            )

        # Serve-date candidates: stops with scheduled departures on the date.
        departure_rows = _rows(
            con,
            """
            WITH active AS (
                SELECT DISTINCT feed_key, service_id
                FROM service_active_dates WHERE service_date = ?
            ),
            dep AS (
                SELECT st.feed_key, st.stop_id, st.trip_id,
                       COALESCE(st.departure_sec, st.arrival_sec) AS dep_sec
                FROM stop_times_typed st
                JOIN trips_current t
                  ON t.feed_key = st.feed_key AND t.trip_id = st.trip_id
                JOIN active a
                  ON a.feed_key = t.feed_key AND a.service_id = t.service_id
                WHERE COALESCE(st.departure_sec, st.arrival_sec) IS NOT NULL
            )
            SELECT d.feed_key, d.stop_id, s.stop_name, count(*) AS dep_count,
                   min(d.dep_sec) AS earliest_sec, max(d.dep_sec) AS latest_sec
            FROM dep d
            LEFT JOIN stops_current s
              ON s.feed_key = d.feed_key AND s.stop_id = d.stop_id
            WHERE s.stop_name IS NOT NULL AND trim(s.stop_name) <> ''
            GROUP BY 1, 2, 3
            ORDER BY d.feed_key, d.stop_id
            """,
            [day],
        )

        # 8. Departure count at a stop on a date.
        n = counts.get("departure_count", 0)
        for row in _round_robin(departure_rows, n, offset=2):
            feed_key = row["feed_key"]
            feed_name = feed_names.get(feed_key, feed_key)
            stop_name, stop_id = row["stop_name"].strip(), row["stop_id"]
            result.add_pair(
                "departure_count",
                f"「{feed_name}」の「{stop_name}」停留所（stop_id: {stop_id}）を"
                f"{date_iso}に発車する定刻便は全部で何本ありますか？",
                f'How many scheduled departures are there from the stop "{stop_name}" '
                f'(stop_id: {stop_id}) in the feed "{feed_name}" on {date_iso}?',
                int(row["dep_count"]),
                "number",
                feed_key=feed_key,
                service_date=date_iso,
                params={"stop_id": stop_id, "stop_name": stop_name},
            )

        # 9/10. Earliest / latest departure time at a stop.
        for category, label_ja, label_en, field_name, offset in [
            ("earliest_departure", "最も早い", "earliest", "earliest_sec", 3),
            ("latest_departure", "最も遅い", "latest", "latest_sec", 4),
        ]:
            n = counts.get(category, 0)
            for row in _round_robin(departure_rows, n, offset=offset):
                feed_key = row["feed_key"]
                feed_name = feed_names.get(feed_key, feed_key)
                stop_name, stop_id = row["stop_name"].strip(), row["stop_id"]
                expected_time = format_gtfs_time(int(row[field_name]))
                result.add_pair(
                    category,
                    f"「{feed_name}」の「{stop_name}」停留所（stop_id: {stop_id}）で"
                    f"{date_iso}の{label_ja}発車時刻は何時ですか？",
                    f"What is the {label_en} scheduled departure time from the stop "
                    f'"{stop_name}" (stop_id: {stop_id}) in the feed "{feed_name}" '
                    f"on {date_iso}?",
                    expected_time,
                    "time",
                    feed_key=feed_key,
                    service_date=date_iso,
                    params={
                        "stop_id": stop_id,
                        "stop_name": stop_name,
                        "expected_sec": int(row[field_name]),
                    },
                )

        # Trip-level candidates active on the service date.
        trip_rows = _rows(
            con,
            """
            WITH active AS (
                SELECT DISTINCT feed_key, service_id
                FROM service_active_dates WHERE service_date = ?
            ),
            trip_rows AS (
                SELECT st.feed_key, st.trip_id, st.stop_id,
                       COALESCE(st.departure_sec, st.arrival_sec) AS dep_sec,
                       COALESCE(st.arrival_sec, st.departure_sec) AS arr_sec,
                       row_number() OVER (
                           PARTITION BY st.feed_key, st.trip_id
                           ORDER BY TRY_CAST(st.stop_sequence AS BIGINT)
                       ) AS rn_first,
                       row_number() OVER (
                           PARTITION BY st.feed_key, st.trip_id
                           ORDER BY TRY_CAST(st.stop_sequence AS BIGINT) DESC
                       ) AS rn_last,
                       count(*) OVER (PARTITION BY st.feed_key, st.trip_id) AS stop_count
                FROM stop_times_typed st
                JOIN trips_current t
                  ON t.feed_key = st.feed_key AND t.trip_id = st.trip_id
                JOIN active a
                  ON a.feed_key = t.feed_key AND a.service_id = t.service_id
            ),
            bounds AS (
                SELECT feed_key, trip_id, max(stop_count) AS stop_count,
                       max(CASE WHEN rn_first = 1 THEN stop_id END) AS from_stop_id,
                       max(CASE WHEN rn_last = 1 THEN stop_id END) AS to_stop_id,
                       max(CASE WHEN rn_first = 1 THEN dep_sec END) AS from_sec,
                       max(CASE WHEN rn_last = 1 THEN arr_sec END) AS to_sec
                FROM trip_rows
                GROUP BY 1, 2
            )
            SELECT b.feed_key, b.trip_id, b.stop_count, b.from_stop_id,
                   fn.stop_name AS from_stop_name, b.to_stop_id,
                   tn.stop_name AS to_stop_name, b.from_sec, b.to_sec,
                   (b.to_sec - b.from_sec) // 60 AS duration_minutes
            FROM bounds b
            LEFT JOIN stops_current fn
              ON fn.feed_key = b.feed_key AND fn.stop_id = b.from_stop_id
            LEFT JOIN stops_current tn
              ON tn.feed_key = b.feed_key AND tn.stop_id = b.to_stop_id
            WHERE b.stop_count >= 2
              AND b.to_sec > b.from_sec
              AND b.from_sec IS NOT NULL AND b.to_sec IS NOT NULL
              AND (b.to_sec - b.from_sec) % 60 = 0
              AND fn.stop_name IS NOT NULL AND trim(fn.stop_name) <> ''
              AND tn.stop_name IS NOT NULL AND trim(tn.stop_name) <> ''
            ORDER BY b.feed_key, b.trip_id
            """,
            [day],
        )

        # 11. Travel time in whole minutes for a trip.
        n = counts.get("travel_time", 0)
        for row in _round_robin(trip_rows, n, offset=0):
            feed_key = row["feed_key"]
            feed_name = feed_names.get(feed_key, feed_key)
            trip_id = row["trip_id"]
            result.add_pair(
                "travel_time",
                f"「{feed_name}」の{trip_id}便（{date_iso}）で"
                f"「{row['from_stop_name'].strip()}」（{row['from_stop_id']}）から"
                f"「{row['to_stop_name'].strip()}」（{row['to_stop_id']}）まで何分かかりますか？",
                f'How many minutes does trip "{trip_id}" in the feed "{feed_name}" on '
                f'{date_iso} take from "{row["from_stop_name"].strip()}" '
                f'({row["from_stop_id"]}) to "{row["to_stop_name"].strip()}" '
                f"({row['to_stop_id']})?",
                int(row["duration_minutes"]),
                "number",
                feed_key=feed_key,
                service_date=date_iso,
                params={
                    "trip_id": trip_id,
                    "from_stop_id": row["from_stop_id"],
                    "to_stop_id": row["to_stop_id"],
                },
            )

        # 12. Number of stops on a trip.
        n = counts.get("stop_sequence_count", 0)
        for row in _round_robin(trip_rows, n, offset=1):
            feed_key = row["feed_key"]
            feed_name = feed_names.get(feed_key, feed_key)
            result.add_pair(
                "stop_sequence_count",
                f"「{feed_name}」の{date_iso}の{row['trip_id']}便は何箇所の停留所に停まりますか？",
                f'How many stops does trip "{row["trip_id"]}" in the feed '
                f'"{feed_name}" serve on {date_iso}?',
                int(row["stop_count"]),
                "number",
                feed_key=feed_key,
                service_date=date_iso,
                params={"trip_id": row["trip_id"]},
            )

        # 13. The single route serving a stop.
        n = counts.get("route_serve_stop", 0)
        route_stops = _rows(
            con,
            """
            WITH stop_routes AS (
                SELECT st.feed_key, st.stop_id, min(t.route_id) AS route_id,
                       count(DISTINCT t.route_id) AS route_count
                FROM stop_times_typed st
                JOIN trips_current t
                  ON t.feed_key = st.feed_key AND t.trip_id = st.trip_id
                GROUP BY 1, 2
            )
            SELECT sr.feed_key, sr.stop_id, s.stop_name, r.route_id,
                   r.route_long_name
            FROM stop_routes sr
            JOIN stops_current s
              ON s.feed_key = sr.feed_key AND s.stop_id = sr.stop_id
            JOIN routes_current r
              ON r.feed_key = sr.feed_key AND r.route_id = sr.route_id
            WHERE sr.route_count = 1
              AND s.stop_name IS NOT NULL AND trim(s.stop_name) <> ''
              AND r.route_long_name IS NOT NULL AND trim(r.route_long_name) <> ''
            ORDER BY sr.feed_key, sr.stop_id
            """,
        )
        for row in _round_robin(route_stops, n, offset=2):
            feed_key = row["feed_key"]
            feed_name = feed_names.get(feed_key, feed_key)
            result.add_pair(
                "route_serve_stop",
                f"「{feed_name}」で「{row['stop_name'].strip()}」（stop_id: {row['stop_id']}）"
                f"に乗り入れている路線のroute_long_nameは何ですか？",
                f'In the feed "{feed_name}", which route (route_long_name) serves the '
                f'stop "{row["stop_name"].strip()}" (stop_id: {row["stop_id"]})?',
                row["route_long_name"],
                "text",
                feed_key=feed_key,
                params={"stop_id": row["stop_id"], "route_id": row["route_id"]},
            )
    finally:
        con.close()
    return result


def write_jsonl(items: list[dict[str, Any]], path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return out


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


if __name__ == "__main__":  # pragma: no cover
    result = build_benchmark()
    out = write_jsonl(result.items, "benchmark/benchmark_v0.jsonl")
    print(f"wrote {len(result.items)} questions to {out}")
