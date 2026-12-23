"""Time-dependent multi-leg journey planner over the static GTFS-JP DuckDB views.

Model and guarantees
--------------------
* Origin and destination are exact ``(feed_key, stop_id)`` stops. Initial and final
  walking are not modelled; walking legs only appear between two transit legs.
* Connections come from trips active on ``service_date`` using ``service_active_dates``.
  GTFS times >= 24:00 are kept as seconds since service midnight.
* Transfers may happen at the same stop (waiting ``transfer_buffer_sec``) or after a walk
  to a stop returned by :func:`walking_neighbors` whose straight-line distance is at most
  ``max_walk_m``. Walking time plus ``transfer_buffer_sec`` must fit before the next
  departure.
* The search is round-based (RAPTOR-style): round ``r`` expands labels with ``r - 1``
  transit legs into journeys with ``r`` transit legs, up to ``max_transfers + 1`` legs.
  Up to ``max_results`` labels are kept per stop and round; destination labels are
  collected across rounds and sorted by arrival time, then transfers, then departure.
* ``from`` equal to ``to`` returns no journey (an itinerary needs at least one transit leg).

This module is standalone: it only reads DuckDB and does not depend on the agent loop or
MCP server, so the web API and tool layer can call :func:`plan_journey` directly.
"""

from __future__ import annotations

import math
import re
import unicodedata
from bisect import bisect_left
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

_EARTH_RADIUS_M = 6_371_000.0
_TIME_RE = re.compile(r"^(\d{1,2}):([0-5]\d)(?::([0-5]\d))?$")
_STOP_COLUMNS = ("feed_key", "stop_id", "stop_name", "stop_lat", "stop_lon")
# Conservative metres-per-degree values used only for grid cell sizing.
_M_PER_DEG_LAT = 110_574.0
_M_PER_DEG_LON_EQUATOR = 111_320.0

StopKey = tuple[str, str]


def parse_gtfs_time(text: str) -> int:
    """Parse ``HH:MM`` or ``HH:MM:SS`` (hours may be >= 24) into seconds."""
    match = _TIME_RE.match(str(text).strip())
    if not match:
        raise ValueError(
            f"time must be HH:MM or HH:MM:SS (GTFS times like 25:10 allowed): {text!r}"
        )
    return int(match.group(1)) * 3600 + int(match.group(2)) * 60 + int(match.group(3) or 0)


def format_gtfs_time(seconds: int) -> str:
    """Format seconds since service midnight as ``HH:MM:SS`` (hours may be >= 24)."""
    total = int(seconds)
    if total < 0:
        raise ValueError(f"seconds must be non-negative: {seconds!r}")
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS84 points in metres."""
    phi1 = math.radians(float(lat1))
    phi2 = math.radians(float(lat2))
    dphi = math.radians(float(lat2) - float(lat1))
    dlambda = math.radians(float(lon2) - float(lon1))
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * _EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def _normalize_stop_name(value: Any) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    return " ".join(text.casefold().split())


def walking_neighbors(
    stops: pl.DataFrame,
    max_walk_m: float,
    walk_speed_m_per_min: float,
    same_name: bool = True,
) -> list[dict[str, Any]]:
    """Find undirected walking links between stops.

    Two stops are linked when their normalized (NFKC, casefold, collapsed whitespace)
    names match (if ``same_name``) or their haversine distance is at most ``max_walk_m``.
    Proximity search uses grid buckets sized to the walk radius so dense networks do not
    require all-pairs comparison. Each unordered pair is emitted once, oriented by sorted
    ``(feed_key, stop_id)``. Stops without valid coordinates are skipped for link generation.
    """
    try:
        max_walk = float(max_walk_m)
        speed = float(walk_speed_m_per_min)
    except (TypeError, ValueError) as exc:
        raise ValueError("max_walk_m and walk_speed_m_per_min must be numbers") from exc
    if not math.isfinite(max_walk) or max_walk < 0:
        raise ValueError("max_walk_m must be non-negative")
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("walk_speed_m_per_min must be positive")
    if not isinstance(stops, pl.DataFrame):
        raise TypeError("stops must be a polars DataFrame")
    missing = [col for col in _STOP_COLUMNS if col not in stops.columns]
    if missing:
        raise ValueError(f"stops is missing required columns: {missing}")
    if stops.height < 2:
        return []

    feed_keys = [str(v) if v is not None else "" for v in stops.get_column("feed_key").to_list()]
    stop_ids = [str(v) if v is not None else "" for v in stops.get_column("stop_id").to_list()]
    names = [_normalize_stop_name(v) for v in stops.get_column("stop_name").to_list()]
    lats = stops.get_column("stop_lat").cast(pl.Float64, strict=False).to_list()
    lons = stops.get_column("stop_lon").cast(pl.Float64, strict=False).to_list()

    n = stops.height
    valid: list[int] = []
    for i in range(n):
        lat, lon = lats[i], lons[i]
        if lat is not None and lon is not None and math.isfinite(lat) and math.isfinite(lon):
            valid.append(i)

    distances: dict[tuple[int, int], float] = {}

    if valid:
        max_abs_lat = max(abs(lats[i]) for i in valid)
        cos_lat = max(math.cos(math.radians(min(max_abs_lat, 89.999))), 1e-6)
        # Use at least a 1 m cell so a zero radius still finds coincident coordinates.
        radius = max(max_walk, 1.0)
        cell_lat = radius / _M_PER_DEG_LAT * 1.01
        cell_lon = radius / (_M_PER_DEG_LON_EQUATOR * cos_lat) * 1.01
        grid: dict[tuple[int, int], list[int]] = {}
        for i in valid:
            ci = math.floor(lats[i] / cell_lat)
            cj = math.floor(lons[i] / cell_lon)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    for j in grid.get((ci + di, cj + dj), ()):
                        dist = haversine_m(lats[j], lons[j], lats[i], lons[i])
                        if dist <= max_walk:
                            distances[(j, i)] = dist
            grid.setdefault((ci, cj), []).append(i)

    if same_name:
        groups: dict[str, list[int]] = {}
        for i, name in enumerate(names):
            if name:
                groups.setdefault(name, []).append(i)
        for indices in groups.values():
            if len(indices) < 2:
                continue
            for a in range(len(indices)):
                i = indices[a]
                if lats[i] is None or lons[i] is None:
                    continue
                if not (math.isfinite(lats[i]) and math.isfinite(lons[i])):
                    continue
                for b in range(a + 1, len(indices)):
                    j = indices[b]
                    if lats[j] is None or lons[j] is None:
                        continue
                    if not (math.isfinite(lats[j]) and math.isfinite(lons[j])):
                        continue
                    key = (i, j)
                    if key not in distances:
                        distances[key] = haversine_m(lats[i], lons[i], lats[j], lons[j])

    links: list[dict[str, Any]] = []
    seen: set[tuple[StopKey, StopKey]] = set()
    for (i, j), dist in distances.items():
        key_i = (feed_keys[i], stop_ids[i])
        key_j = (feed_keys[j], stop_ids[j])
        if key_i == key_j:
            continue
        if key_j < key_i:
            key_i, key_j = key_j, key_i
        pair = (key_i, key_j)
        if pair in seen:
            continue
        seen.add(pair)
        links.append(
            {
                "from_feed_key": key_i[0],
                "from_stop_id": key_i[1],
                "to_feed_key": key_j[0],
                "to_stop_id": key_j[1],
                "distance_m": float(dist),
                "walk_sec": round(dist / speed * 60.0),
            }
        )
    links.sort(
        key=lambda link: (
            link["from_feed_key"],
            link["from_stop_id"],
            link["to_feed_key"],
            link["to_stop_id"],
        )
    )
    return links


@contextmanager
def _read_only_connection(db_path: Path | str) -> Iterator[duckdb.DuckDBPyConnection]:
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"DuckDB database not found: {path}")
    con = duckdb.connect(path.as_posix(), read_only=True)
    try:
        yield con
    finally:
        con.close()


@dataclass(slots=True)
class _Trip:
    feed_key: str
    trip_id: str
    route_id: Any
    route_short_name: Any
    route_long_name: Any
    # (stop_key, arrival_sec, departure_sec) in stop_sequence order
    stops: list[tuple[StopKey, int, int]]


@dataclass(slots=True)
class _Label:
    stop: StopKey
    arrival_sec: int
    rides: int
    departure_sec: int
    last_trip_idx: int | None
    prev: _Label | None = None
    walk: tuple[StopKey, StopKey, float, int, int, int] | None = None
    trip_idx: int | None = None
    board_pos: int | None = None
    alight_pos: int | None = None


@dataclass(slots=True)
class _Option:
    ready_sec: int
    prev_label: _Label
    walk: tuple[StopKey, StopKey, float, int, int, int] | None


def _label_order(label: _Label) -> tuple[int, int, int]:
    return (
        label.arrival_sec,
        label.departure_sec,
        label.last_trip_idx if label.last_trip_idx is not None else -1,
    )


def _add_top_k(
    store: dict[StopKey, list[_Label]],
    stop_key: StopKey,
    label: _Label,
    limit: int,
) -> None:
    labels = store.get(stop_key)
    if labels is None:
        store[stop_key] = [label]
        return
    if len(labels) >= limit and _label_order(label) >= _label_order(labels[-1]):
        return
    labels.append(label)
    labels.sort(key=_label_order)
    if len(labels) > limit:
        del labels[limit:]


def _as_positive_int(value: Any, name: str, *, minimum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if number < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return number


def _as_non_negative_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a non-negative number") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a non-negative number")
    return number


def _stop_name(stop_meta: dict[StopKey, str | None], key: StopKey) -> str | None:
    return stop_meta.get(key, key[1])


def _transit_leg(trip: _Trip, board_pos: int, alight_pos: int, stop_meta: dict) -> dict[str, Any]:
    from_key, _, dep_sec = trip.stops[board_pos]
    to_key, arr_sec, _ = trip.stops[alight_pos]
    return {
        "type": "transit",
        "feed_key": trip.feed_key,
        "trip_id": trip.trip_id,
        "route_id": trip.route_id,
        "route_short_name": trip.route_short_name,
        "route_long_name": trip.route_long_name,
        "from_feed_key": from_key[0],
        "from_stop_id": from_key[1],
        "from_stop_name": _stop_name(stop_meta, from_key),
        "to_feed_key": to_key[0],
        "to_stop_id": to_key[1],
        "to_stop_name": _stop_name(stop_meta, to_key),
        "departure_time": format_gtfs_time(dep_sec),
        "arrival_time": format_gtfs_time(arr_sec),
        "departure_sec": int(dep_sec),
        "arrival_sec": int(arr_sec),
    }


def _walk_leg(
    walk: tuple[StopKey, StopKey, float, int, int, int],
    stop_meta: dict,
) -> dict[str, Any]:
    from_key, to_key, distance_m, walk_sec, dep_sec, arr_sec = walk
    return {
        "type": "walk",
        "from_feed_key": from_key[0],
        "from_stop_id": from_key[1],
        "from_stop_name": _stop_name(stop_meta, from_key),
        "to_feed_key": to_key[0],
        "to_stop_id": to_key[1],
        "to_stop_name": _stop_name(stop_meta, to_key),
        "distance_m": float(distance_m),
        "walk_sec": int(walk_sec),
        "departure_time": format_gtfs_time(dep_sec),
        "departure_sec": int(dep_sec),
        "arrival_time": format_gtfs_time(arr_sec),
        "arrival_sec": int(arr_sec),
    }


def _build_itinerary(
    label: _Label,
    trips: list[_Trip],
    stop_meta: dict[StopKey, str | None],
) -> dict[str, Any]:
    chain: list[_Label] = []
    node: _Label | None = label
    while node is not None and node.trip_idx is not None:
        chain.append(node)
        node = node.prev
    chain.reverse()
    legs: list[dict[str, Any]] = []
    for step in chain:
        if step.walk is not None:
            legs.append(_walk_leg(step.walk, stop_meta))
        assert step.trip_idx is not None
        assert step.board_pos is not None and step.alight_pos is not None
        legs.append(_transit_leg(trips[step.trip_idx], step.board_pos, step.alight_pos, stop_meta))
    first = legs[0]
    last = legs[-1]
    departure_sec = int(first["departure_sec"])
    arrival_sec = int(last["arrival_sec"])
    transit_count = sum(1 for leg in legs if leg["type"] == "transit")
    return {
        "departure_time": format_gtfs_time(departure_sec),
        "arrival_time": format_gtfs_time(arrival_sec),
        "departure_sec": departure_sec,
        "arrival_sec": arrival_sec,
        "total_minutes": round((arrival_sec - departure_sec) / 60.0, 1),
        "transfers": max(0, transit_count - 1),
        "legs": legs,
    }


def plan_journey(
    db_path: Path | str,
    from_feed_key: str,
    from_stop_id: str,
    to_feed_key: str,
    to_stop_id: str,
    service_date: str,
    depart_after: str = "00:00",
    max_transfers: int = 2,
    max_walk_m: float = 400.0,
    transfer_buffer_sec: int = 60,
    walk_speed_m_per_min: float = 80.0,
    max_results: int = 3,
) -> dict[str, Any]:
    """Plan time-dependent journeys from one exact stop to another on ``service_date``.

    Returns ``{"found": bool, "itineraries": [...]}``. Itineraries are sorted by arrival
    time (then fewer transfers, then earlier departure) and capped at ``max_results``.
    Raises ``ValueError`` for invalid dates/times/arguments or unknown origin/destination
    stops, and ``FileNotFoundError`` when the database does not exist.
    """
    try:
        day = date.fromisoformat(str(service_date))
    except ValueError as exc:
        raise ValueError("service_date must be YYYY-MM-DD") from exc
    depart_sec = parse_gtfs_time(depart_after)
    max_transfers_i = _as_positive_int(max_transfers, "max_transfers", minimum=0)
    max_results_i = _as_positive_int(max_results, "max_results", minimum=1)
    max_walk = _as_non_negative_float(max_walk_m, "max_walk_m")
    try:
        walk_speed = float(walk_speed_m_per_min)
    except (TypeError, ValueError) as exc:
        raise ValueError("walk_speed_m_per_min must be a positive number") from exc
    if not math.isfinite(walk_speed) or walk_speed <= 0:
        raise ValueError("walk_speed_m_per_min must be a positive number")
    buffer_sec = _as_positive_int(transfer_buffer_sec, "transfer_buffer_sec", minimum=0)

    origin: StopKey = (str(from_feed_key), str(from_stop_id))
    destination: StopKey = (str(to_feed_key), str(to_stop_id))

    with _read_only_connection(db_path) as con:
        stop_rows = con.execute(
            "SELECT feed_key, stop_id, stop_name, lat, lon FROM stops_typed"
        ).fetchall()

    stop_meta: dict[StopKey, str | None] = {}
    stop_feed: list[str] = []
    stop_ids: list[str] = []
    stop_names: list[str | None] = []
    stop_lats: list[float | None] = []
    stop_lons: list[float | None] = []
    for feed_key, stop_id, stop_name, lat, lon in stop_rows:
        key: StopKey = (str(feed_key), str(stop_id))
        stop_meta.setdefault(key, stop_name)
        stop_feed.append(key[0])
        stop_ids.append(key[1])
        stop_names.append(stop_name)
        stop_lats.append(lat)
        stop_lons.append(lon)

    if origin not in stop_meta:
        raise ValueError(
            f"unknown origin stop: feed_key={from_feed_key!r}, stop_id={from_stop_id!r}"
        )
    if destination not in stop_meta:
        raise ValueError(
            f"unknown destination stop: feed_key={to_feed_key!r}, stop_id={to_stop_id!r}"
        )
    if origin == destination:
        return {"found": False, "itineraries": []}

    with _read_only_connection(db_path) as con:
        st_rows = con.execute(
            """
            WITH active AS (
                SELECT DISTINCT feed_key, service_id
                FROM service_active_dates
                WHERE service_date = ?
            )
            SELECT st.feed_key, st.trip_id, st.stop_id,
                   TRY_CAST(st.stop_sequence AS BIGINT) AS seq,
                   COALESCE(st.arrival_sec, st.departure_sec) AS arr_sec,
                   COALESCE(st.departure_sec, st.arrival_sec) AS dep_sec,
                   t.route_id, r.route_short_name, r.route_long_name
            FROM stop_times_typed st
            JOIN trips_current t ON t.feed_key = st.feed_key AND t.trip_id = st.trip_id
            JOIN active a ON a.feed_key = t.feed_key AND a.service_id = t.service_id
            LEFT JOIN routes_current r ON r.feed_key = t.feed_key AND r.route_id = t.route_id
            WHERE st.arrival_sec IS NOT NULL OR st.departure_sec IS NOT NULL
            ORDER BY st.feed_key, st.trip_id, seq NULLS LAST
            """,
            [day],
        ).fetchall()

    walk_adj: dict[StopKey, list[tuple[StopKey, float, int]]] = {}
    if max_transfers_i > 0:
        stops_df = pl.DataFrame(
            {
                "feed_key": stop_feed,
                "stop_id": stop_ids,
                "stop_name": stop_names,
                "stop_lat": stop_lats,
                "stop_lon": stop_lons,
            },
            schema={
                "feed_key": pl.Utf8,
                "stop_id": pl.Utf8,
                "stop_name": pl.Utf8,
                "stop_lat": pl.Float64,
                "stop_lon": pl.Float64,
            },
        )
        links = walking_neighbors(stops_df, max_walk, walk_speed, same_name=True)
        for link in links:
            if link["distance_m"] > max_walk:
                # Same-name stops that are not walkable are not transfer edges.
                continue
            u: StopKey = (link["from_feed_key"], link["from_stop_id"])
            v: StopKey = (link["to_feed_key"], link["to_stop_id"])
            if u == v:
                continue
            walk_adj.setdefault(u, []).append((v, link["distance_m"], link["walk_sec"]))
            walk_adj.setdefault(v, []).append((u, link["distance_m"], link["walk_sec"]))

    trips: list[_Trip] = []
    stop_departures: dict[StopKey, list[tuple[int, int, int]]] = {}
    current_key: tuple[str, str] | None = None
    current_stops: list[tuple[StopKey, int, int]] = []
    current_meta: tuple[Any, Any, Any] | None = None

    def _finish_trip() -> None:
        if current_key is None or current_meta is None:
            return
        trip_idx = len(trips)
        trips.append(
            _Trip(
                feed_key=current_key[0],
                trip_id=current_key[1],
                route_id=current_meta[0],
                route_short_name=current_meta[1],
                route_long_name=current_meta[2],
                stops=current_stops,
            )
        )
        for pos, (stop_key, _, dep) in enumerate(current_stops):
            stop_departures.setdefault(stop_key, []).append((dep, trip_idx, pos))

    for row in st_rows:
        feed_key, trip_id, stop_id, _seq, arr_sec, dep_sec, route_id, r_short, r_long = row
        if arr_sec is None or dep_sec is None:
            continue
        key = (str(feed_key), str(trip_id))
        if key != current_key:
            _finish_trip()
            current_key = key
            current_stops = []
            current_meta = (route_id, r_short, r_long)
        current_stops.append(((str(feed_key), str(stop_id)), int(arr_sec), int(dep_sec)))
    _finish_trip()

    for deps in stop_departures.values():
        deps.sort()

    initial = _Label(
        stop=origin,
        arrival_sec=depart_sec,
        rides=0,
        departure_sec=depart_sec,
        last_trip_idx=None,
    )
    frontier: dict[StopKey, list[_Label]] = {origin: [initial]}
    dest_candidates: list[_Label] = []
    max_rides = max_transfers_i + 1

    for round_number in range(1, max_rides + 1):
        if not frontier:
            break
        options_by_stop: dict[StopKey, list[_Option]] = {}
        for stop_x, labels in frontier.items():
            for label in labels:
                # Only labels that already rode a transit leg need a transfer buffer.
                same_ready = label.arrival_sec + (buffer_sec if label.rides > 0 else 0)
                options_by_stop.setdefault(stop_x, []).append(_Option(same_ready, label, None))
                if label.rides > 0:
                    for stop_y, dist, walk_sec in walk_adj.get(stop_x, ()):
                        if stop_y == stop_x:
                            continue
                        walk_dep = label.arrival_sec
                        walk_arr = walk_dep + walk_sec
                        walk = (stop_x, stop_y, dist, walk_sec, walk_dep, walk_arr)
                        ready = walk_arr + buffer_sec
                        options_by_stop.setdefault(stop_y, []).append(_Option(ready, label, walk))

        candidate_boardings: dict[int, tuple[int, _Option]] = {}
        for stop_y, opts in options_by_stop.items():
            deps = stop_departures.get(stop_y)
            if not deps:
                continue
            opts.sort(
                key=lambda opt: (
                    opt.ready_sec,
                    opt.prev_label.departure_sec,
                    opt.walk is not None,
                    opt.walk[3] if opt.walk is not None else -1,
                )
            )
            start = bisect_left(deps, (opts[0].ready_sec, -1, -1))
            for dep_sec, trip_idx, pos in deps[start:]:
                chosen: _Option | None = None
                for opt in opts:
                    if opt.ready_sec > dep_sec:
                        break
                    if opt.prev_label.last_trip_idx == trip_idx:
                        continue
                    chosen = opt
                    break
                if chosen is None:
                    continue
                current = candidate_boardings.get(trip_idx)
                if (
                    current is None
                    or pos < current[0]
                    or (pos == current[0] and chosen.ready_sec < current[1].ready_sec)
                ):
                    candidate_boardings[trip_idx] = (pos, chosen)

        new_frontier: dict[StopKey, list[_Label]] = {}
        for trip_idx, (board_pos, option) in candidate_boardings.items():
            trip = trips[trip_idx]
            if board_pos + 1 >= len(trip.stops):
                continue
            board_dep = trip.stops[board_pos][2]
            prev_label = option.prev_label
            first_departure = board_dep if prev_label.rides == 0 else prev_label.departure_sec
            for alight_pos in range(board_pos + 1, len(trip.stops)):
                stop_key, arrival_sec, _ = trip.stops[alight_pos]
                label = _Label(
                    stop=stop_key,
                    arrival_sec=arrival_sec,
                    rides=round_number,
                    departure_sec=first_departure,
                    last_trip_idx=trip_idx,
                    prev=prev_label,
                    walk=option.walk,
                    trip_idx=trip_idx,
                    board_pos=board_pos,
                    alight_pos=alight_pos,
                )
                if stop_key == destination:
                    dest_candidates.append(label)
                    continue
                _add_top_k(new_frontier, stop_key, label, max_results_i)
        frontier = new_frontier

    if not dest_candidates:
        return {"found": False, "itineraries": []}

    dest_candidates.sort(
        key=lambda lab: (
            lab.arrival_sec,
            lab.rides - 1,
            lab.departure_sec,
            lab.last_trip_idx if lab.last_trip_idx is not None else -1,
        )
    )
    selected: list[_Label] = []
    best_transfers: dict[int, int] = {}
    for label in dest_candidates:
        transfers = label.rides - 1
        seen_best = best_transfers.get(label.arrival_sec)
        if seen_best is not None and transfers > seen_best:
            # Same arrival with more transfers is dominated.
            continue
        if seen_best is None or transfers < seen_best:
            best_transfers[label.arrival_sec] = transfers
        selected.append(label)
        if len(selected) >= max_results_i:
            break
    itineraries = [_build_itinerary(label, trips, stop_meta) for label in selected]
    return {"found": True, "itineraries": itineraries}
