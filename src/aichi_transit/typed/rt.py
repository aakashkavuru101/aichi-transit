"""Parse archived GTFS-RT protobuf snapshots into typed partitioned Parquet.

Input:  raw_rt/<feed_key>/<kind>/<YYYY-MM-DD>/<YYYYMMDDTHHMMSSZ>.pb.gz
Output: parquet_rt/<table>/feed_key=<key>/capture_date=<YYYY-MM-DD>/data.parquet

Tables: rt_trip_updates, rt_stop_time_updates, rt_vehicle_positions, rt_alerts.
All timestamps in the raw integer columns are POSIX seconds (UTC). ``captured_at``
is the archive capture time in UTC; add 9 hours for JST service context.
"""

from __future__ import annotations

import gzip
import json
import os
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import polars as pl
from google.protobuf.message import DecodeError
from google.transit import gtfs_realtime_pb2 as pb

from .. import config

CAPTURED_DTYPE = pl.Datetime("us", "UTC")

SCHEMAS: dict[str, dict[str, pl.DataType]] = {
    "rt_trip_updates": {
        "feed_key": pl.String,
        "captured_at": CAPTURED_DTYPE,
        "header_timestamp": pl.Int64,
        "entity_id": pl.String,
        "trip_id": pl.String,
        "route_id": pl.String,
        "direction_id": pl.String,
        "start_date": pl.String,
        "start_time": pl.String,
        "schedule_relationship": pl.String,
        "vehicle_id": pl.String,
        "trip_timestamp": pl.Int64,
        "delay": pl.Int64,
    },
    "rt_stop_time_updates": {
        "feed_key": pl.String,
        "captured_at": CAPTURED_DTYPE,
        "header_timestamp": pl.Int64,
        "entity_id": pl.String,
        "trip_id": pl.String,
        "route_id": pl.String,
        "direction_id": pl.String,
        "start_date": pl.String,
        "start_time": pl.String,
        "schedule_relationship": pl.String,
        "vehicle_id": pl.String,
        "stop_sequence": pl.Int64,
        "stop_id": pl.String,
        "stop_schedule_relationship": pl.String,
        "arrival_delay": pl.Int64,
        "arrival_time": pl.Int64,
        "arrival_uncertainty": pl.Int64,
        "departure_delay": pl.Int64,
        "departure_time": pl.Int64,
        "departure_uncertainty": pl.Int64,
    },
    "rt_vehicle_positions": {
        "feed_key": pl.String,
        "captured_at": CAPTURED_DTYPE,
        "header_timestamp": pl.Int64,
        "entity_id": pl.String,
        "vehicle_id": pl.String,
        "vehicle_label": pl.String,
        "trip_id": pl.String,
        "route_id": pl.String,
        "direction_id": pl.String,
        "start_date": pl.String,
        "start_time": pl.String,
        "schedule_relationship": pl.String,
        "latitude": pl.Float64,
        "longitude": pl.Float64,
        "bearing": pl.Float64,
        "odometer": pl.Float64,
        "speed": pl.Float64,
        "current_stop_sequence": pl.Int64,
        "stop_id": pl.String,
        "current_status": pl.String,
        "position_timestamp": pl.Int64,
        "congestion_level": pl.String,
        "occupancy_status": pl.String,
    },
    "rt_alerts": {
        "feed_key": pl.String,
        "captured_at": CAPTURED_DTYPE,
        "header_timestamp": pl.Int64,
        "entity_id": pl.String,
        "active_periods_json": pl.String,
        "informed_entities_json": pl.String,
        "cause": pl.String,
        "effect": pl.String,
        "severity_level": pl.String,
        "header_text": pl.String,
        "description_text": pl.String,
        "url": pl.String,
    },
}

TABLES_FOR_KIND = {
    "trip_update": ("rt_trip_updates", "rt_stop_time_updates"),
    "vehicle_position": ("rt_vehicle_positions",),
    "alert": ("rt_alerts",),
}


@dataclass
class ExtractStats:
    files_seen: int = 0
    files_parsed: int = 0
    files_skipped: int = 0
    partitions_written: int = 0
    partitions_skipped: int = 0
    errors: int = 0
    error_messages: list[str] = field(default_factory=list)
    rows_written: dict[str, int] = field(default_factory=dict)


def _maybe(value: str) -> str | None:
    return value if value else None


def _opt(container, name: str):
    return getattr(container, name) if container.HasField(name) else None


def _enum_name(enum_type, value):
    try:
        return enum_type.Name(value)
    except ValueError:  # pragma: no cover - unknown enum value
        return str(value)


def _translated(ts, prefer_lang: str = "ja") -> str | None:
    if not ts.translation:
        return None
    chosen = next(
        (tr for tr in ts.translation if tr.language.lower().startswith(prefer_lang)),
        ts.translation[0],
    )
    return chosen.text or None


def _parse_file(
    data: bytes, feed_key: str, captured_at: datetime
) -> tuple[dict[str, list[dict]], bool]:
    fm = pb.FeedMessage()
    fm.ParseFromString(data)
    header_ts = fm.header.timestamp or None
    out: dict[str, list[dict]] = {t: [] for t in SCHEMAS}
    for entity in fm.entity:
        eid = _maybe(entity.id)
        if entity.HasField("trip_update"):
            tu = entity.trip_update
            trip = tu.trip
            sched_rel = _enum_name(
                pb.TripDescriptor.ScheduleRelationship, trip.schedule_relationship
            )
            vehicle_id = _maybe(tu.vehicle.id) if tu.HasField("vehicle") else None
            trip_fields = {
                "feed_key": feed_key,
                "captured_at": captured_at,
                "header_timestamp": header_ts,
                "entity_id": eid,
                "trip_id": _maybe(trip.trip_id),
                "route_id": _maybe(trip.route_id),
                "direction_id": _maybe(str(trip.direction_id))
                if trip.HasField("direction_id")
                else None,
                "start_date": _maybe(trip.start_date),
                "start_time": _maybe(trip.start_time),
                "schedule_relationship": sched_rel,
                "vehicle_id": vehicle_id,
            }
            out["rt_trip_updates"].append(
                {
                    **trip_fields,
                    "trip_timestamp": _opt(tu, "timestamp"),
                    "delay": _opt(tu, "delay"),
                }
            )
            for stu in tu.stop_time_update:
                arrival = stu.arrival if stu.HasField("arrival") else None
                departure = stu.departure if stu.HasField("departure") else None
                out["rt_stop_time_updates"].append(
                    {
                        **trip_fields,
                        "stop_sequence": _opt(stu, "stop_sequence"),
                        "stop_id": _maybe(stu.stop_id),
                        "stop_schedule_relationship": _enum_name(
                            pb.TripUpdate.StopTimeUpdate.ScheduleRelationship,
                            stu.schedule_relationship,
                        ),
                        "arrival_delay": _opt(arrival, "delay") if arrival else None,
                        "arrival_time": _opt(arrival, "time") if arrival else None,
                        "arrival_uncertainty": _opt(arrival, "uncertainty") if arrival else None,
                        "departure_delay": _opt(departure, "delay") if departure else None,
                        "departure_time": _opt(departure, "time") if departure else None,
                        "departure_uncertainty": (
                            _opt(departure, "uncertainty") if departure else None
                        ),
                    }
                )
        if entity.HasField("vehicle"):
            vp = entity.vehicle
            trip = vp.trip
            pos = vp.position if vp.HasField("position") else None
            out["rt_vehicle_positions"].append(
                {
                    "feed_key": feed_key,
                    "captured_at": captured_at,
                    "header_timestamp": header_ts,
                    "entity_id": eid,
                    "vehicle_id": _maybe(vp.vehicle.id),
                    "vehicle_label": _maybe(vp.vehicle.label),
                    "trip_id": _maybe(trip.trip_id),
                    "route_id": _maybe(trip.route_id),
                    "direction_id": (
                        str(trip.direction_id) if trip.HasField("direction_id") else None
                    ),
                    "start_date": _maybe(trip.start_date),
                    "start_time": _maybe(trip.start_time),
                    "schedule_relationship": _enum_name(
                        pb.TripDescriptor.ScheduleRelationship, trip.schedule_relationship
                    ),
                    "latitude": _opt(pos, "latitude") if pos else None,
                    "longitude": _opt(pos, "longitude") if pos else None,
                    "bearing": _opt(pos, "bearing") if pos else None,
                    "odometer": _opt(pos, "odometer") if pos else None,
                    "speed": _opt(pos, "speed") if pos else None,
                    "current_stop_sequence": _opt(vp, "current_stop_sequence"),
                    "stop_id": _maybe(vp.stop_id),
                    "current_status": (
                        _enum_name(pb.VehiclePosition.VehicleStopStatus, vp.current_status)
                        if vp.HasField("current_status")
                        else None
                    ),
                    "position_timestamp": _opt(vp, "timestamp"),
                    "congestion_level": (
                        _enum_name(pb.VehiclePosition.CongestionLevel, vp.congestion_level)
                        if vp.HasField("congestion_level")
                        else None
                    ),
                    "occupancy_status": (
                        _enum_name(pb.VehiclePosition.OccupancyStatus, vp.occupancy_status)
                        if vp.HasField("occupancy_status")
                        else None
                    ),
                }
            )
        if entity.HasField("alert"):
            al = entity.alert
            periods = []
            for period in al.active_period:
                item: dict[str, int] = {}
                if period.HasField("start"):
                    item["start"] = period.start
                if period.HasField("end"):
                    item["end"] = period.end
                periods.append(item)
            informed = []
            for ie in al.informed_entity:
                item = {}
                for name in ("agency_id", "route_id", "stop_id"):
                    val = getattr(ie, name)
                    if val:
                        item[name] = val
                if ie.HasField("route_type"):
                    item["route_type"] = ie.route_type
                if ie.HasField("direction_id"):
                    item["direction_id"] = ie.direction_id
                if ie.HasField("trip"):
                    trip = ie.trip
                    for name in ("trip_id", "route_id", "start_date", "start_time"):
                        val = getattr(trip, name)
                        if val:
                            item[f"trip_{name}"] = val
                informed.append(item)
            out["rt_alerts"].append(
                {
                    "feed_key": feed_key,
                    "captured_at": captured_at,
                    "header_timestamp": header_ts,
                    "entity_id": eid,
                    "active_periods_json": json.dumps(periods, ensure_ascii=False, sort_keys=True),
                    "informed_entities_json": json.dumps(
                        informed, ensure_ascii=False, sort_keys=True
                    ),
                    "cause": (
                        _enum_name(pb.Alert.Cause, al.cause) if al.HasField("cause") else None
                    ),
                    "effect": (
                        _enum_name(pb.Alert.Effect, al.effect) if al.HasField("effect") else None
                    ),
                    "severity_level": (
                        _enum_name(pb.Alert.SeverityLevel, al.severity_level)
                        if al.HasField("severity_level")
                        else None
                    ),
                    "header_text": _translated(al.header_text)
                    if al.HasField("header_text")
                    else None,
                    "description_text": (
                        _translated(al.description_text)
                        if al.HasField("description_text")
                        else None
                    ),
                    "url": _translated(al.url) if al.HasField("url") else None,
                }
            )
    return out, True


def _parse_ts_from_filename(name: str) -> datetime:
    stem = name.split(".")[0]  # 20261217T030405Z
    return datetime.strptime(stem, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)


def _discover(
    raw_dir: Path,
) -> tuple[dict[tuple[str, str, str], list[tuple[Path, datetime]]], int]:
    groups: dict[tuple[str, str, str], list[tuple[Path, datetime]]] = defaultdict(list)
    seen = 0
    if not raw_dir.exists():
        return groups, 0
    for path in sorted(raw_dir.glob("*/*/*/*.pb.gz")):
        parts = path.relative_to(raw_dir).parts
        if len(parts) != 4:
            continue
        feed_key, kind, _day_dir, filename = parts
        if kind not in TABLES_FOR_KIND:
            continue
        seen += 1
        try:
            captured_at = _parse_ts_from_filename(filename)
        except ValueError:
            continue
        groups[(feed_key, kind, captured_at.date().isoformat())].append((path, captured_at))
    return groups, seen


def _write_partition(rows: list[dict], schema: dict[str, pl.DataType], target: Path) -> None:
    df = pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    df.write_parquet(tmp, compression="zstd")
    os.replace(tmp, target)


def extract_rt(
    raw_dir: Path = config.RT_DIR,
    parquet_dir: Path = config.RT_PARQUET_DIR,
    rebuild: bool = False,
) -> ExtractStats:
    """Parse raw snapshots into Parquet, rewriting only partitions with new input."""
    stats = ExtractStats()
    groups, seen = _discover(raw_dir)
    stats.files_seen = seen
    for (feed_key, kind, capture_date), files in sorted(groups.items()):
        tables = TABLES_FOR_KIND[kind]
        targets = [
            parquet_dir
            / table
            / f"feed_key={feed_key}"
            / f"capture_date={capture_date}"
            / "data.parquet"
            for table in tables
        ]
        max_mtime = max(path.stat().st_mtime for path, _ in files)
        if not rebuild and all(t.exists() and t.stat().st_mtime >= max_mtime for t in targets):
            stats.files_skipped += len(files)
            stats.partitions_skipped += 1
            continue
        collected: dict[str, list[dict]] = {t: [] for t in tables}
        parsed_here = 0
        for path, captured_at in files:
            try:
                data = gzip.decompress(path.read_bytes())
                rows, _ = _parse_file(data, feed_key, captured_at)
            except (OSError, EOFError, zlib.error, DecodeError) as exc:
                # Corrupt/partial archive file: count it and keep going.
                stats.errors += 1
                if len(stats.error_messages) < 20:
                    stats.error_messages.append(f"{path}: {type(exc).__name__}: {exc}")
                continue
            parsed_here += 1
            for table in tables:
                collected[table].extend(rows[table])
        for table, target in zip(tables, targets, strict=True):
            _write_partition(collected[table], SCHEMAS[table], target)
            stats.rows_written[table] = stats.rows_written.get(table, 0) + len(collected[table])
        stats.files_parsed += parsed_here
        stats.partitions_written += 1
    return stats


def create_rt_views(
    db_path: Path = config.RT_DB_PATH, parquet_dir: Path = config.RT_PARQUET_DIR
) -> list[str]:
    """Expose every RT table present in Parquet as a DuckDB view."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(db_path.as_posix())
    created: list[str] = []
    for table in SCHEMAS:
        table_dir = parquet_dir / table
        if not table_dir.exists() or not any(table_dir.rglob("*.parquet")):
            continue
        glob = table_dir.resolve().as_posix() + "/**/*.parquet"
        con.execute(
            f"""CREATE OR REPLACE VIEW {table} AS
                SELECT * FROM read_parquet(
                    '{glob}', hive_partitioning=true, union_by_name=true,
                    hive_types={{'feed_key': VARCHAR, 'capture_date': VARCHAR}}
                )"""
        )
        created.append(table)
    con.close()
    return created
