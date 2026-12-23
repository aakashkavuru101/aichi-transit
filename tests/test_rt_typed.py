"""Offline tests for GTFS-RT protobuf parsing. Feeds are synthetic protobufs."""

from __future__ import annotations

import gzip
from datetime import UTC, datetime

import duckdb
import pytest
from google.transit import gtfs_realtime_pb2 as pb

from aichi_transit.typed.rt import create_rt_views, extract_rt


def _message(with_second_trip: bool = False) -> bytes:
    fm = pb.FeedMessage()
    fm.header.gtfs_realtime_version = "2.0"
    fm.header.timestamp = 1797444037

    e = fm.entity.add()
    e.id = "tu1"
    tu = e.trip_update
    tu.trip.trip_id = "T1"
    tu.trip.route_id = "R1"
    tu.trip.direction_id = 0
    tu.trip.start_date = "20261217"
    tu.trip.start_time = "07:00:00"
    tu.vehicle.id = "V1"
    tu.timestamp = 1797444030
    stu = tu.stop_time_update.add()
    stu.stop_sequence = 1
    stu.stop_id = "S1"
    stu.arrival.delay = 120
    stu.arrival.time = 1797444100
    stu.departure.delay = 180
    stu.departure.time = 1797444160

    if with_second_trip:
        e2 = fm.entity.add()
        e2.id = "tu2"
        tu2 = e2.trip_update
        tu2.trip.trip_id = "T2"
        tu2.trip.route_id = "R1"
        stu2 = tu2.stop_time_update.add()
        stu2.stop_sequence = 1
        stu2.stop_id = "S1"
        stu2.arrival.delay = -30

    v = fm.entity.add()
    v.id = "vp1"
    vp = v.vehicle
    vp.vehicle.id = "V1"
    vp.trip.trip_id = "T1"
    vp.trip.route_id = "R1"
    vp.position.latitude = 35.03
    vp.position.longitude = 136.85
    vp.position.speed = 4.5
    vp.timestamp = 1797444035
    vp.current_status = pb.VehiclePosition.STOPPED_AT
    vp.current_stop_sequence = 1
    vp.stop_id = "S1"

    a = fm.entity.add()
    a.id = "al1"
    al = a.alert
    period = al.active_period.add()
    period.start = 1797444000
    period.end = 1797447600
    ie = al.informed_entity.add()
    ie.route_id = "R1"
    ie.stop_id = "S1"
    al.cause = pb.Alert.Cause.CONSTRUCTION
    al.effect = pb.Alert.Effect.DETOUR
    al.header_text.translation.add(language="en", text="Detour")
    al.header_text.translation.add(language="ja", text="迂回運行")
    return fm.SerializeToString()


def _write_snapshot(raw_dir, feed_key, kind, captured_at, payload=b"not gzip"):
    path = (
        raw_dir
        / feed_key
        / kind
        / captured_at.strftime("%Y-%m-%d")
        / f"{captured_at.strftime('%Y%m%dT%H%M%SZ')}.pb.gz"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as fh:
        fh.write(payload)
    return path


def test_extract_rt_parses_all_tables(tmp_path):
    raw, parquet, db = tmp_path / "raw", tmp_path / "parquet", tmp_path / "rt.duckdb"
    ts = datetime(2026, 12, 17, 3, 4, 5, tzinfo=UTC)
    feed = "chitacity__chita-aiaibus"
    _write_snapshot(raw, feed, "trip_update", ts, _message())
    _write_snapshot(raw, feed, "vehicle_position", ts, _message())
    _write_snapshot(raw, feed, "alert", ts, _message())

    stats = extract_rt(raw, parquet)
    assert stats.files_seen == 3 and stats.files_parsed == 3 and stats.errors == 0
    assert stats.rows_written["rt_trip_updates"] == 1
    assert stats.rows_written["rt_stop_time_updates"] == 1
    assert stats.rows_written["rt_vehicle_positions"] == 1
    assert stats.rows_written["rt_alerts"] == 1

    tables = create_rt_views(db, parquet)
    assert set(tables) == {
        "rt_trip_updates",
        "rt_stop_time_updates",
        "rt_vehicle_positions",
        "rt_alerts",
    }
    con = duckdb.connect(db.as_posix(), read_only=True)
    row = con.execute(
        "SELECT feed_key, captured_at, trip_id, route_id, vehicle_id, trip_timestamp, delay "
        "FROM rt_trip_updates"
    ).fetchone()
    assert row[:6] == (
        feed,
        datetime(2026, 12, 17, 3, 4, 5, tzinfo=UTC),
        "T1",
        "R1",
        "V1",
        1797444030,
    )
    assert row[6] is None  # top-level delay unset

    stu = con.execute(
        "SELECT stop_sequence, stop_id, arrival_delay, arrival_time, departure_delay "
        "FROM rt_stop_time_updates"
    ).fetchone()
    assert stu == (1, "S1", 120, 1797444100, 180)

    vp = con.execute(
        "SELECT latitude, longitude, speed, current_status, position_timestamp, stop_id "
        "FROM rt_vehicle_positions"
    ).fetchone()
    assert vp == (
        pytest.approx(35.03),
        pytest.approx(136.85),
        4.5,
        "STOPPED_AT",
        1797444035,
        "S1",
    )

    alert = con.execute(
        "SELECT cause, effect, header_text, active_periods_json, informed_entities_json "
        "FROM rt_alerts"
    ).fetchone()
    assert alert[0] == "CONSTRUCTION" and alert[1] == "DETOUR"
    assert alert[2] == "迂回運行"
    assert '"start": 1797444000' in alert[3]
    assert '"route_id": "R1"' in alert[4] and '"stop_id": "S1"' in alert[4]
    con.close()


def test_extract_rt_incremental_rewrites_only_changed_partitions(tmp_path):
    raw, parquet = tmp_path / "raw", tmp_path / "parquet"
    ts = datetime(2026, 12, 17, 3, 4, 5, tzinfo=UTC)
    feed = "chitacity__chita-aiaibus"
    _write_snapshot(raw, feed, "trip_update", ts, _message())
    first = extract_rt(raw, parquet)
    assert first.files_parsed == 1 and first.rows_written["rt_trip_updates"] == 1

    # No new input -> whole partition skipped.
    second = extract_rt(raw, parquet)
    assert second.files_parsed == 0 and second.partitions_skipped == 1
    assert second.files_skipped == 1

    # New snapshot later in the same day -> partition rewritten with both trips.
    ts2 = datetime(2026, 12, 17, 3, 5, 5, tzinfo=UTC)
    _write_snapshot(raw, feed, "trip_update", ts2, _message(with_second_trip=True))
    third = extract_rt(raw, parquet)
    assert third.files_parsed == 2 and third.partitions_written == 1
    db = tmp_path / "rt.duckdb"
    create_rt_views(db, parquet)
    con = duckdb.connect(db.as_posix(), read_only=True)
    # 1 from first file + 2 from second file
    assert con.execute("SELECT count(*) FROM rt_trip_updates").fetchone()[0] == 3
    con.close()


def test_extract_rt_tolerates_corrupt_file(tmp_path):
    raw, parquet, db = tmp_path / "raw", tmp_path / "parquet", tmp_path / "rt.duckdb"
    ts = datetime(2026, 12, 17, 3, 4, 5, tzinfo=UTC)
    feed = "chitacity__chita-aiaibus"
    _write_snapshot(raw, feed, "trip_update", datetime(2026, 12, 17, 3, 0, 0, tzinfo=UTC), b"junk")
    path = _write_snapshot(raw, feed, "trip_update", ts, _message())
    # Replace the second file with invalid protobuf after valid gzip compression.
    with gzip.open(path, "wb") as fh:
        fh.write(b"\xff\xff\xff")
    _write_snapshot(
        raw,
        feed,
        "vehicle_position",
        ts,
        _message(),
    )
    stats = extract_rt(raw, parquet)
    assert stats.errors >= 1
    assert stats.error_messages
    assert create_rt_views(db, parquet)
    con = duckdb.connect(db.as_posix(), read_only=True)
    assert con.execute("SELECT count(*) FROM rt_vehicle_positions").fetchone()[0] == 1
    con.close()
