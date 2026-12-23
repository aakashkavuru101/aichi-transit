"""Offline tests for typed static views (times, calendar expansion)."""

from __future__ import annotations

import io
import zipfile

import duckdb

from aichi_transit.load import create_views, load_zip, record_version


def _zip(tmp_path) -> tuple:
    files = {
        "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\n"
        "1,テスト市,https://example.jp,Asia/Tokyo\n",
        "stops.txt": "stop_id,stop_name,stop_lat,stop_lon,location_type\n"
        "S1,テスト駅,35.0,136.86,0\n",
        "routes.txt": "route_id,route_short_name,route_long_name,route_type\nR1,1,テスト線,3\n",
        "trips.txt": "route_id,service_id,trip_id\nR1,S1,T1\n",
        "stop_times.txt": "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
        "T1,07:00:00,07:00:00,S1,1\nT1,25:10:00,25:10:00,S1,2\n",
        "calendar.txt": "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,"
        "start_date,end_date\nS1,1,1,1,1,1,1,1,20261201,20261203\n",
        "calendar_dates.txt": "service_id,date,exception_type\nS1,20261202,2\nS2,20261202,1\n",
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, text in files.items():
            zf.writestr(name, text.encode("utf-8"))
    zip_path = tmp_path / "aaaaaaaaaaaa.zip"
    zip_path.write_bytes(buf.getvalue())
    return zip_path


def test_typed_views_parse_times_and_expand_calendar(tmp_path):
    parquet, db = tmp_path / "parquet", tmp_path / "t.duckdb"
    zip_path = _zip(tmp_path)
    load_zip(zip_path, "f__x", parquet)
    record_version("f__x", "aaaaaaaaaaaa", "current", "x", db)
    tables = create_views(db, parquet)
    assert {"stops", "routes", "trips", "stop_times", "calendar"} <= set(tables)

    con = duckdb.connect(db.as_posix(), read_only=True)
    secs = con.execute(
        "SELECT arrival_time, arrival_sec FROM stop_times_typed ORDER BY stop_sequence"
    ).fetchall()
    assert secs == [("07:00:00", 25200), ("25:10:00", 90600)]

    lat, lon = con.execute("SELECT lat, lon FROM stops_typed").fetchone()
    assert (lat, lon) == (35.0, 136.86)

    rows = con.execute(
        "SELECT service_date, service_id FROM service_active_dates "
        "ORDER BY service_date, service_id"
    ).fetchall()
    dates = {r[0].isoformat(): r[1] for r in rows}
    assert dates["2026-12-01"] == "S1"
    assert dates["2026-12-02"] == "S2"  # S1 removed by exception, S2 added
    assert dates["2026-12-03"] == "S1"
    con.close()
