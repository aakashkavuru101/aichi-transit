"""Shared synthetic GTFS fixtures for offline tool/agent/benchmark tests."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

FEED_KEY = "testcity__bus"
VERSION_A = "aaaaaaaaaaaa"
VERSION_B = "bbbbbbbbbbbb"

# 2026-12-01 is a Tuesday; 2026-12-02 Wednesday (regular service removed, special added).
SERVICE_DATE = "2026-12-01"
EXCEPTION_DATE = "2026-12-02"


def _files(
    stop2_name: str = "市役所",
    extra_stop: bool = False,
    duplicate_stop: bool = False,
) -> dict[str, str]:
    stops_extra = "S4,新停留所,35.03,136.88,0\n" if extra_stop else ""
    if duplicate_stop:
        stops_extra += "S5,テスト駅,35.04,136.90,0\n"
    return {
        "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\n"
        "1,テスト市,https://example.jp,Asia/Tokyo\n",
        "stops.txt": "stop_id,stop_name,stop_lat,stop_lon,location_type\n"
        "S1,テスト駅,35.0,136.86,0\n"
        f"S2,{stop2_name},35.01,136.87,0\n"
        "S3,公園,35.02,136.89,0\n" + stops_extra,
        "routes.txt": "route_id,route_short_name,route_long_name,route_type\nR1,1,テスト線,3\n",
        "trips.txt": "route_id,service_id,trip_id,trip_headsign\n"
        "R1,平日,T1,市役所行\n"
        "R1,平日,T2,市役所行\n"
        "R1,臨時,T3,テスト駅行\n",
        "stop_times.txt": "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
        "T1,07:00:00,07:00:00,S1,1\n"
        "T1,07:15:00,07:15:00,S2,2\n"
        "T1,07:30:00,07:30:00,S3,3\n"
        "T2,25:10:00,25:10:00,S1,1\n"
        "T2,25:25:00,25:25:00,S2,2\n"
        "T2,25:40:00,25:40:00,S3,3\n"
        "T3,08:00:00,08:00:00,S2,1\n"
        "T3,08:10:00,08:10:00,S3,2\n"
        "T3,08:20:00,08:20:00,S1,3\n",
        "calendar.txt": "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,"
        "start_date,end_date\n"
        "平日,1,1,1,1,1,1,1,20261201,20261231\n"
        "臨時,0,0,0,0,0,0,0,20261201,20261231\n",
        "calendar_dates.txt": "service_id,date,exception_type\n"
        f"平日,{EXCEPTION_DATE.replace('-', '')},2\n"
        f"臨時,{EXCEPTION_DATE.replace('-', '')},1\n",
    }


def zip_bytes(
    *,
    stop2_name: str = "市役所",
    extra_stop: bool = False,
    duplicate_stop: bool = False,
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, text in _files(stop2_name, extra_stop, duplicate_stop).items():
            zf.writestr(name, text.encode("utf-8"))
    return buf.getvalue()


def write_zip(path: Path, **kwargs) -> Path:
    path.write_bytes(zip_bytes(**kwargs))
    return path


def build_db(
    tmp_path: Path,
    *,
    stop2_name: str = "市役所",
    extra_stop: bool = False,
    duplicate_stop: bool = False,
    version: str = VERSION_A,
):
    """Load one synthetic feed version and create all views (static + typed)."""
    from aichi_transit.load import create_views, load_zip, record_version

    parquet = tmp_path / "parquet"
    db = tmp_path / "aichi.duckdb"
    zip_path = write_zip(
        tmp_path / f"{version}.zip",
        stop2_name=stop2_name,
        extra_stop=extra_stop,
        duplicate_stop=duplicate_stop,
    )
    load_zip(zip_path, FEED_KEY, parquet)
    record_version(FEED_KEY, version, "current", "x", db)
    create_views(db, parquet)
    # Allow callers to reuse config-based helpers by pointing at this DB.
    return db, parquet, zip_path
