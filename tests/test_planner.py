"""Offline tests for the time-dependent journey planner (synthetic feeds only)."""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import polars as pl
import pytest

from aichi_transit.agent.planner import (
    format_gtfs_time,
    haversine_m,
    parse_gtfs_time,
    plan_journey,
    walking_neighbors,
)
from aichi_transit.load import create_views, load_zip, record_version
from tests.helpers import FEED_KEY, SERVICE_DATE, build_db

FEED2 = "othercity__bus"
VERSION2 = "cccccccccccc"
TRANSIT_LEG_KEYS = {
    "type",
    "feed_key",
    "trip_id",
    "route_id",
    "route_short_name",
    "route_long_name",
    "from_feed_key",
    "from_stop_id",
    "from_stop_name",
    "to_feed_key",
    "to_stop_id",
    "to_stop_name",
    "departure_time",
    "arrival_time",
    "departure_sec",
    "arrival_sec",
}
WALK_LEG_KEYS = {
    "type",
    "from_feed_key",
    "from_stop_id",
    "from_stop_name",
    "to_feed_key",
    "to_stop_id",
    "to_stop_name",
    "distance_m",
    "walk_sec",
    "departure_time",
    "departure_sec",
    "arrival_time",
    "arrival_sec",
}
ITINERARY_KEYS = {
    "departure_time",
    "arrival_time",
    "departure_sec",
    "arrival_sec",
    "total_minutes",
    "transfers",
    "legs",
}


def _add_second_feed(tmp_path: Path, db_path: Path, parquet_dir: Path) -> None:
    """Add a second synthetic feed with an X2 stop near S2 (7 m, same name 市役所)."""
    files = {
        "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\n"
        "2,別市,https://example.jp,Asia/Tokyo\n",
        "stops.txt": "stop_id,stop_name,stop_lat,stop_lon,location_type\n"
        "X2,市役所,35.01005,136.87005,0\n"
        "X3,病院,35.03,136.90,0\n",
        "routes.txt": "route_id,route_short_name,route_long_name,route_type\nR2,2,連絡線,3\n",
        "trips.txt": "route_id,service_id,trip_id,trip_headsign\n"
        "R2,平日,U3,病院行\n"
        "R2,平日,U2,病院行\n",
        "stop_times.txt": "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
        "U3,07:16:00,07:16:00,X2,1\n"
        "U3,07:45:00,07:45:00,X3,2\n"
        "U2,07:20:00,07:20:00,X2,1\n"
        "U2,07:50:00,07:50:00,X3,2\n",
        "calendar.txt": "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,"
        "start_date,end_date\n"
        "平日,1,1,1,1,1,1,1,20261201,20261231\n",
        "calendar_dates.txt": "service_id,date,exception_type\n平日,20261202,2\n",
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, text in files.items():
            zf.writestr(name, text.encode("utf-8"))
    zip_path = tmp_path / f"{VERSION2}.zip"
    zip_path.write_bytes(buf.getvalue())
    load_zip(zip_path, FEED2, parquet_dir)
    record_version(FEED2, VERSION2, "current", "x", db_path)
    create_views(db_path, parquet_dir)


def test_parse_and_format_gtfs_time():
    assert parse_gtfs_time("00:00") == 0
    assert parse_gtfs_time("07:00") == 25200
    assert parse_gtfs_time("25:10:00") == 90600
    assert parse_gtfs_time("25:40:00") == 92400
    assert format_gtfs_time(0) == "00:00:00"
    assert format_gtfs_time(25200) == "07:00:00"
    assert format_gtfs_time(90600) == "25:10:00"
    assert format_gtfs_time(92400) == "25:40:00"
    for bad in ("7:5", "25:60", "", "abc", "07:00:60"):
        with pytest.raises(ValueError):
            parse_gtfs_time(bad)
    with pytest.raises(ValueError):
        format_gtfs_time(-1)


def test_haversine_m():
    assert haversine_m(35.0, 136.86, 35.0, 136.86) == 0.0
    # One degree of latitude is about 111.2 km on the mean Earth radius.
    assert haversine_m(35.0, 136.86, 36.0, 136.86) == pytest.approx(111_195, rel=1e-3)
    assert haversine_m(35.0, 136.86, 35.01, 136.87) == pytest.approx(
        haversine_m(35.01, 136.87, 35.0, 136.86)
    )


def _sample_stops() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "feed_key": ["f", "f", "f", "g", "g", "g", "g"],
            "stop_id": ["a", "b", "c", "d", "e", "f2", "g2"],
            "stop_name": [" 市役所 ", "市役所", "公園", "市役所", "遠い公園", "Park", "ＰＡＲＫ"],
            "stop_lat": [35.0, 35.0, 35.0, 35.01, 35.05, 35.02, 35.02],
            "stop_lon": [136.86, 136.86, 136.8605, 136.86, 136.86, 136.88, 136.88],
        }
    )


def test_walking_neighbors_same_name_proximity_radius_and_dedupe():
    stops = _sample_stops()
    links = walking_neighbors(stops, max_walk_m=400.0, walk_speed_m_per_min=80.0)
    pairs = {
        (
            (link["from_feed_key"], link["from_stop_id"]),
            (link["to_feed_key"], link["to_stop_id"]),
        )
        for link in links
    }
    # a-b (same coords, same name), a-c and b-c (~45.6 m), a-d and b-d (same name
    # across feeds but ~1.1 km away), f2-g2 (NFKC + casefold + fullwidth match).
    assert pairs == {
        (("f", "a"), ("f", "b")),
        (("f", "a"), ("f", "c")),
        (("f", "b"), ("f", "c")),
        (("f", "a"), ("g", "d")),
        (("f", "b"), ("g", "d")),
        (("g", "f2"), ("g", "g2")),
    }
    assert len(links) == len(pairs) == 6

    by_pair = {
        (
            (link["from_feed_key"], link["from_stop_id"]),
            (link["to_feed_key"], link["to_stop_id"]),
        ): link
        for link in links
    }
    zero = by_pair[(("f", "a"), ("f", "b"))]
    assert zero["distance_m"] == pytest.approx(0.0, abs=1e-6)
    assert zero["walk_sec"] == 0
    near = by_pair[(("f", "a"), ("f", "c"))]
    assert 40 < near["distance_m"] < 50
    assert near["walk_sec"] == round(near["distance_m"] / 80.0 * 60.0)
    # Same-name links are kept even when farther than max_walk_m; the planner only
    # treats links within max_walk_m as walkable transfers.
    far_same_name = by_pair[(("f", "a"), ("g", "d"))]
    assert far_same_name["distance_m"] > 400.0
    assert far_same_name["walk_sec"] == round(far_same_name["distance_m"] / 80.0 * 60.0)
    # e is >400 m from every differently named stop and has a unique name.
    assert all((("g", "e") not in pair[0] and ("g", "e") not in pair[1]) for pair in pairs)


def test_walking_neighbors_same_name_flag_and_radius():
    stops = _sample_stops()

    def pair_set(links: list[dict]) -> set[tuple[tuple[str, str], tuple[str, str]]]:
        return {
            (
                (link["from_feed_key"], link["from_stop_id"]),
                (link["to_feed_key"], link["to_stop_id"]),
            )
            for link in links
        }

    # A 40 m radius drops the ~45.6 m proximity links a-c/b-c; coincident stops stay linked.
    no_names = walking_neighbors(stops, max_walk_m=40.0, walk_speed_m_per_min=80.0, same_name=False)
    assert pair_set(no_names) == {(("f", "a"), ("f", "b")), (("g", "f2"), ("g", "g2"))}

    # With same-name matching, the far same-name pairs a-d/b-d return even beyond the radius.
    with_names = walking_neighbors(
        stops, max_walk_m=40.0, walk_speed_m_per_min=80.0, same_name=True
    )
    assert pair_set(with_names) == {
        (("f", "a"), ("f", "b")),
        (("f", "a"), ("g", "d")),
        (("f", "b"), ("g", "d")),
        (("g", "f2"), ("g", "g2")),
    }


def test_walking_neighbors_handles_many_stops_quickly():
    n = 5790
    lats = [35.0 + (i // 100) * 0.002 for i in range(n)]
    lons = [136.8 + (i % 100) * 0.002 for i in range(n)]
    stops = pl.DataFrame(
        {
            "feed_key": ["bulk__bus"] * n,
            "stop_id": [f"S{i}" for i in range(n)],
            "stop_name": [f"停留所{i}" for i in range(n)],
            "stop_lat": lats,
            "stop_lon": lons,
        }
    )
    started = time.perf_counter()
    links = walking_neighbors(stops, max_walk_m=400.0, walk_speed_m_per_min=80.0)
    elapsed = time.perf_counter() - started
    assert elapsed < 2.0
    assert links
    assert all(link["distance_m"] <= 400.0 for link in links)


def test_plan_direct_trip_with_24h_times(tmp_path):
    db_path, _parquet, _zip = build_db(tmp_path)
    result = plan_journey(
        db_path, FEED_KEY, "S1", FEED_KEY, "S3", SERVICE_DATE, depart_after="06:00"
    )
    assert result["found"] is True
    first = result["itineraries"][0]
    assert set(first) == ITINERARY_KEYS
    assert first["departure_time"] == "07:00:00"
    assert first["arrival_time"] == "07:30:00"
    assert first["departure_sec"] == 25200
    assert first["arrival_sec"] == 27000
    assert first["total_minutes"] == 30
    assert first["transfers"] == 0
    assert len(first["legs"]) == 1
    leg = first["legs"][0]
    assert set(leg) == TRANSIT_LEG_KEYS
    assert leg["type"] == "transit"
    assert leg["feed_key"] == FEED_KEY
    assert leg["trip_id"] == "T1"
    assert leg["route_id"] == "R1"
    assert leg["route_short_name"] == "1"
    assert leg["route_long_name"] == "テスト線"
    assert leg["from_feed_key"] == FEED_KEY
    assert leg["from_stop_id"] == "S1"
    assert leg["from_stop_name"] == "テスト駅"
    assert leg["to_feed_key"] == FEED_KEY
    assert leg["to_stop_id"] == "S3"
    assert leg["to_stop_name"] == "公園"
    assert leg["departure_time"] == "07:00:00"
    assert leg["arrival_time"] == "07:30:00"
    assert leg["departure_sec"] == 25200
    assert leg["arrival_sec"] == 27000
    # Itineraries are ordered by arrival time; direct T2 arrives at 25:40.
    assert [it["arrival_sec"] for it in result["itineraries"]] == sorted(
        it["arrival_sec"] for it in result["itineraries"]
    )
    assert result["itineraries"][1]["legs"][0]["trip_id"] == "T2"

    later = plan_journey(
        db_path, FEED_KEY, "S1", FEED_KEY, "S3", SERVICE_DATE, depart_after="07:01"
    )
    assert later["found"] is True
    assert len(later["itineraries"]) == 1
    t2 = later["itineraries"][0]
    assert t2["departure_time"] == "25:10:00"
    assert t2["arrival_time"] == "25:40:00"
    assert t2["departure_sec"] == 90600
    assert t2["arrival_sec"] == 92400
    assert t2["total_minutes"] == 30
    assert t2["transfers"] == 0
    assert len(t2["legs"]) == 1
    assert t2["legs"][0]["trip_id"] == "T2"
    assert t2["legs"][0]["departure_time"] == "25:10:00"
    assert t2["legs"][0]["arrival_time"] == "25:40:00"
    assert t2["legs"][0]["departure_sec"] == 90600
    assert t2["legs"][0]["arrival_sec"] == 92400

    # Departing exactly at 07:00 is inclusive.
    at_seven = plan_journey(
        db_path, FEED_KEY, "S1", FEED_KEY, "S3", SERVICE_DATE, depart_after="07:00"
    )
    assert at_seven["itineraries"][0]["legs"][0]["trip_id"] == "T1"
    # max_results limits the number of returned itineraries.
    one = plan_journey(
        db_path,
        FEED_KEY,
        "S1",
        FEED_KEY,
        "S3",
        SERVICE_DATE,
        depart_after="06:00",
        max_results=1,
    )
    assert len(one["itineraries"]) == 1


def test_plan_resolves_stop_names_and_service_date(tmp_path):
    db_path, _parquet, _zip = build_db(tmp_path)
    to_s2 = plan_journey(db_path, FEED_KEY, "S1", FEED_KEY, "S2", SERVICE_DATE, "06:00")
    leg = to_s2["itineraries"][0]["legs"][0]
    assert leg["to_stop_name"] == "市役所"
    assert leg["arrival_time"] == "07:15:00"
    assert to_s2["itineraries"][0]["total_minutes"] == 15

    from_s2 = plan_journey(db_path, FEED_KEY, "S2", FEED_KEY, "S3", SERVICE_DATE, "07:00")
    leg = from_s2["itineraries"][0]["legs"][0]
    assert leg["from_stop_name"] == "市役所"
    assert leg["to_stop_name"] == "公園"

    # 2026-12-02 removes regular service and adds only T3 (S2 -> S3 08:00 -> 08:10).
    exception_day = plan_journey(
        db_path, FEED_KEY, "S2", FEED_KEY, "S3", "2026-12-02", depart_after="07:00"
    )
    assert exception_day["found"] is True
    assert exception_day["itineraries"][0]["legs"][0]["trip_id"] == "T3"
    assert exception_day["itineraries"][0]["departure_time"] == "08:00:00"
    assert exception_day["itineraries"][0]["arrival_time"] == "08:10:00"
    no_service = plan_journey(
        db_path, FEED_KEY, "S1", FEED_KEY, "S3", "2026-12-02", depart_after="06:00"
    )
    assert no_service == {"found": False, "itineraries": []}


def test_plan_no_journey_cases(tmp_path):
    db_path, _parquet, _zip = build_db(tmp_path)
    after_end = plan_journey(
        db_path, FEED_KEY, "S1", FEED_KEY, "S3", SERVICE_DATE, depart_after="26:00"
    )
    assert after_end == {"found": False, "itineraries": []}
    # Same origin and destination yields no journey in the exact-stop model.
    same = plan_journey(db_path, FEED_KEY, "S1", FEED_KEY, "S1", SERVICE_DATE, "06:00")
    assert same == {"found": False, "itineraries": []}
    # Destination is only served as an earlier stop on T1 (no later departure reaches S1).
    unreachable = plan_journey(db_path, FEED_KEY, "S3", FEED_KEY, "S1", SERVICE_DATE, "06:00")
    assert unreachable == {"found": False, "itineraries": []}
    # max_transfers=0 still finds direct trips.
    direct_only = plan_journey(
        db_path, FEED_KEY, "S1", FEED_KEY, "S3", SERVICE_DATE, "06:00", max_transfers=0
    )
    assert direct_only["found"] is True
    assert direct_only["itineraries"][0]["legs"][0]["trip_id"] == "T1"


def test_plan_invalid_inputs_raise_value_error(tmp_path):
    db_path, _parquet, _zip = build_db(tmp_path)
    bad_dates = ["2026-13-01", "12/01/2026", "", "2026-12-01T00:00:00"]
    for bad_date in bad_dates:
        with pytest.raises(ValueError):
            plan_journey(db_path, FEED_KEY, "S1", FEED_KEY, "S3", bad_date)
    bad_times = ["25:99", "not-a-time", "", "7:5"]
    for bad_time in bad_times:
        with pytest.raises(ValueError):
            plan_journey(
                db_path, FEED_KEY, "S1", FEED_KEY, "S3", SERVICE_DATE, depart_after=bad_time
            )
    with pytest.raises(ValueError, match="origin"):
        plan_journey(db_path, FEED_KEY, "NOPE", FEED_KEY, "S3", SERVICE_DATE)
    with pytest.raises(ValueError, match="origin"):
        plan_journey(db_path, "missing__feed", "S1", FEED_KEY, "S3", SERVICE_DATE)
    with pytest.raises(ValueError, match="destination"):
        plan_journey(db_path, FEED_KEY, "S1", FEED_KEY, "NOPE", SERVICE_DATE)
    with pytest.raises(ValueError):
        plan_journey(db_path, FEED_KEY, "S1", FEED_KEY, "S3", SERVICE_DATE, max_transfers=-1)
    with pytest.raises(ValueError):
        plan_journey(db_path, FEED_KEY, "S1", FEED_KEY, "S3", SERVICE_DATE, max_results=0)
    with pytest.raises(ValueError):
        plan_journey(db_path, FEED_KEY, "S1", FEED_KEY, "S3", SERVICE_DATE, max_walk_m=-10)
    with pytest.raises(ValueError):
        plan_journey(db_path, FEED_KEY, "S1", FEED_KEY, "S3", SERVICE_DATE, walk_speed_m_per_min=0)
    with pytest.raises(ValueError):
        plan_journey(db_path, FEED_KEY, "S1", FEED_KEY, "S3", SERVICE_DATE, transfer_buffer_sec=-1)
    with pytest.raises(FileNotFoundError):
        plan_journey(tmp_path / "missing.duckdb", FEED_KEY, "S1", FEED_KEY, "S3", SERVICE_DATE)


def test_plan_one_transfer_with_walking_and_buffer(tmp_path):
    db_path, parquet, _zip = build_db(tmp_path)
    _add_second_feed(tmp_path, db_path, parquet)

    result = plan_journey(
        db_path,
        FEED_KEY,
        "S1",
        FEED2,
        "X3",
        SERVICE_DATE,
        depart_after="06:00",
        max_transfers=1,
    )
    assert result["found"] is True
    assert len(result["itineraries"]) == 1
    itinerary = result["itineraries"][0]
    assert set(itinerary) == ITINERARY_KEYS
    assert itinerary["departure_time"] == "07:00:00"
    assert itinerary["arrival_time"] == "07:50:00"
    assert itinerary["departure_sec"] == 25200
    assert itinerary["arrival_sec"] == 28200
    assert itinerary["total_minutes"] == 50
    assert itinerary["transfers"] == 1
    assert [leg["type"] for leg in itinerary["legs"]] == ["transit", "walk", "transit"]

    first, walk, second = itinerary["legs"]
    assert set(first) == TRANSIT_LEG_KEYS
    assert first["trip_id"] == "T1"
    assert first["to_feed_key"] == FEED_KEY
    assert first["to_stop_id"] == "S2"
    assert first["to_stop_name"] == "市役所"
    assert first["arrival_sec"] == 26100

    assert set(walk) == WALK_LEG_KEYS
    assert walk["from_feed_key"] == FEED_KEY
    assert walk["from_stop_id"] == "S2"
    assert walk["from_stop_name"] == "市役所"
    assert walk["to_feed_key"] == FEED2
    assert walk["to_stop_id"] == "X2"
    assert walk["to_stop_name"] == "市役所"
    assert 0 < walk["distance_m"] < 20
    assert walk["walk_sec"] == round(walk["distance_m"] / 80.0 * 60.0)
    assert walk["departure_sec"] == 26100
    assert walk["arrival_sec"] == 26100 + walk["walk_sec"]
    assert walk["departure_time"] == "07:15:00"
    assert walk["arrival_time"] == format_gtfs_time(walk["arrival_sec"])

    assert set(second) == TRANSIT_LEG_KEYS
    assert second["feed_key"] == FEED2
    assert second["trip_id"] == "U2"
    assert second["route_id"] == "R2"
    assert second["route_short_name"] == "2"
    assert second["route_long_name"] == "連絡線"
    assert second["from_stop_id"] == "X2"
    assert second["from_stop_name"] == "市役所"
    assert second["to_stop_id"] == "X3"
    assert second["to_stop_name"] == "病院"
    assert second["departure_sec"] == 26400
    assert second["arrival_sec"] == 28200

    # U3 departs at 07:16:00 (26160 s). Walking arrives at 07:15:00 + walk_sec (~07:15:05),
    # so with the 60 s transfer buffer U3 is missed and U2 at 07:20 is taken instead.
    assert walk["arrival_sec"] + 60 > 26160
    assert walk["arrival_sec"] + 60 <= 26400

    # With no transfer buffer, U3 at 07:16 is catchable and arrives earlier (07:45).
    no_buffer = plan_journey(
        db_path,
        FEED_KEY,
        "S1",
        FEED2,
        "X3",
        SERVICE_DATE,
        depart_after="06:00",
        max_transfers=1,
        transfer_buffer_sec=0,
    )
    assert no_buffer["found"] is True
    assert len(no_buffer["itineraries"]) == 2
    assert no_buffer["itineraries"][0]["legs"][-1]["trip_id"] == "U3"
    assert no_buffer["itineraries"][0]["arrival_time"] == "07:45:00"
    assert no_buffer["itineraries"][1]["legs"][-1]["trip_id"] == "U2"
    assert no_buffer["itineraries"][1]["arrival_time"] == "07:50:00"

    # No transfers allowed: no direct trip reaches X3.
    no_transfers = plan_journey(
        db_path,
        FEED_KEY,
        "S1",
        FEED2,
        "X3",
        SERVICE_DATE,
        depart_after="06:00",
        max_transfers=0,
    )
    assert no_transfers == {"found": False, "itineraries": []}
