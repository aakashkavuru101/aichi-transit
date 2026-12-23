"""Offline tests for agent tools against a synthetic GTFS-JP feed."""

from __future__ import annotations

import json

import pytest

from aichi_transit.agent.tools import (
    departures_at_stop,
    dispatch,
    execute_tool,
    feed_diff,
    find_trips,
    format_gtfs_time,
    list_feeds,
    list_routes,
    parse_gtfs_time,
    plan_journey,
    query_sql,
    search_stops,
    trip_stops,
)
from aichi_transit.catalog import Feed, record_feeds
from aichi_transit.load import create_views, load_zip, record_version
from tests.helpers import (
    EXCEPTION_DATE,
    FEED_KEY,
    SERVICE_DATE,
    VERSION_A,
    VERSION_B,
    build_db,
    write_zip,
)


@pytest.fixture()
def db(tmp_path):
    db_path, _, _ = build_db(tmp_path)
    return db_path


def test_time_helpers_allow_past_midnight():
    assert parse_gtfs_time("07:00") == 25200
    assert parse_gtfs_time("25:10:00") == 90600
    assert format_gtfs_time(90600) == "25:10:00"
    with pytest.raises(ValueError):
        parse_gtfs_time("7:60")
    with pytest.raises(ValueError):
        parse_gtfs_time("noon")


def test_list_feeds_fallback_and_metadata(tmp_path):
    db_path, _, _ = build_db(tmp_path)
    fallback = list_feeds(db_path=db_path)
    assert [f["feed_key"] for f in fallback] == [FEED_KEY]

    feed = Feed(
        organization_id="testcity",
        organization_name="テスト市",
        feed_id="bus",
        feed_name="テストバス",
        feed_pref_id=23,
        feed_license="CC BY 4.0",
    )
    record_feeds([feed], db_path)
    rows = list_feeds(db_path=db_path)
    assert rows[0]["feed_key"] == FEED_KEY
    assert rows[0]["organization_name"] == "テスト市"
    assert rows[0]["feed_license"] == "CC BY 4.0"
    assert rows[0]["versions"] == [{"version": VERSION_A, "rid": "current"}]


def test_search_stops_by_name_and_id(db):
    found = search_stops("市役所", db_path=db)
    assert len(found) == 1
    assert found[0]["stop_id"] == "S2"
    assert found[0]["stop_name"] == "市役所"
    assert found[0]["stop_lat"] == pytest.approx(35.01)
    assert found[0]["stop_lon"] == pytest.approx(136.87)

    exact = search_stops("s1", db_path=db)
    assert [r["stop_id"] for r in exact] == ["S1"]
    assert search_stops("市役所", feed_key="other__feed", db_path=db) == []
    with pytest.raises(ValueError):
        search_stops("  ", db_path=db)


def test_list_routes_and_trip_count(db):
    routes = list_routes(FEED_KEY, db_path=db)
    assert routes == [
        {
            "feed_key": FEED_KEY,
            "route_id": "R1",
            "route_short_name": "1",
            "route_long_name": "テスト線",
            "route_type": 3,
            "trip_count": 3,
        }
    ]
    assert list_routes(FEED_KEY, query="存在しない", db_path=db) == []


def test_departures_respect_service_date_and_after_time(db):
    result = departures_at_stop(
        FEED_KEY, "S1", service_date=SERVICE_DATE, after_time="06:30", db_path=db
    )
    assert result["service_date"] == SERVICE_DATE
    deps = result["departures"]
    assert [d["trip_id"] for d in deps] == ["T1", "T2"]
    assert [d["departure_time"] for d in deps] == ["07:00:00", "25:10:00"]
    assert [d["departure_sec"] for d in deps] == [25200, 90600]
    assert deps[0]["route_short_name"] == "1"
    assert deps[0]["stop_name"] == "テスト駅"

    late = departures_at_stop(
        FEED_KEY, "S1", service_date=SERVICE_DATE, after_time="24:00", db_path=db
    )
    assert [d["trip_id"] for d in late["departures"]] == ["T2"]

    # Regular service removed on 2026-12-02; special T3 runs and departs S1 at 08:20.
    exception = departures_at_stop(
        FEED_KEY, "S1", service_date=EXCEPTION_DATE, after_time="07:00", db_path=db
    )
    assert [(d["trip_id"], d["departure_time"]) for d in exception["departures"]] == [
        ("T3", "08:20:00")
    ]
    with pytest.raises(ValueError):
        departures_at_stop(FEED_KEY, "S1", service_date="2026/12/01", db_path=db)


def test_find_trips_orders_stops_and_computes_travel_minutes(db):
    result = find_trips(
        FEED_KEY,
        "S1",
        "S2",
        service_date=SERVICE_DATE,
        after_time="06:00",
        db_path=db,
    )
    trips = result["trips"]
    assert [t["trip_id"] for t in trips] == ["T1", "T2"]
    assert trips[0]["departure_time"] == "07:00:00"
    assert trips[0]["arrival_time"] == "07:15:00"
    assert trips[0]["travel_minutes"] == 15.0
    assert trips[0]["from_stop_name"] == "テスト駅"
    assert trips[0]["to_stop_name"] == "市役所"
    assert trips[1]["departure_time"] == "25:10:00"

    # Reversed direction should not use T1/T2 (stops are ordered wrong way).
    reverse = find_trips(FEED_KEY, "S2", "S1", service_date=SERVICE_DATE, db_path=db)
    assert reverse["trips"] == []

    exception = find_trips(
        FEED_KEY, "S2", "S1", service_date=EXCEPTION_DATE, after_time="07:00", db_path=db
    )
    assert [(t["trip_id"], t["travel_minutes"]) for t in exception["trips"]] == [("T3", 20.0)]


def test_trip_stops_and_unknown_trip(db):
    result = trip_stops(FEED_KEY, "T1", db_path=db)
    assert result["route_id"] == "R1"
    assert [s["stop_id"] for s in result["stops"]] == ["S1", "S2", "S3"]
    assert [s["stop_name"] for s in result["stops"]] == ["テスト駅", "市役所", "公園"]
    assert result["stops"][1]["departure_time"] == "07:15:00"
    with pytest.raises(ValueError):
        trip_stops(FEED_KEY, "NOPE", db_path=db)


def test_feed_diff_detects_renamed_and_added_stops(tmp_path):
    parquet = tmp_path / "parquet"
    db_path = tmp_path / "aichi.duckdb"
    old = write_zip(tmp_path / f"{VERSION_A}.zip")
    new = write_zip(tmp_path / f"{VERSION_B}.zip", stop2_name="新市役所", extra_stop=True)
    load_zip(old, FEED_KEY, parquet)
    load_zip(new, FEED_KEY, parquet)
    record_version(FEED_KEY, VERSION_A, "prev_1", "x", db_path)
    record_version(FEED_KEY, VERSION_B, "current", "y", db_path)
    create_views(db_path, parquet)

    diff = feed_diff(FEED_KEY, VERSION_A, VERSION_B, db_path=db_path)
    assert diff["counts"]["stops"] == {"a": 3, "b": 4}
    assert diff["stops"]["added"] == ["S4"]
    assert diff["stops"]["removed"] == []
    assert diff["stops"]["renamed"] == [{"stop_id": "S2", "name_a": "市役所", "name_b": "新市役所"}]
    assert diff["stops"]["added_count"] == 1 and diff["stops"]["truncated"] is False

    feed = Feed(
        organization_id="testcity",
        organization_name="テスト市",
        feed_id="bus",
        feed_name="テストバス",
        feed_pref_id=23,
    )
    record_feeds([feed], db_path)
    by_name = feed_diff("テスト市", VERSION_A, VERSION_B, db_path=db_path)
    assert by_name["feed_key"] == FEED_KEY
    assert by_name["stops"]["added"] == ["S4"]

    with pytest.raises(ValueError, match="available"):
        feed_diff(FEED_KEY, VERSION_A, "ffffffffffff", db_path=db_path)


def _record_test_feed(db_path, **overrides):
    feed = Feed(
        organization_id="testcity",
        organization_name="テスト市",
        feed_id="bus",
        feed_name="テストバス",
        feed_pref_id=23,
        feed_license="CC BY 4.0",
        **overrides,
    )
    record_feeds([feed], db_path)
    return feed


def test_feed_key_resolution_accepts_org_and_feed_names(tmp_path):
    db_path, _, _ = build_db(tmp_path)
    _record_test_feed(db_path)

    for supplied in [
        FEED_KEY,
        "テスト市",
        "テストバス",
        "  テスト市  ",
        "ﾃｽﾄﾊﾞｽ",  # NFKC half-width katakana -> テストバス
        f" {FEED_KEY} ",
    ]:
        routes = list_routes(supplied, db_path=db_path)
        assert [r["feed_key"] for r in routes] == [FEED_KEY]

    assert trip_stops("テスト市", "T1", db_path=db_path)["feed_key"] == FEED_KEY
    deps = departures_at_stop("テストバス", "S1", service_date=SERVICE_DATE, db_path=db_path)
    assert deps["feed_key"] == FEED_KEY
    assert [d["trip_id"] for d in deps["departures"]] == ["T1", "T2"]
    trips = find_trips("テスト市", "S1", "S2", service_date=SERVICE_DATE, db_path=db_path)
    assert trips["feed_key"] == FEED_KEY
    assert [t["trip_id"] for t in trips["trips"]] == ["T1", "T2"]
    assert search_stops("市役所", feed_key="テスト市", db_path=db_path)[0]["stop_id"] == "S2"

    text, is_error = execute_tool("list_routes", {"feed_key": "テストバス"}, db_path=db_path)
    assert is_error is False
    assert json.loads(text)[0]["feed_key"] == FEED_KEY


def test_feed_key_resolution_ambiguous_and_unknown(tmp_path):
    db_path, _, _ = build_db(tmp_path)
    record_feeds(
        [
            Feed(
                organization_id="testcity",
                organization_name="テスト市",
                feed_id="bus",
                feed_name="テストバス",
                feed_pref_id=23,
            ),
            Feed(
                organization_id="testcity",
                organization_name="テスト市",
                feed_id="bus2",
                feed_name="別バス",
                feed_pref_id=23,
            ),
        ],
        db_path,
    )
    with pytest.raises(ValueError, match="ambiguous"):
        list_routes("テスト市", db_path=db_path)
    with pytest.raises(ValueError, match="ambiguous"):
        trip_stops("テスト市", "T1", db_path=db_path)
    # A unique service name still resolves even when the publisher name is ambiguous.
    assert list_routes("テストバス", db_path=db_path)[0]["feed_key"] == FEED_KEY
    assert list_routes(FEED_KEY, db_path=db_path)[0]["feed_key"] == FEED_KEY

    # Unknown canonical-looking keys keep the old empty-result filter behavior.
    assert list_routes("other__feed", db_path=db_path) == []
    assert search_stops("市役所", feed_key="other__feed", db_path=db_path) == []
    # Unknown non-canonical names fail clearly and list candidate feed metadata.
    with pytest.raises(ValueError, match="unknown feed") as info:
        trip_stops("あおい交通", "T1", db_path=db_path)
    message = str(info.value)
    assert FEED_KEY in message and "テスト市" in message and "テストバス" in message
    with pytest.raises(ValueError, match="unknown feed"):
        search_stops("市役所", feed_key="あおい交通", db_path=db_path)
    # Empty/None optional filters still mean "no filter".
    assert search_stops("市役所", feed_key=None, db_path=db_path)
    assert search_stops("市役所", feed_key="", db_path=db_path)


def test_feed_key_resolution_fallback_without_feeds_table(tmp_path):
    db_path, _, _ = build_db(tmp_path)
    assert list_routes(FEED_KEY, db_path=db_path)[0]["feed_key"] == FEED_KEY
    assert list_routes(f" {FEED_KEY} ", db_path=db_path)[0]["feed_key"] == FEED_KEY
    assert search_stops("市役所", feed_key="other__feed", db_path=db_path) == []
    assert trip_stops(FEED_KEY, "T1", db_path=db_path)["feed_key"] == FEED_KEY
    with pytest.raises(ValueError, match="unknown feed") as info:
        list_routes("テスト市", db_path=db_path)
    assert FEED_KEY in str(info.value)


def test_query_sql_guardrails_and_row_cap(db):
    res = query_sql("SELECT count(*) AS n FROM stops_typed", db_path=db)
    assert res["columns"] == ["n"] and res["rows"] == [{"n": 3}]
    assert res["truncated"] is False

    capped = query_sql("SELECT stop_id FROM stops_typed ORDER BY stop_id", db_path=db, max_rows=2)
    assert capped["row_count"] == 2 and capped["truncated"] is True

    for bad in [
        "DROP TABLE stops",
        "SELECT * FROM stops_typed; SELECT 1",
        "SELECT * FROM read_parquet('data/parquet/*.parquet')",
        "WITH x AS (SELECT 1) INSERT INTO feeds VALUES ('x')",
        "",
    ]:
        with pytest.raises(ValueError):
            query_sql(bad, db_path=db)


def test_plan_journey_tool_resolves_feed_names(db):
    feed = Feed(
        organization_id="testcity",
        organization_name="テスト市",
        feed_id="bus",
        feed_name="テストバス",
        feed_pref_id=23,
        feed_license="CC BY 4.0",
    )
    record_feeds([feed], db)
    result = plan_journey(
        "テスト市",
        "S1",
        "テストバス",
        "S3",
        service_date=SERVICE_DATE,
        depart_after="06:00",
        db_path=db,
    )
    assert result["found"] is True
    assert result["itineraries"][0]["legs"][0]["feed_key"] == FEED_KEY


def test_plan_journey_tool_accepts_canonical_key(db):
    result = plan_journey(
        FEED_KEY,
        "S1",
        FEED_KEY,
        "S3",
        service_date=SERVICE_DATE,
        depart_after="06:00",
        db_path=db,
    )
    assert result["found"] is True
    assert result["itineraries"][0]["departure_time"] == "07:00:00"
    assert result["itineraries"][0]["arrival_time"] == "07:30:00"

    text, is_error = execute_tool(
        "plan_journey",
        {
            "from_feed_key": FEED_KEY,
            "from_stop_id": "S1",
            "to_feed_key": FEED_KEY,
            "to_stop_id": "S3",
            "service_date": SERVICE_DATE,
            "depart_after": "06:00",
        },
        db_path=db,
    )
    assert is_error is False
    assert json.loads(text)["found"] is True


def test_execute_tool_returns_json_errors_instead_of_raising(db):
    text, is_error = execute_tool("list_routes", {"feed_key": FEED_KEY}, db_path=db)
    assert is_error is False
    assert json.loads(text)[0]["route_id"] == "R1"

    text, is_error = execute_tool("nope", {}, db_path=db)
    assert is_error is True and "unknown tool" in json.loads(text)["error"]

    text, is_error = execute_tool(
        "search_stops", {"query": "x"}, db_path=db.parent / "missing.duckdb"
    )
    assert is_error is True and "not found" in json.loads(text)["error"]

    dispatch_result = dispatch("list_feeds", None, db_path=db)
    assert dispatch_result[0]["feed_key"] == FEED_KEY
