"""Offline tests for benchmark v1 categories."""

from __future__ import annotations

from aichi_transit.bench.build_v1 import V1_PAIR_COUNTS, build_benchmark_v1
from aichi_transit.catalog import Feed, record_feeds
from tests.helpers import FEED_KEY, SERVICE_DATE, build_db


def _v1_db(tmp_path):
    db_path, _, _ = build_db(tmp_path, duplicate_stop=True)
    feed = Feed(
        organization_id="testcity",
        organization_name="テスト市",
        feed_id="bus",
        feed_name="テストバス",
        feed_pref_id=23,
        feed_license="CC BY 4.0",
    )
    record_feeds([feed], db_path)
    return db_path


def test_build_benchmark_v1_adds_multi_step_categories_with_code_answers(tmp_path):
    db_path = _v1_db(tmp_path)
    result = build_benchmark_v1(
        db_path=db_path,
        service_date=SERVICE_DATE,
        v0_service_date=SERVICE_DATE,
    )
    items = result.items
    assert len({item["id"] for item in items}) == len(items)
    categories = {item["category"] for item in items}
    assert set(V1_PAIR_COUNTS) <= categories
    assert "feed_count" in categories  # v0 base retained
    assert "route_serve_stop" in categories

    by_category: dict[str, list[dict]] = {}
    for item in items:
        if item["category"] in V1_PAIR_COUNTS:
            by_category.setdefault(item["category"], []).append(item)
    for category in V1_PAIR_COUNTS:
        rows = by_category[category]
        assert len(rows) % 2 == 0
        assert {row["lang"] for row in rows} == {"ja", "en"}
        # Mirrored pair answers/type identical.
        for i in range(0, len(rows), 2):
            assert rows[i]["pair_id"] == rows[i + 1]["pair_id"]
            assert rows[i]["answer"] == rows[i + 1]["answer"]
            assert rows[i]["answer_type"] == rows[i + 1]["answer_type"]
            assert rows[i]["question"] != rows[i + 1]["question"]

    def answers(category: str) -> set:
        return {row["answer"] for row in by_category[category]}

    # Synthetic feed: R1 serves every stop; duplicate テスト駅 has S1+S5;
    # 平日 trips T1/T2 are active 2026-12-01; longest trip has 3 stops;
    # T1/T2 run S1 -> S3, earliest departure 07:00, two trips.
    assert answers("stop_routes_count") == {1}
    assert answers("stops_named_count") == {2}
    assert answers("trips_on_date") == {2}
    assert answers("longest_trip_stop_count") == {3}
    assert answers("earliest_pair_departure") == {"07:00:00"}
    assert answers("stop_pair_trip_count") == {2}
    for category in V1_PAIR_COUNTS:
        for row in by_category[category]:
            assert row["feed_key"] == FEED_KEY
