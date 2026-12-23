"""Offline tests for the GTFS-RT raw archive collector.

The mock payloads are synthetic protobuf-like bytes; the catalogue fixture is a
real /feeds?pref=23 subset captured 15 Dec 2026.
"""

from __future__ import annotations

import gzip
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx

from aichi_transit.catalog import parse_feeds
from aichi_transit.collect.gtfs_rt import (
    Target,
    archive_once,
    effective_interval,
    realtime_targets,
    snapshot_path,
)

FIXTURE = Path(__file__).parent / "fixtures" / "feeds_pref23_sample.json"


def _feeds():
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return parse_feeds(payload)


def test_realtime_targets_lists_only_advertised_endpoints():
    targets = realtime_targets(_feeds())
    kinds_by_key: dict[str, set[str]] = {}
    for t in targets:
        kinds_by_key.setdefault(t.feed_key, set()).add(t.kind)
    assert kinds_by_key["chitacity__chita-aiaibus"] == {
        "trip_update",
        "vehicle_position",
        "alert",
    }
    assert "owariasahicity__communitybus" in kinds_by_key
    assert "aichi-miyoshicity__sansanbus" not in kinds_by_key
    assert len(targets) == 6


def test_effective_interval_honours_fastest_advertised_feed():
    feeds = _feeds()
    # Owariasahi advertises 20 s; the other RT feeds advertise 0.
    assert effective_interval(feeds) == 20.0


def test_archive_once_writes_gzipped_raw_and_is_idempotent(tmp_path):
    requested: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        requested.append(req.url.path)
        return httpx.Response(200, content=b"proto-" + req.url.path.encode())

    targets = [
        Target("chitacity__chita-aiaibus", "trip_update", "https://rt.example/chita/tu.pb"),
        Target("chitacity__chita-aiaibus", "alert", "https://rt.example/chita/alert.pb"),
    ]
    captured = datetime(2026, 12, 17, 3, 4, 5, tzinfo=UTC)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = archive_once(targets, raw_dir=tmp_path, client=client, captured_at=captured)
        second = archive_once(targets, raw_dir=tmp_path, client=client, captured_at=captured)

    assert all(r.ok and not r.skipped for r in first)
    assert all(r.ok and r.skipped for r in second)
    # Second pass sees existing files and does not re-fetch them.
    assert len(requested) == 2

    pb = snapshot_path(tmp_path, targets[0].feed_key, "trip_update", captured)
    assert pb == tmp_path / "chitacity__chita-aiaibus/trip_update/2026-12-17/20261217T030405Z.pb.gz"
    assert gzip.decompress(pb.read_bytes()) == b"proto-/chita/tu.pb"


def test_archive_once_records_errors_and_continues(tmp_path):
    def handler(req: httpx.Request) -> httpx.Response:
        if "broken" in req.url.path:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, content=b"ok")

    targets = [
        Target("a__x", "trip_update", "https://rt.example/broken/tu.pb"),
        Target("a__x", "alert", "https://rt.example/ok/alert.pb"),
    ]
    captured = datetime(2026, 12, 17, 0, 0, 0, tzinfo=UTC)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = archive_once(targets, raw_dir=tmp_path, client=client, captured_at=captured)

    assert results[0].ok is False and "503" in results[0].error
    assert results[1].ok is True
    assert results[1].path is not None and results[1].path.exists()
