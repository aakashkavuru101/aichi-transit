"""Offline tests for the local xROAD archive collector.

All GeoJSON payloads below are SYNTHETIC and hand-written for parsing/archiving
tests. Every HTTP call uses ``httpx.MockTransport``; no test touches the network
or the repository ``data/`` directory.
"""

from __future__ import annotations

import gzip
import json
import re
from datetime import UTC, datetime

import httpx
import polars as pl
import pytest

from aichi_transit.collect import xroad_archive
from aichi_transit.collect.xroad import XroadAccessError
from aichi_transit.collect.xroad_archive import (
    collect_once,
    observed_at_from_time_code,
    parse_bbox,
    raw_snapshot_path,
    slots_for_layer,
)

BBOX = (136.6, 34.5, 137.4, 35.5)


def _synthetic_feature(
    *,
    site: int,
    pref: str,
    time_code: int,
    layer: str = "5m",
    up_small: int = 12,
    down_small: int = 4,
) -> dict:
    dt = observed_at_from_time_code(time_code)
    is_hourly = layer == "1h"
    return {
        "type": "Feature",
        "id": f"t_travospublic_measure_{layer}.1.{time_code}",
        "geometry": {"type": "MultiPoint", "coordinates": [[137.0, 35.0]]},
        "properties": {
            "地方整備局等番号": 85,
            "開発建設部／都道府県コード": pref,
            "常時観測点コード": site,
            "収集時間フラグ（5分間／1時間）": "2" if is_hourly else "1",
            "観測年月日": int(dt.strftime("%Y%m%d")),
            "時間帯": int(dt.strftime("%H%M")),
            "上り・小型交通量": up_small,
            "上り・大型交通量": 3,
            "上り・車種判別不能交通量": 0,
            "上り・停電": "0",
            "上り・ループ異常": "0",
            "上り・超音波異常": "0",
            "上り・欠測": "0",
            "下り・小型交通量": down_small,
            "下り・大型交通量": 1,
            "下り・車種判別不能交通量": 0,
            "下り・停電": "0",
            "下り・ループ異常": "0",
            "下り・超音波異常": "0",
            "下り・欠測": "0",
            "道路種別": "3",
            "時間コード": time_code,
        },
    }


def _synthetic_payload(
    time_code: int,
    *,
    layer: str = "5m",
    features: list[dict] | None = None,
) -> dict:
    if features is None:
        features = [
            _synthetic_feature(site=5110175, pref="23", time_code=time_code, layer=layer),
            # Neighbouring prefecture feature that the collector should not store
            # in the tidy Aichi Parquet (raw payload still keeps the full response).
            _synthetic_feature(site=5119999, pref="21", time_code=time_code, layer=layer),
        ]
    return {"type": "FeatureCollection", "features": features}


def _request_time_code(request: httpx.Request) -> int:
    match = re.search(r"時間コード=(\d+)", request.url.params["cql_filter"])
    assert match is not None
    return int(match.group(1))


def test_slots_for_layer_aligns_lag_catchup_and_timezone():
    now = datetime(2026, 12, 29, 1, 37)
    assert slots_for_layer(now, "5m", lag_minutes=25, catchup_slots=3) == [
        202612290100,
        202612290105,
        202612290110,
    ]
    assert slots_for_layer(now, "1h", lag_minutes=90, catchup_slots=2) == [
        202612282300,
        202612290000,
    ]
    # 2026-12-28 16:37 UTC == 2026-12-29 01:37 JST
    aware = datetime(2026, 12, 28, 16, 37, tzinfo=UTC)
    assert slots_for_layer(aware, "5m", lag_minutes=25, catchup_slots=3) == [
        202612290100,
        202612290105,
        202612290110,
    ]
    with pytest.raises(ValueError):
        slots_for_layer(now, "5m_img")
    with pytest.raises(ValueError):
        slots_for_layer(now, "5m", catchup_slots=0)
    with pytest.raises(ValueError):
        slots_for_layer(now, "5m", lag_minutes=-1)


def test_parse_bbox_round_trip_and_validation():
    assert parse_bbox("136.6,34.5,137.4,35.5") == BBOX
    for bad in ("1,2,3", "a,b,c,d", "137.4,34.5,136.6,35.5", "136.6,35.5,137.4,34.5"):
        with pytest.raises(ValueError):
            parse_bbox(bad)


def test_collect_once_fetches_saves_raw_filters_pref_and_merges(tmp_path, monkeypatch):
    monkeypatch.setenv("XROAD_TERMS_ACCEPTED", "true")
    raw_dir = tmp_path / "raw"
    parquet_path = tmp_path / "traffic_observations.parquet"
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        code = _request_time_code(request)
        calls.append(code)
        return httpx.Response(200, json=_synthetic_payload(code))

    now = datetime(2026, 12, 29, 1, 30)
    kwargs = {
        "now": now,
        "bbox": BBOX,
        "pref_code": 23,
        "layers": ("5m",),
        "raw_dir": raw_dir,
        "parquet_path": parquet_path,
        "pause_sec": 0,
        "lag_minutes": {"5m": 25},
        "catchup_slots": {"5m": 2},
    }
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = collect_once(client=client, **kwargs)
        second = collect_once(client=client, **kwargs)

    # now 01:30 - 25 min -> 01:05; two slots oldest first: 01:00, 01:05
    assert calls == [202612290100, 202612290105]
    assert first.fetched_slots == 2
    assert first.errors == []
    assert first.new_rows == 4 and first.total_rows == 4
    assert second.fetched_slots == 0
    assert second.existing_slots == 2
    assert second.new_rows == 0 and second.total_rows == 4

    raw_path = raw_snapshot_path(raw_dir, "5m", 202612290100)
    assert raw_path == raw_dir / "5m" / "2026-12-29" / "202612290100.json.gz"
    assert raw_path.exists()
    with gzip.open(raw_path, "rt", encoding="utf-8") as fh:
        raw_payload = json.load(fh)
    assert raw_payload["type"] == "FeatureCollection"
    # Raw response preserves both prefectures; tidy Parquet filters to Aichi.
    assert len(raw_payload["features"]) == 2

    df = pl.read_parquet(parquet_path)
    assert df.height == 4  # 1 Aichi site x 2 directions x 2 slots
    assert df["pref_code"].unique().to_list() == ["23"]
    assert df["site_id"].unique().to_list() == ["5110175"]
    assert df["unit"].unique().to_list() == ["veh/5min"]
    assert df["direction"].sort().to_list() == ["down", "down", "up", "up"]


def test_collect_once_skips_empty_payloads_and_retries(tmp_path, monkeypatch):
    monkeypatch.setenv("XROAD_TERMS_ACCEPTED", "true")
    raw_dir = tmp_path / "raw"
    parquet_path = tmp_path / "traffic_observations.parquet"
    state = {"empty": True}
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        code = _request_time_code(request)
        calls.append(code)
        if state["empty"]:
            return httpx.Response(200, json={"type": "FeatureCollection", "features": []})
        return httpx.Response(200, json=_synthetic_payload(code))

    kwargs = {
        "now": datetime(2026, 12, 29, 1, 30),
        "bbox": BBOX,
        "pref_code": 23,
        "layers": ("5m",),
        "raw_dir": raw_dir,
        "parquet_path": parquet_path,
        "pause_sec": 0,
        "lag_minutes": {"5m": 25},
        "catchup_slots": {"5m": 1},
    }
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = collect_once(client=client, **kwargs)
        assert first.empty_slots == 1
        assert first.fetched_slots == 0
        assert not raw_snapshot_path(raw_dir, "5m", 202612290105).exists()
        assert not parquet_path.exists()
        state["empty"] = False
        second = collect_once(client=client, **kwargs)

    assert calls == [202612290105, 202612290105]
    assert second.empty_slots == 0
    assert second.fetched_slots == 1
    assert second.total_rows == 2
    assert raw_snapshot_path(raw_dir, "5m", 202612290105).exists()
    assert parquet_path.exists()


def test_collect_once_records_slot_errors_and_continues(tmp_path, monkeypatch):
    monkeypatch.setenv("XROAD_TERMS_ACCEPTED", "true")
    raw_dir = tmp_path / "raw"
    parquet_path = tmp_path / "traffic_observations.parquet"
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        code = _request_time_code(request)
        calls.append(code)
        if len(calls) == 1:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, json=_synthetic_payload(code))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = collect_once(
            now=datetime(2026, 12, 29, 1, 30),
            bbox=BBOX,
            pref_code=23,
            layers=("5m",),
            raw_dir=raw_dir,
            parquet_path=parquet_path,
            client=client,
            pause_sec=0,
            lag_minutes={"5m": 25},
            catchup_slots={"5m": 2},
        )

    assert calls == [202612290100, 202612290105]
    assert len(result.errors) == 1 and "503" in result.errors[0]
    assert result.fetched_slots == 1
    assert not raw_snapshot_path(raw_dir, "5m", 202612290100).exists()
    assert raw_snapshot_path(raw_dir, "5m", 202612290105).exists()
    assert pl.read_parquet(parquet_path).height == 2


def test_collect_once_sleeps_between_requests(tmp_path, monkeypatch):
    monkeypatch.setenv("XROAD_TERMS_ACCEPTED", "true")
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_synthetic_payload(_request_time_code(request)))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = collect_once(
            now=datetime(2026, 12, 29, 1, 30),
            bbox=BBOX,
            pref_code=23,
            layers=("5m",),
            raw_dir=tmp_path / "raw",
            parquet_path=tmp_path / "obs.parquet",
            client=client,
            pause_sec=1.5,
            sleep=sleeps.append,
            lag_minutes={"5m": 25},
            catchup_slots={"5m": 2},
        )

    assert result.fetched_slots == 2
    assert sleeps == [1.5]


def test_collect_once_recovers_parquet_from_existing_raw_without_network(tmp_path, monkeypatch):
    monkeypatch.setenv("XROAD_TERMS_ACCEPTED", "true")
    raw_dir = tmp_path / "raw"
    parquet_path = tmp_path / "traffic_observations.parquet"
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        code = _request_time_code(request)
        calls.append(code)
        return httpx.Response(200, json=_synthetic_payload(code))

    kwargs = {
        "now": datetime(2026, 12, 29, 1, 30),
        "bbox": BBOX,
        "pref_code": 23,
        "layers": ("5m",),
        "raw_dir": raw_dir,
        "parquet_path": parquet_path,
        "pause_sec": 0,
        "lag_minutes": {"5m": 25},
        "catchup_slots": {"5m": 1},
    }
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = collect_once(client=client, **kwargs)
        assert first.fetched_slots == 1
        parquet_path.unlink()
        calls.clear()
        second = collect_once(client=client, **kwargs)

    assert calls == []
    assert second.fetched_slots == 0
    assert second.recovered_slots == 1
    assert second.total_rows == 2
    assert parquet_path.exists()
    assert pl.read_parquet(parquet_path).height == 2


def test_collect_once_hourly_layer_uses_hour_units(tmp_path, monkeypatch):
    monkeypatch.setenv("XROAD_TERMS_ACCEPTED", "true")

    def handler(request: httpx.Request) -> httpx.Response:
        code = _request_time_code(request)
        return httpx.Response(200, json=_synthetic_payload(code, layer="1h"))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = collect_once(
            now=datetime(2026, 12, 29, 1, 30),
            bbox=BBOX,
            pref_code=23,
            layers=("1h",),
            raw_dir=tmp_path / "raw",
            parquet_path=tmp_path / "obs.parquet",
            client=client,
            pause_sec=0,
            lag_minutes={"1h": 90},
            catchup_slots={"1h": 1},
        )

    assert result.fetched_slots == 1
    assert result.total_rows == 2
    df = pl.read_parquet(tmp_path / "obs.parquet")
    assert df["unit"].unique().to_list() == ["veh/hour"]
    assert df["layer"].unique().to_list() == ["1h"]
    assert df["observed_at"][0] == datetime(2026, 12, 29, 0, 0)


def test_collect_once_requires_terms_before_any_request(tmp_path, monkeypatch):
    monkeypatch.delenv("XROAD_TERMS_ACCEPTED", raising=False)
    called: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called.append(request)
        return httpx.Response(200, json=_synthetic_payload(_request_time_code(request)))

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(XroadAccessError),
    ):
        collect_once(
            now=datetime(2026, 12, 29, 1, 30),
            bbox=BBOX,
            layers=("5m",),
            raw_dir=tmp_path / "raw",
            parquet_path=tmp_path / "obs.parquet",
            client=client,
            catchup_slots={"5m": 1},
        )
    assert called == []


def test_collect_once_rejects_image_layer(tmp_path):
    with pytest.raises(ValueError):
        collect_once(
            layers=("5m_img",),
            raw_dir=tmp_path / "raw",
            parquet_path=tmp_path / "obs.parquet",
            require_ready=False,
            catchup_slots={"5m_img": 1},
        )


def test_run_collector_honours_max_cycles(monkeypatch):
    results = [
        xroad_archive.CycleResult(cycle_at=datetime(2026, 12, 29, 1, 0)),
        xroad_archive.CycleResult(cycle_at=datetime(2026, 12, 29, 1, 1)),
    ]
    monkeypatch.setattr(xroad_archive, "collect_once", lambda **kwargs: results.pop(0))
    # max_cycles=2 should stop without sleeping; interval 0 keeps it instant.
    xroad_archive.run_collector(interval_sec=0, max_cycles=2, echo=False)
    assert results == []
