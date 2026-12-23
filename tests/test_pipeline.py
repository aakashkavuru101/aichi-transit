"""Offline tests. The catalog fixture is a subset of a real /feeds?pref=23 response
captured on 15 Dec 2026. GTFS zips are synthetic but mimic GTFS-JP quirks
(UTF-8 BOM, Japanese text, quoted commas, empty files, *_jp.txt extensions)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import duckdb
import httpx

from aichi_transit import config
from aichi_transit.catalog import attribution_markdown, fetch_feeds, parse_feeds
from aichi_transit.download import download_feed
from aichi_transit.load import create_views, load_zip, record_version

FIXTURE = Path(__file__).parent / "fixtures" / "feeds_pref23_sample.json"


def _payload() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _gtfs_zip(stop_name: str = "知多市役所") -> bytes:
    files = {
        "agency.txt": "﻿agency_id,agency_name,agency_url,agency_timezone\n"
        "1,知多市,https://www.city.chita.lg.jp/,Asia/Tokyo\n",
        "stops.txt": "﻿stop_id,stop_name,stop_lat,stop_lon\n"
        f'S1,{stop_name},35.0,136.86\nS2,"新舞子駅, 東口",35.03,136.85\n',
        "trips.txt": "route_id,service_id,trip_id\nR1,WD,T1\n",
        "stop_times.txt": "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
        "T1,07:00:00,07:00:00,S1,1\nT1,25:10:00,25:10:00,S2,2\n",
        "office_jp.txt": "office_id,office_name\nO1,知多営業所\n",
        "feed_info.txt": "",  # empty file: must be skipped, not crash
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, text in files.items():
            zf.writestr(name, text.encode("utf-8"))
    return buf.getvalue()


def test_parse_catalog():
    feeds = parse_feeds(_payload())
    assert len(feeds) == 4
    rt = {f.key for f in feeds if f.real_time.available}
    assert rt == {"chitacity__chita-aiaibus", "owariasahicity__communitybus"}
    miyoshi = next(f for f in feeds if f.organization_id == "aichi-miyoshicity")
    assert miyoshi.feed_memo == ""  # "not_set" normalised
    assert miyoshi.feed_license == "CC0 1.0"


def test_fetch_feeds_with_mock_transport():
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path.endswith("/feeds") and req.url.params["pref"] == "23"
        return httpx.Response(200, json=_payload())

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        assert len(fetch_feeds(23, c)) == 4


def test_attribution_lists_every_licence():
    md = attribution_markdown(parse_feeds(_payload()))
    assert "CC0 1.0" in md and "CC BY 4.0" in md and md.count("\n| ") == 5  # header + 4 rows


def test_download_dedupes_identical_versions(tmp_path):
    feed = parse_feeds(_payload())[0]
    body = _gtfs_zip()

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.params.get("rid") == "next_1":
            return httpx.Response(404)
        return httpx.Response(200, content=body)

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        a = download_feed(feed, "current", tmp_path, c)
        b = download_feed(feed, "prev_1", tmp_path, c)  # same bytes
        assert download_feed(feed, "next_1", tmp_path, c) is None
    assert a.new and not b.new and a.path == b.path


def test_load_and_query(tmp_path, monkeypatch):
    pq, db = tmp_path / "parquet", tmp_path / "t.duckdb"
    old, new = tmp_path / "aaaaaaaaaaaa.zip", tmp_path / "bbbbbbbbbbbb.zip"
    old.write_bytes(_gtfs_zip("旧名称"))
    new.write_bytes(_gtfs_zip())

    key = "chitacity__chita-aiaibus"
    c1 = load_zip(old, key, pq)
    load_zip(new, key, pq)
    assert c1["stop_times"] == 2 and "feed_info" not in c1 and c1["office_jp"] == 1

    record_version(key, "aaaaaaaaaaaa", "prev_1", "x", db)
    record_version(key, "bbbbbbbbbbbb", "current", "y", db)
    tables = create_views(db, pq)
    assert {"stops", "stop_times", "office_jp"} <= set(tables)

    con = duckdb.connect(db.as_posix(), read_only=True)
    # BOM stripped from header; quoted comma preserved; both versions visible.
    assert con.execute("SELECT count(*) FROM stops").fetchone()[0] == 4
    names = {r[0] for r in con.execute("SELECT stop_name FROM stops_current").fetchall()}
    assert names == {"知多市役所", "新舞子駅, 東口"}
    # GTFS times past midnight stay as text (25:10:00) — must not be coerced to TIME.
    assert con.execute("SELECT max(arrival_time) FROM stop_times").fetchone()[0] == "25:10:00"
    assert config.DEFAULT_PREF == 23
