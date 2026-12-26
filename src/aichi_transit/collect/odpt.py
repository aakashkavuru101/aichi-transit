"""ODPT Center public data adapter (Aichi scope: Nagoya SRT).

Nagoya SRT is published by the Public Transportation Open Data Center under
CC BY 4.0 (public endpoints work without a token; authenticated URLs are also
available via ``acl:consumerKey``).

- Static GTFS-JP: NagoyaHousingCityPlanningBureau / NagoyaSRT_AllLines.zip
- GTFS-RT: vehicle / trip_update / alert Protocol Buffers

The static zip is stored under the same content-addressed raw layout and loaded
through the normal ``load_zip`` pipeline. Challenge-limited datasets (the 80
``odpt-ptodcll`` datasets as of 2026-12-27) contain no Aichi data and are not
redistributed here.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .. import config
from ..catalog import Feed, RealTime, record_feeds
from ..load import create_views, load_zip, parquet_version_exists, record_version

NAGOYA_SRT_FEED_KEY = "nagoyacity__srt"
NAGOYA_SRT_BASE = (
    "https://api-public.odpt.org/api/v4/gtfs/realtime/"
    "odpt_NagoyaHousingCityPlanningBureau_NagoyaSRT_AllLines"
)
NAGOYA_SRT_STATIC_URL = os.environ.get(
    "AICHI_ODPT_NAGOYA_SRT_STATIC_URL",
    "https://api-public.odpt.org/api/v4/files/odpt/"
    "NagoyaHousingCityPlanningBureau/NagoyaSRT_AllLines.zip?date=20261203",
)


def nagoya_srt_feed() -> Feed:
    return Feed(
        organization_id="nagoyacity",
        organization_name="名古屋市住宅都市局",
        feed_id="srt",
        feed_name="名古屋市 SRT",
        feed_pref_id=23,
        feed_license="CC BY 4.0",
        feed_license_url="https://creativecommons.org/licenses/by/4.0/",
        feed_memo="ODPT Center public GTFS/GTFS-RT; Nagoya SRT (next-generation BRT)",
        real_time=RealTime(
            trip_update_url=f"{NAGOYA_SRT_BASE}_trip_update",
            vehicle_position_url=f"{NAGOYA_SRT_BASE}_vehicle",
            alert_url=f"{NAGOYA_SRT_BASE}_alert",
            update_interval=20,
        ),
        last_updated_at="2026-12-03",
        latest_feed_start_date="2026-12-02",
        latest_feed_end_date="2027-03-31",
        feed_is_discontinued=False,
    )


def odpt_feeds() -> list[Feed]:
    """Aichi-scope ODPT Center feeds to merge with the GTFS Data Repository feeds."""
    return [nagoya_srt_feed()]


def odpt_attribution_markdown() -> str:
    return (
        "\n## ODPT Center public data\n\n"
        "| Publisher | Dataset | Licence |\n"
        "|---|---|---|\n"
        "| 名古屋市住宅都市局 (City of Nagoya Housing & City Planning Bureau) | "
        "名古屋市 SRT (static GTFS/GTFS-JP + GTFS-RT) — "
        "https://ckan.odpt.org/dataset/"
        "nagoya_housing_city_planning_bureau_nagoya_srt_all_lines | "
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |\n"
    )


@dataclass
class OdptStaticResult:
    feed_key: str
    version: str
    path: Path
    sha256: str
    new: bool = False
    loaded: bool = False
    tables: dict[str, int] = field(default_factory=dict)


def ingest_odpt_static(
    feed: Feed | None = None,
    *,
    url: str = NAGOYA_SRT_STATIC_URL,
    raw_dir: Path = config.RAW_DIR,
    parquet_dir: Path = config.PARQUET_DIR,
    db_path: Path = config.DB_PATH,
    client: httpx.Client | None = None,
    timeout: float = config.HTTP_TIMEOUT,
) -> OdptStaticResult:
    """Download a public ODPT static GTFS zip, dedupe by hash and load it."""
    feed = feed or nagoya_srt_feed()
    own = client is None
    client = client or httpx.Client(
        timeout=timeout,
        headers={"User-Agent": config.USER_AGENT},
        follow_redirects=True,
    )
    try:
        response = client.get(url)
        response.raise_for_status()
        content = response.content
    finally:
        if own:
            client.close()
    if not content.startswith(b"PK"):
        raise RuntimeError(f"{feed.key}: ODPT response is not a zip file")
    digest = hashlib.sha256(content).hexdigest()
    out_dir = raw_dir / feed.key
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{digest[:12]}.zip"
    is_new = not path.exists()
    if is_new:
        path.write_bytes(content)
    version = path.stem
    loaded = False
    tables: dict[str, int] = {}
    if is_new or not parquet_version_exists(feed.key, version, parquet_dir):
        tables = load_zip(path, feed.key, parquet_dir)
        loaded = True
    record_version(feed.key, version, "current", digest, db_path)
    record_feeds([feed], db_path)
    create_views(db_path, parquet_dir)
    return OdptStaticResult(
        feed_key=feed.key,
        version=version,
        path=path,
        sha256=digest,
        new=is_new,
        loaded=loaded,
        tables=tables,
    )
