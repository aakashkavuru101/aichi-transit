"""Feed catalog from the GTFS Data Repository (/feeds endpoint)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import httpx
from pydantic import BaseModel, field_validator

from . import config


class RealTime(BaseModel):
    trip_update_url: str = ""
    vehicle_position_url: str = ""
    alert_url: str = ""
    update_interval: int = 0

    @property
    def available(self) -> bool:
        return bool(self.trip_update_url or self.vehicle_position_url or self.alert_url)


class Feed(BaseModel):
    organization_id: str
    organization_name: str
    feed_id: str
    feed_name: str
    feed_pref_id: int
    feed_license: str = ""
    feed_license_url: str = ""
    feed_memo: str = ""
    real_time: RealTime = RealTime()
    last_updated_at: str = ""
    last_published_at: str = ""
    latest_feed_start_date: str = ""
    latest_feed_end_date: str = ""
    feed_is_discontinued: bool = False

    @field_validator("feed_memo", "feed_license", "feed_license_url", mode="before")
    @classmethod
    def _none_to_empty(cls, v: object) -> object:
        return "" if v is None or v == "not_set" else v

    @property
    def key(self) -> str:
        """Stable identifier used for folders and partitions."""
        return f"{self.organization_id}__{self.feed_id}"


def parse_feeds(payload: dict) -> list[Feed]:
    if payload.get("code") != 200:
        raise RuntimeError(f"Repository API error: {payload.get('code')} {payload.get('message')}")
    return [Feed.model_validate(item) for item in payload.get("body", [])]


def fetch_feeds(
    pref: int = config.DEFAULT_PREF,
    client: httpx.Client | None = None,
    retries: int | None = None,
    backoff_sec: float | None = None,
) -> list[Feed]:
    """Fetch /feeds, retrying transient transport/5xx failures with backoff.

    Scheduled ingest jobs can wake before Wi-Fi/DNS is ready; retrying here avoids
    a single DNS blip failing the daily refresh.
    """
    own = client is None
    client = client or httpx.Client(
        timeout=config.HTTP_TIMEOUT, headers={"User-Agent": config.USER_AGENT}
    )
    attempts = max(1, retries if retries is not None else config.REPO_FETCH_RETRIES)
    backoff = config.REPO_FETCH_BACKOFF_SEC if backoff_sec is None else backoff_sec
    try:
        for attempt in range(attempts):
            try:
                r = client.get(f"{config.REPO_API_BASE}/feeds", params={"pref": pref})
                r.raise_for_status()
                return parse_feeds(r.json())
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if isinstance(exc, httpx.HTTPStatusError):
                    status = exc.response.status_code
                    retryable = status == 429 or 500 <= status <= 599
                else:
                    retryable = True
                if not retryable or attempt + 1 >= attempts:
                    raise
                time.sleep(backoff * (2**attempt))
    finally:
        if own:
            client.close()
    raise RuntimeError("unreachable: fetch_feeds loop exited without return or raise")


def save_catalog(feeds: list[Feed], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([f.model_dump() for f in feeds], ensure_ascii=False, indent=2), encoding="utf-8"
    )


def attribution_markdown(feeds: list[Feed]) -> str:
    """Per-feed licence attribution. Licences differ (CC BY 4.0, CC0, CC BY 2.1 JP...)."""
    lines = [
        "# Data attribution",
        "",
        "Timetable data comes from the GTFS Data Repository (gtfs-data.jp). Each feed keeps "
        + "its own licence:",
        "",
        "| Publisher | Feed | Licence |",
        "|---|---|---|",
    ]
    for f in sorted(feeds, key=lambda x: x.key):
        lic = f"[{f.feed_license}]({f.feed_license_url})" if f.feed_license_url else f.feed_license
        lines.append(f"| {f.organization_name} | {f.feed_name} | {lic or 'unknown — check'} |")
    return "\n".join(lines) + "\n"


_FEEDS_DDL = """
CREATE TABLE IF NOT EXISTS feeds (
    feed_key VARCHAR PRIMARY KEY,
    organization_id VARCHAR,
    organization_name VARCHAR,
    feed_id VARCHAR,
    feed_name VARCHAR,
    feed_pref_id INTEGER,
    feed_license VARCHAR,
    feed_license_url VARCHAR,
    feed_memo VARCHAR,
    has_rt BOOLEAN,
    last_updated_at VARCHAR,
    latest_start_date VARCHAR,
    latest_end_date VARCHAR,
    discontinued BOOLEAN
)
"""


def record_feeds(feeds: list[Feed], db_path: Path = config.DB_PATH) -> None:
    """Store feed metadata in DuckDB so tools can list feeds and licences."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(db_path.as_posix())
    con.execute(_FEEDS_DDL)
    rows = [
        [
            f.key,
            f.organization_id,
            f.organization_name,
            f.feed_id,
            f.feed_name,
            f.feed_pref_id,
            f.feed_license,
            f.feed_license_url,
            f.feed_memo,
            f.real_time.available,
            f.last_updated_at,
            f.latest_feed_start_date,
            f.latest_feed_end_date,
            f.feed_is_discontinued,
        ]
        for f in feeds
    ]
    if rows:
        placeholders = ", ".join("?" for _ in rows[0])
        con.executemany(
            f"INSERT OR REPLACE INTO feeds VALUES ({placeholders})",
            rows,
        )
    con.close()
