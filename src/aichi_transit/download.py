"""Download GTFS zips, keeping every version (needed later for feed-diff explanations)."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from . import config
from .catalog import Feed

# The API exposes up to 3 previous and 3 upcoming versions via `rid`.
VALID_RIDS = ("prev_3", "prev_2", "prev_1", "current", "next_1", "next_2", "next_3")


@dataclass
class Downloaded:
    feed_key: str
    rid: str
    path: Path
    sha256: str
    new: bool  # False if identical content was already on disk


def _feed_zip_url(feed: Feed) -> str:
    return (
        f"{config.REPO_API_BASE}/organizations/{feed.organization_id}"
        f"/feeds/{feed.feed_id}/files/feed.zip"
    )


def download_feed(
    feed: Feed,
    rid: str = "current",
    raw_dir: Path = config.RAW_DIR,
    client: httpx.Client | None = None,
) -> Downloaded | None:
    """Store as raw/<feed_key>/<sha256[:12]>.zip so identical versions are never duplicated."""
    if rid not in VALID_RIDS:
        raise ValueError(f"rid must be one of {VALID_RIDS}")
    own = client is None
    client = client or httpx.Client(
        timeout=config.HTTP_TIMEOUT,
        headers={"User-Agent": config.USER_AGENT},
        follow_redirects=True,
    )
    try:
        r = client.get(_feed_zip_url(feed), params={"rid": rid})
        if r.status_code == 404:
            return None  # that version doesn't exist (e.g. no next_1 published)
        r.raise_for_status()
        content = r.content
    finally:
        if own:
            client.close()

    if not content.startswith(b"PK"):
        raise RuntimeError(f"{feed.key} rid={rid}: response is not a zip file")

    digest = hashlib.sha256(content).hexdigest()
    out_dir = raw_dir / feed.key
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{digest[:12]}.zip"
    is_new = not path.exists()
    if is_new:
        path.write_bytes(content)
    return Downloaded(feed.key, rid, path, digest, is_new)


def download_all(
    feeds: list[Feed], rids: tuple[str, ...] = ("current",), raw_dir: Path = config.RAW_DIR
) -> list[Downloaded]:
    results: list[Downloaded] = []
    with httpx.Client(
        timeout=config.HTTP_TIMEOUT,
        headers={"User-Agent": config.USER_AGENT},
        follow_redirects=True,
    ) as client:
        for feed in feeds:
            for rid in rids:
                try:
                    d = download_feed(feed, rid, raw_dir, client)
                    if d:
                        results.append(d)
                except (httpx.HTTPError, RuntimeError) as e:
                    print(f"  ! {feed.key} rid={rid}: {e}")
                time.sleep(config.REQUEST_PAUSE_SEC)
    return results
