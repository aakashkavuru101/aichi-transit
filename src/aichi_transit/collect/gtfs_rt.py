"""Archive GTFS-RT protobuf snapshots 24/7 as raw, gzip-compressed, immutable files.

Layout:
    raw_rt/<feed_key>/<kind>/<YYYY-MM-DD>/<YYYYMMDDTHHMMSSZ>.pb.gz

`kind` is one of ``trip_update``, ``vehicle_position`` or ``alert``. The capture
timestamp is UTC and lives in the filename; the raw protobuf bytes are untouched.
Parsing into typed Parquet happens later in ``aichi_transit.typed.rt``.
"""

from __future__ import annotations

import gzip
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

from .. import config
from ..catalog import Feed

KINDS = {
    "trip_update": "trip_update_url",
    "vehicle_position": "vehicle_position_url",
    "alert": "alert_url",
}


@dataclass(frozen=True)
class Target:
    feed_key: str
    kind: str
    url: str


@dataclass
class Archived:
    feed_key: str
    kind: str
    captured_at: datetime
    path: Path | None = None
    ok: bool = True
    error: str = ""
    bytes: int = 0
    skipped: bool = False


def realtime_targets(feeds: list[Feed]) -> list[Target]:
    """All configured GTFS-RT endpoints for the non-discontinued feeds."""
    targets: list[Target] = []
    for feed in feeds:
        if feed.feed_is_discontinued:
            continue
        for kind, attr in KINDS.items():
            url = getattr(feed.real_time, attr)
            if url:
                targets.append(Target(feed.key, kind, url))
    return targets


def effective_interval(feeds: list[Feed], default: float = config.DEFAULT_RT_INTERVAL_SEC) -> float:
    """Use the fastest advertised positive update interval, clamped to 20 s."""
    advertised = [
        float(f.real_time.update_interval)
        for f in feeds
        if not f.feed_is_discontinued and f.real_time.update_interval > 0
    ]
    if not advertised:
        return default
    return max(config.RT_MIN_INTERVAL_SEC, min(advertised))


def snapshot_path(raw_dir: Path, feed_key: str, kind: str, captured_at: datetime) -> Path:
    ts = captured_at.astimezone(UTC)
    return (
        raw_dir
        / feed_key
        / kind
        / ts.strftime("%Y-%m-%d")
        / f"{ts.strftime('%Y%m%dT%H%M%SZ')}.pb.gz"
    )


def archive_once(
    targets: list[Target],
    raw_dir: Path = config.RT_DIR,
    client: httpx.Client | None = None,
    captured_at: datetime | None = None,
    timeout: float = config.HTTP_TIMEOUT,
) -> list[Archived]:
    """Fetch one snapshot for every target. Errors are recorded, never raised.

    Existing snapshot files are left untouched (immutable raw archive).
    """
    now = (captured_at or datetime.now(UTC)).astimezone(UTC)
    own_client = client is None
    client = client or httpx.Client(
        timeout=timeout,
        headers={"User-Agent": config.USER_AGENT},
        follow_redirects=True,
    )
    results: list[Archived] = []
    try:
        for target in targets:
            path = snapshot_path(raw_dir, target.feed_key, target.kind, now)
            if path.exists():
                results.append(Archived(target.feed_key, target.kind, now, path=path, skipped=True))
                continue
            try:
                r = client.get(target.url)
                r.raise_for_status()
                body = r.content
                if not body:
                    raise ValueError("empty response body")
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
                with gzip.open(tmp, "wb") as fh:
                    fh.write(body)
                os.replace(tmp, path)
                results.append(
                    Archived(target.feed_key, target.kind, now, path=path, bytes=len(body))
                )
            except (httpx.HTTPError, OSError, ValueError) as exc:
                results.append(
                    Archived(
                        target.feed_key,
                        target.kind,
                        now,
                        ok=False,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
    finally:
        if own_client:
            client.close()
    return results


def run_collector(
    targets: list[Target],
    interval: float = config.DEFAULT_RT_INTERVAL_SEC,
    raw_dir: Path = config.RT_DIR,
    max_cycles: int | None = None,
    echo: bool = True,
) -> None:
    """Loop, fetching all targets once per interval. Runs until interrupted."""
    cycles = 0
    while True:
        started = time.monotonic()
        captured_at = datetime.now(UTC)
        results = archive_once(targets, raw_dir=raw_dir, captured_at=captured_at)
        cycles += 1
        if echo:
            errors = [r for r in results if not r.ok]
            stored = [r for r in results if r.ok and not r.skipped]
            print(
                f"{captured_at.isoformat(timespec='seconds')} "
                f"stored={len(stored)} errors={len(errors)}"
            )
            for err in errors:
                print(f"  ! {err.feed_key}/{err.kind}: {err.error}")
        if max_cycles is not None and cycles >= max_cycles:
            return
        elapsed = time.monotonic() - started
        time.sleep(max(0.0, interval - elapsed))
