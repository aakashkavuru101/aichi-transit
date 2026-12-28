"""Polite local xROAD traffic archive collector (Layer A).

Raw GeoJSON payloads and tidy Parquet stay local under ``data/xroad`` (gitignored);
nothing here publishes or redistributes data. Access requires the terms gate in
:mod:`aichi_transit.collect.xroad` (``XROAD_TERMS_ACCEPTED=true``).

Layout::

    data/xroad/
      raw/<layer>/<YYYY-MM-DD>/<YYYYMMDDHHMM>.json.gz   immutable raw payloads
      traffic_observations.parquet                      tidy, deduplicated rows

Each cycle looks back over a short recent window (default 6 h of 5-minute slots and
12 hourly slots), fetches only missing slots oldest-first, pauses between requests,
and merges normalized rows into Parquet. The window catches brief outages without
turning into a bulk backfill; longer backfills should wait for operator guidance on
acceptable request pacing. Empty responses (for example a not-yet-published slot)
are retried on later cycles and are not written as raw files.
"""

from __future__ import annotations

import gzip
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import polars as pl

from .. import config
from . import xroad
from .xroad import OBSERVATION_SCHEMA, BBox, XroadResponseError

JST = ZoneInfo("Asia/Tokyo")
ARCHIVE_LAYERS = ("5m", "1h")
DEFAULT_LAG_MIN = {"5m": 25, "1h": 90}
DEFAULT_CATCHUP_SLOTS = {"5m": 72, "1h": 12}
TIDY_KEYS = ["observed_at", "site_id", "direction", "layer"]


@dataclass
class CycleResult:
    """Outcome of one poll/archive cycle."""

    cycle_at: datetime
    fetched_slots: int = 0
    existing_slots: int = 0
    recovered_slots: int = 0
    empty_slots: int = 0
    new_rows: int = 0
    total_rows: int = 0
    raw_written: list[Path] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> dict[str, Any]:
        return {
            "cycle_at": self.cycle_at.isoformat(timespec="seconds"),
            "fetched_slots": self.fetched_slots,
            "existing_slots": self.existing_slots,
            "recovered_slots": self.recovered_slots,
            "empty_slots": self.empty_slots,
            "new_rows": self.new_rows,
            "total_rows": self.total_rows,
            "raw_written": len(self.raw_written),
            "errors": list(self.errors),
        }


def parse_bbox(raw: str) -> BBox:
    """Parse ``min_lon,min_lat,max_lon,max_lat`` (EPSG:4326)."""
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("bbox must have four comma-separated numbers")
    try:
        min_lon, min_lat, max_lon, max_lat = (float(part) for part in parts)
    except ValueError as exc:
        raise ValueError("bbox values must be numbers") from exc
    if not (min_lon < max_lon and min_lat < max_lat):
        raise ValueError("bbox must satisfy min_lon < max_lon and min_lat < max_lat")
    return (min_lon, min_lat, max_lon, max_lat)


def observed_at_from_time_code(time_code: int) -> datetime:
    """Naive JST datetime for an xROAD ``時間コード``."""
    return datetime.strptime(str(int(time_code)).zfill(12), "%Y%m%d%H%M")


def slots_for_layer(
    now: datetime,
    layer: str,
    *,
    lag_minutes: int | None = None,
    catchup_slots: int | None = None,
) -> list[int]:
    """Recent likely-available time codes for a layer, oldest first.

    ``now`` may be naive (assumed JST) or timezone-aware; aware values are converted
    to JST. The newest candidate is aligned down to the layer grid after subtracting
    ``lag_minutes``. ``catchup_slots`` controls how far back the cycle looks.
    """
    key = xroad.resolve_layer(layer)
    if key not in ARCHIVE_LAYERS:
        raise ValueError(f"unsupported archive layer: {layer!r}; expected 5m or 1h")
    lag = DEFAULT_LAG_MIN[key] if lag_minutes is None else int(lag_minutes)
    if lag < 0:
        raise ValueError("lag_minutes must be >= 0")
    count = DEFAULT_CATCHUP_SLOTS[key] if catchup_slots is None else int(catchup_slots)
    if count < 1:
        raise ValueError("catchup_slots must be >= 1")

    if now.tzinfo is not None:
        now_jst = now.astimezone(JST).replace(tzinfo=None)
    else:
        now_jst = now
    latest = now_jst - timedelta(minutes=lag)
    step = timedelta(minutes=5 if key == "5m" else 60)
    codes: list[int] = []
    for offset in range(count - 1, -1, -1):
        dt = latest - offset * step
        codes.append(xroad.time_code_from_datetime(dt, key))
    return sorted(set(codes))


def raw_snapshot_path(raw_dir: Path, layer: str, time_code: int) -> Path:
    key = xroad.resolve_layer(layer)
    dt = observed_at_from_time_code(time_code)
    return raw_dir / key / dt.strftime("%Y-%m-%d") / f"{int(time_code)}.json.gz"


def _write_raw(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(gzip.compress(body))
    os.replace(tmp, path)


def _read_raw(path: Path) -> Mapping[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, Mapping) or "features" not in payload:
        raise XroadResponseError(f"invalid archived xROAD payload: {path}")
    return payload


def _normalize_for_archive(
    payload: Mapping[str, Any],
    *,
    layer: str,
    pref_code: int | None,
) -> pl.DataFrame:
    frame = xroad.normalize_xroad_payload(payload, layer=layer)
    if frame.is_empty():
        return frame
    if pref_code is not None and "pref_code" in frame.columns:
        frame = frame.filter(pl.col("pref_code") == str(int(pref_code)))
    if frame.is_empty():
        return pl.DataFrame(schema=OBSERVATION_SCHEMA)
    return frame.select(list(OBSERVATION_SCHEMA))


def _read_parquet(path: Path) -> pl.DataFrame:
    if not path.exists():
        return pl.DataFrame(schema=OBSERVATION_SCHEMA)
    try:
        existing = pl.read_parquet(path)
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise RuntimeError(f"cannot read existing xROAD archive {path}: {exc}") from exc
    if existing.is_empty():
        return pl.DataFrame(schema=OBSERVATION_SCHEMA)
    return existing.select(list(OBSERVATION_SCHEMA))


def _merge_and_write(
    existing: pl.DataFrame,
    new_frames: Sequence[pl.DataFrame],
    path: Path,
) -> tuple[int, int]:
    """Deduplicate and atomically write the tidy Parquet; return (new, total) rows."""
    existing_rows = existing.height
    frames = [existing] if existing.height else []
    frames.extend(frame for frame in new_frames if frame.height)
    if not frames:
        return 0, existing_rows
    merged = (
        pl.concat(frames, how="vertical")
        .select(list(OBSERVATION_SCHEMA))
        .with_columns([pl.col(c).cast(t) for c, t in OBSERVATION_SCHEMA.items()])
        .unique(subset=TIDY_KEYS, keep="last")
        .sort(TIDY_KEYS)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    merged.write_parquet(tmp)
    os.replace(tmp, path)
    return max(0, merged.height - existing_rows), merged.height


def collect_once(
    *,
    now: datetime | None = None,
    bbox: BBox | None = None,
    pref_code: int | None = config.DEFAULT_PREF,
    layers: Sequence[str] = ARCHIVE_LAYERS,
    raw_dir: Path | None = None,
    parquet_path: Path | None = None,
    road_type: int = 3,
    client: httpx.Client | None = None,
    pause_sec: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
    lag_minutes: Mapping[str, int] | None = None,
    catchup_slots: Mapping[str, int] | None = None,
    require_ready: bool = True,
) -> CycleResult:
    """Poll recent xROAD slots once and merge them into the local archive.

    Existing raw files are not re-fetched. HTTP/response errors are recorded per slot
    and do not abort the rest of the cycle. If terms acceptance is missing and
    ``require_ready=True``, raises :class:`XroadAccessError` before any request.
    """
    if require_ready:
        xroad.require_xroad_access()
    when = now or datetime.now(JST)
    target_bbox = bbox if bbox is not None else parse_bbox(config.XROAD_BBOX)
    raw_root = Path(raw_dir) if raw_dir is not None else config.XROAD_RAW_DIR
    tidy_path = Path(parquet_path) if parquet_path is not None else config.XROAD_PARQUET_PATH
    pause = xroad.request_pause_sec() if pause_sec is None else max(0.0, float(pause_sec))
    lag_map = {
        "5m": config.XROAD_LAG_5M_MIN,
        "1h": config.XROAD_LAG_1H_MIN,
        **(dict(lag_minutes) if lag_minutes else {}),
    }
    catch_map = {
        "5m": config.XROAD_CATCHUP_5M_SLOTS,
        "1h": config.XROAD_CATCHUP_1H_SLOTS,
        **(dict(catchup_slots) if catchup_slots else {}),
    }

    requested_layers: list[str] = []
    for layer in layers:
        key = xroad.resolve_layer(layer)
        if key not in ARCHIVE_LAYERS:
            raise ValueError(f"unsupported archive layer: {layer!r}; expected 5m or 1h")
        if key not in requested_layers:
            requested_layers.append(key)

    existing = _read_parquet(tidy_path)
    existing_keys: set[tuple[str, datetime]] = set()
    if existing.height:
        existing_keys = {
            (str(layer), ts)
            for layer, ts in existing.select(["layer", "observed_at"]).unique().iter_rows()
        }

    result = CycleResult(
        cycle_at=when.astimezone(JST) if when.tzinfo is not None else when.replace(tzinfo=JST),
        total_rows=existing.height,
    )
    new_frames: list[pl.DataFrame] = []
    requests_made = 0
    own_client = client is None
    if client is None:
        client = httpx.Client(
            timeout=xroad.timeout_sec(),
            headers={"User-Agent": config.USER_AGENT},
            follow_redirects=True,
        )
    try:
        for key in requested_layers:
            codes = slots_for_layer(
                when,
                key,
                lag_minutes=lag_map[key],
                catchup_slots=catch_map[key],
            )
            for code in codes:
                observed_at = observed_at_from_time_code(code)
                path = raw_snapshot_path(raw_root, key, code)
                if path.exists():
                    if (key, observed_at) in existing_keys:
                        result.existing_slots += 1
                        continue
                    try:
                        payload = _read_raw(path)
                        frame = _normalize_for_archive(payload, layer=key, pref_code=pref_code)
                        result.recovered_slots += 1
                        if frame.height:
                            new_frames.append(frame)
                            existing_keys.add((key, observed_at))
                    except (OSError, ValueError, XroadResponseError) as exc:
                        result.errors.append(f"{key}:{code}: archived raw unreadable: {exc}")
                    continue

                if requests_made > 0 and pause > 0:
                    sleep(pause)
                requests_made += 1
                try:
                    payload = xroad.fetch_xroad_payload(
                        time_code=code,
                        bbox=target_bbox,
                        layer=key,
                        road_type=road_type,
                        client=client,
                        require_ready=False,
                    )
                except (httpx.HTTPError, XroadResponseError, ValueError, OSError) as exc:
                    result.errors.append(f"{key}:{code}: {type(exc).__name__}: {exc}")
                    continue
                if xroad.feature_count(payload) == 0:
                    result.empty_slots += 1
                    continue
                try:
                    _write_raw(path, payload)
                except OSError as exc:
                    result.errors.append(f"{key}:{code}: raw write failed: {exc}")
                    continue
                result.fetched_slots += 1
                result.raw_written.append(path)
                try:
                    frame = _normalize_for_archive(payload, layer=key, pref_code=pref_code)
                except (ValueError, XroadResponseError) as exc:
                    result.errors.append(f"{key}:{code}: normalize failed: {exc}")
                    continue
                if frame.height:
                    new_frames.append(frame)
                    existing_keys.add((key, observed_at))
    finally:
        if own_client:
            client.close()

    if new_frames:
        new_rows, total_rows = _merge_and_write(existing, new_frames, tidy_path)
        result.new_rows = new_rows
        result.total_rows = total_rows
    return result


def run_collector(
    *,
    interval_sec: float | None = None,
    max_cycles: int | None = None,
    echo: bool = True,
    **collect_kwargs: Any,
) -> None:
    """Loop ``collect_once`` until interrupted or ``max_cycles`` cycles complete."""
    interval = config.XROAD_COLLECT_INTERVAL_SEC if interval_sec is None else float(interval_sec)
    if interval < 0:
        raise ValueError("interval_sec must be >= 0")
    cycles = 0
    while True:
        started = time.monotonic()
        try:
            result = collect_once(**collect_kwargs)
        except xroad.XroadAccessError:
            raise
        except (
            httpx.HTTPError,
            XroadResponseError,
            OSError,
            RuntimeError,
            ValueError,
            pl.exceptions.PolarsError,
        ) as exc:  # keep the daemon alive on transient failures
            if echo:
                print(f"{datetime.now(JST).isoformat(timespec='seconds')} cycle error: {exc}")
            result = None
        cycles += 1
        if echo and result is not None:
            print(
                f"{result.cycle_at.isoformat(timespec='seconds')} "
                f"fetched={result.fetched_slots} existing={result.existing_slots} "
                f"recovered={result.recovered_slots} empty={result.empty_slots} "
                f"new_rows={result.new_rows} total_rows={result.total_rows} "
                f"errors={len(result.errors)}",
                flush=True,
            )
            for err in result.errors:
                print(f"  ! {err}", flush=True)
        if max_cycles is not None and cycles >= max_cycles:
            return
        elapsed = time.monotonic() - started
        time.sleep(max(0.0, interval - elapsed))
