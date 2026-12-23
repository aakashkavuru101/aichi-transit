"""Benchmark freezing/pinning: content hash plus feed-version manifest.

The manifest pins a benchmark snapshot by identity and content hash without
embedding question text: schema version, counts, sorted IDs/service dates,
``items_sha256`` over a compact canonical projection of every item, and the
newest ``rid='current'`` version metadata for each referenced/loaded feed.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb

from .. import config

SCHEMA_VERSION = 1

# Keys included in the canonical item projection hashed by items_sha256.
PROJECTED_KEYS = (
    "id",
    "pair_id",
    "lang",
    "category",
    "question",
    "answer",
    "answer_type",
    "feed_key",
    "service_date",
    "params",
)


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return dt.astimezone(UTC).isoformat()
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=UTC).isoformat()
    return str(value)


def _generated_at(value: datetime | str | None) -> str:
    if value is None:
        return datetime.now(UTC).isoformat()
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return dt.astimezone(UTC).isoformat()
    return str(value)


def _relation_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    row = con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name = ?",
        [name],
    ).fetchone()
    return bool(row and row[0])


def _project_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project items to identity/content keys, sorted by id for order stability."""
    projected = [{key: item.get(key) for key in PROJECTED_KEYS} for item in items]
    projected.sort(key=lambda row: (row["id"] is None, str(row["id"] or "")))
    return projected


def _items_sha256(items: list[dict[str, Any]]) -> str:
    canonical = json.dumps(
        _project_items(items),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _pair_count(items: list[dict[str, Any]]) -> int:
    return len({str(item.get("pair_id")) for item in items})


def _item_ids(items: list[dict[str, Any]]) -> list[str]:
    return sorted(str(item["id"]) for item in items)


def _load_current_versions(con: duckdb.DuckDBPyConnection) -> dict[str, dict[str, Any]]:
    if not _relation_exists(con, "feed_versions"):
        return {}
    rows = con.execute(
        """
        SELECT feed_key, version, sha256, downloaded_at
        FROM feed_versions
        WHERE rid = 'current'
        QUALIFY row_number() OVER (
            PARTITION BY feed_key
            ORDER BY downloaded_at DESC NULLS LAST, version DESC
        ) = 1
        ORDER BY feed_key
        """
    ).fetchall()
    return {
        str(feed_key): {
            "version": version,
            "sha256": sha256,
            "downloaded_at": _iso(downloaded_at),
        }
        for feed_key, version, sha256, downloaded_at in rows
    }


def build_manifest(
    items: list[dict[str, Any]],
    db_path: Path | str = config.DB_PATH,
    generated_at: datetime | str | None = None,
) -> dict[str, Any]:
    """Build a deterministic benchmark manifest pinned to feed versions.

    ``items_sha256`` hashes the canonical compact JSON of the projection
    ``PROJECTED_KEYS``; items are sorted by ID so row order does not alter the
    hash. Referenced feed keys without a ``feed_versions`` row get null version
    fields and are listed in ``missing_feeds``.
    """
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Static DuckDB not found: {path}. Run `aichi-transit ingest` first."
        )
    con = duckdb.connect(path.as_posix(), read_only=True)
    try:
        current_versions = _load_current_versions(con)
    finally:
        con.close()

    lang_counts = Counter(
        "unknown" if item.get("lang") is None else str(item.get("lang")) for item in items
    )
    category_counts = Counter(
        "unknown" if item.get("category") is None else str(item.get("category")) for item in items
    )

    service_dates: set[str] = set()
    for item in items:
        value = item.get("service_date")
        if value is None or value == "":
            continue
        service_dates.add(value.isoformat() if hasattr(value, "isoformat") else str(value))

    referenced = sorted(
        {str(item["feed_key"]) for item in items if item.get("feed_key") not in (None, "")}
    )
    feeds: dict[str, dict[str, Any]] = {}
    missing_feeds: list[str] = []
    for feed_key in sorted(set(referenced) | set(current_versions)):
        if feed_key in current_versions:
            feeds[feed_key] = dict(current_versions[feed_key])
        else:
            feeds[feed_key] = {"version": None, "sha256": None, "downloaded_at": None}
            if feed_key in referenced:
                missing_feeds.append(feed_key)

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _generated_at(generated_at),
        "item_count": len(items),
        "pair_count": _pair_count(items),
        "counts_by_language": dict(sorted(lang_counts.items())),
        "counts_by_category": dict(sorted(category_counts.items())),
        "service_dates": sorted(service_dates),
        "item_ids": _item_ids(items),
        "items_sha256": _items_sha256(items),
        "feeds": feeds,
        "missing_feeds": missing_feeds,
    }


def write_manifest(manifest: dict[str, Any], path: Path | str) -> Path:
    """Write a manifest as UTF-8 JSON (indent=2, sorted keys, trailing newline)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    out.write_text(text, encoding="utf-8")
    return out


def load_manifest(path: Path | str) -> dict[str, Any]:
    """Load a manifest JSON file as a dict."""
    source = Path(path)
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"manifest must be a JSON object: {source}")
    return data


def verify_manifest(items: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify items against a pinned manifest, raising ValueError on any mismatch."""
    if not isinstance(manifest, dict):
        raise TypeError("manifest must be a dict")

    schema_version = manifest.get("schema_version")
    if schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"manifest schema_version mismatch: manifest={schema_version!r}, "
            f"expected={SCHEMA_VERSION}"
        )

    item_count = len(items)
    if manifest.get("item_count") != item_count:
        raise ValueError(
            f"manifest item_count mismatch: manifest={manifest.get('item_count')!r}, "
            f"items={item_count}"
        )

    pair_count = _pair_count(items)
    if manifest.get("pair_count") != pair_count:
        raise ValueError(
            f"manifest pair_count mismatch: manifest={manifest.get('pair_count')!r}, "
            f"items={pair_count}"
        )

    item_ids = _item_ids(items)
    manifest_ids = manifest.get("item_ids")
    if manifest_ids != item_ids:
        if not isinstance(manifest_ids, list):
            detail = f"manifest item_ids is not a list ({type(manifest_ids).__name__})"
        elif set(manifest_ids) == set(item_ids):
            detail = "same ids but manifest item_ids ordering differs"
        else:
            missing = sorted(set(item_ids) - set(manifest_ids))[:5]
            extra = sorted(set(manifest_ids) - set(item_ids))[:5]
            detail = (
                f"manifest={len(manifest_ids)} ids, items={len(item_ids)} ids; "
                f"missing={missing}, extra={extra}"
            )
        raise ValueError(f"manifest item_ids mismatch: {detail}")

    computed_sha = _items_sha256(items)
    manifest_sha = manifest.get("items_sha256")
    if manifest_sha != computed_sha:
        raise ValueError(
            f"manifest items_sha256 mismatch: manifest={manifest_sha!r}, computed={computed_sha!r}"
        )

    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "item_count": item_count,
        "pair_count": pair_count,
        "items_sha256": computed_sha,
    }
