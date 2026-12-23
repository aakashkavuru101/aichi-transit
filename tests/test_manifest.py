"""Offline tests for benchmark manifest pinning and verification."""

from __future__ import annotations

import copy
import hashlib
import json

import duckdb
import pytest

from aichi_transit.bench.manifest import (
    build_manifest,
    load_manifest,
    verify_manifest,
    write_manifest,
)
from tests.helpers import FEED_KEY, SERVICE_DATE, VERSION_A, build_db

GENERATED_AT = "2026-12-24T00:00:00+00:00"


def _items():
    return [
        {
            "id": "q0001_ja",
            "pair_id": "q0001",
            "lang": "ja",
            "category": "stop_count",
            "question": "停留所はいくつですか？",
            "answer": 3,
            "answer_type": "number",
            "feed_key": FEED_KEY,
            "service_date": None,
            "params": {"expected": 3},
        },
        {
            "id": "q0001_en",
            "pair_id": "q0001",
            "lang": "en",
            "category": "stop_count",
            "question": "How many stops are there?",
            "answer": 3,
            "answer_type": "number",
            "feed_key": FEED_KEY,
            "service_date": None,
            "params": {"expected": 3},
        },
        {
            "id": "q0002_ja",
            "pair_id": "q0002",
            "lang": "ja",
            "category": "departure_count",
            "question": "2026-12-01の発車便は何本ですか？",
            "answer": 2,
            "answer_type": "number",
            "feed_key": FEED_KEY,
            "service_date": SERVICE_DATE,
            "params": {"stop_id": "S1", "stop_name": "テスト駅"},
        },
        {
            "id": "q0002_en",
            "pair_id": "q0002",
            "lang": "en",
            "category": "departure_count",
            "question": "How many departures on 2026-12-01?",
            "answer": 2,
            "answer_type": "number",
            "feed_key": FEED_KEY,
            "service_date": SERVICE_DATE,
        },
    ]


def _expected_sha(items):
    keys = (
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
    projected = [{key: item.get(key) for key in keys} for item in items]
    projected.sort(key=lambda row: row["id"])
    canonical = json.dumps(projected, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def test_build_manifest_is_deterministic_and_pins_feed_versions(tmp_path):
    db_path, _, _ = build_db(tmp_path)
    items = _items()
    manifest = build_manifest(items, db_path=db_path, generated_at=GENERATED_AT)

    assert manifest["schema_version"] == 1
    assert manifest["generated_at"] == GENERATED_AT
    assert manifest["item_count"] == 4
    assert manifest["pair_count"] == 2
    assert manifest["counts_by_language"] == {"en": 2, "ja": 2}
    assert manifest["counts_by_category"] == {"departure_count": 2, "stop_count": 2}
    assert manifest["service_dates"] == [SERVICE_DATE]
    assert manifest["item_ids"] == ["q0001_en", "q0001_ja", "q0002_en", "q0002_ja"]
    assert len(manifest["items_sha256"]) == 64
    assert manifest["items_sha256"] == _expected_sha(items)
    assert manifest["feeds"] == {
        FEED_KEY: {
            "version": VERSION_A,
            "sha256": "x",
            "downloaded_at": manifest["feeds"][FEED_KEY]["downloaded_at"],
        }
    }
    assert isinstance(manifest["feeds"][FEED_KEY]["downloaded_at"], str)
    assert manifest["feeds"][FEED_KEY]["downloaded_at"]
    assert manifest["missing_feeds"] == []

    # Deterministic across calls and independent of item row order.
    assert build_manifest(items, db_path=db_path, generated_at=GENERATED_AT) == manifest
    assert (
        build_manifest(list(reversed(items)), db_path=db_path, generated_at=GENERATED_AT)
        == manifest
    )
    # Question text is hashed, not embedded in the manifest.
    serialized = json.dumps(manifest, ensure_ascii=False)
    assert "停留所はいくつですか" not in serialized
    assert "How many stops" not in serialized


def test_write_load_roundtrip_and_verify(tmp_path):
    db_path, _, _ = build_db(tmp_path)
    items = _items()
    manifest = build_manifest(items, db_path=db_path, generated_at=GENERATED_AT)

    path = tmp_path / "nested" / "dir" / "manifest.json"
    written = write_manifest(manifest, path)
    assert written == path
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert json.loads(text) == manifest
    loaded = load_manifest(path)
    assert loaded == manifest

    result = verify_manifest(items, loaded)
    assert result == {
        "ok": True,
        "schema_version": 1,
        "item_count": 4,
        "pair_count": 2,
        "items_sha256": manifest["items_sha256"],
    }
    # Verification is order-independent because the canonical hash sorts by id.
    assert verify_manifest(list(reversed(items)), loaded)["ok"] is True


def test_verify_manifest_rejects_tampering_and_mismatches(tmp_path):
    db_path, _, _ = build_db(tmp_path)
    items = _items()
    manifest = build_manifest(items, db_path=db_path, generated_at=GENERATED_AT)

    tampered_answer = copy.deepcopy(items)
    tampered_answer[0]["answer"] = 999
    with pytest.raises(ValueError, match="items_sha256"):
        verify_manifest(tampered_answer, manifest)

    tampered_question = copy.deepcopy(items)
    tampered_question[1]["question"] = "Different question?"
    with pytest.raises(ValueError, match="items_sha256"):
        verify_manifest(tampered_question, manifest)

    with pytest.raises(ValueError, match="item_count"):
        verify_manifest(items[:-1], manifest)

    changed_id = copy.deepcopy(items)
    changed_id[0]["id"] = "q9999_ja"
    with pytest.raises(ValueError, match="item_ids"):
        verify_manifest(changed_id, manifest)

    with pytest.raises(ValueError, match="pair_count"):
        verify_manifest(items, {**manifest, "pair_count": 99})
    with pytest.raises(ValueError, match="item_ids"):
        verify_manifest(items, {**manifest, "item_ids": manifest["item_ids"][:-1]})
    with pytest.raises(ValueError, match="schema_version"):
        verify_manifest(items, {**manifest, "schema_version": 2})


def test_manifest_handles_missing_feed_and_missing_feed_versions(tmp_path):
    db_path, _, _ = build_db(tmp_path)
    items = copy.deepcopy(_items())
    items.append(
        {
            "id": "q0003_ja",
            "pair_id": "q0003",
            "lang": "ja",
            "category": "feed_operator",
            "question": "運営者はどこですか？",
            "answer": "テスト市",
            "answer_type": "text",
            "feed_key": "ghost__bus",
            "service_date": None,
            "params": {},
        }
    )
    manifest = build_manifest(items, db_path=db_path, generated_at=GENERATED_AT)
    assert manifest["feeds"][FEED_KEY]["version"] == VERSION_A
    assert manifest["feeds"]["ghost__bus"] == {
        "version": None,
        "sha256": None,
        "downloaded_at": None,
    }
    assert manifest["missing_feeds"] == ["ghost__bus"]
    assert verify_manifest(items, manifest)["ok"] is True

    # An existing DB without feed_versions degrades to null feeds instead of crashing.
    empty = tmp_path / "no_versions.duckdb"
    con = duckdb.connect(empty.as_posix())
    con.execute("CREATE TABLE placeholder (x INTEGER)")
    con.close()
    plain = build_manifest(_items(), db_path=empty, generated_at=GENERATED_AT)
    assert plain["feeds"][FEED_KEY] == {
        "version": None,
        "sha256": None,
        "downloaded_at": None,
    }
    assert plain["missing_feeds"] == [FEED_KEY]

    with pytest.raises(FileNotFoundError):
        build_manifest(_items(), db_path=tmp_path / "missing.duckdb", generated_at=GENERATED_AT)
