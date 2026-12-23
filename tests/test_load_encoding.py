"""Encoding and non-GTFS artifact handling, based on a live Tokoname feed quirk.

Tokoname's GTFS zip contained a CP932-encoded `result.txt` virus-scan note.
The real feed is not committed; this test uses synthetic bytes.
"""

from __future__ import annotations

import io
import zipfile

import pytest

from aichi_transit.load import (
    create_views,
    decode_gtfs_bytes,
    load_zip,
    parquet_version_exists,
)


def test_decode_utf8_bom_cp932_and_failure():
    assert decode_gtfs_bytes(b"\xef\xbb\xbfstop_name\n") == "stop_name\n"
    assert decode_gtfs_bytes("正常に無害化処理が完了しました".encode("cp932")) == (
        "正常に無害化処理が完了しました"
    )
    with pytest.raises(ValueError, match="neither UTF-8 nor CP932"):
        decode_gtfs_bytes(b"\x81\x00", "broken.txt")


def test_load_zip_skips_result_txt_and_decodes_cp932(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "agency.txt",
            "agency_id,agency_name,agency_url,agency_timezone\n1,常滑市,https://example.jp,Asia/Tokyo\n".encode(
                "cp932"
            ),
        )
        zf.writestr("result.txt", "正常に無害化処理が完了しました".encode("cp932"))
        zf.writestr("stops.txt", "")
    zip_path = tmp_path / "aaaaaaaaaaaa.zip"
    zip_path.write_bytes(buf.getvalue())

    counts = load_zip(zip_path, "tokonamecity__Gruun", tmp_path / "parquet")
    assert counts == {"agency": 1}
    assert not (tmp_path / "parquet" / "result").exists()
    assert not (tmp_path / "parquet" / "stops").exists()


def test_create_views_ignores_empty_table_directories(tmp_path):
    parquet_dir = tmp_path / "parquet"
    (parquet_dir / "stale_table").mkdir(parents=True)  # e.g. left by an aborted load
    db_path = tmp_path / "t.duckdb"
    assert create_views(db_path, parquet_dir) == []


def test_completion_marker_distinguishes_partial_loads(tmp_path):
    parquet_dir = tmp_path / "parquet"
    # Simulate an aborted load that wrote only agency.txt.
    stale = parquet_dir / "agency" / "feed_key=f__x" / "version=aaaaaaaaaaaa"
    stale.mkdir(parents=True)
    (stale / "data.parquet").write_bytes(b"not-a-real-parquet")
    assert parquet_version_exists("f__x", "aaaaaaaaaaaa", parquet_dir) is False

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "agency.txt",
            "agency_id,agency_name,agency_url,agency_timezone\n"
            "1,テスト市,https://example.jp,Asia/Tokyo\n",
        )
    zip_path = tmp_path / "aaaaaaaaaaaa.zip"
    zip_path.write_bytes(buf.getvalue())
    load_zip(zip_path, "f__x", parquet_dir)
    assert parquet_version_exists("f__x", "aaaaaaaaaaaa", parquet_dir) is True
