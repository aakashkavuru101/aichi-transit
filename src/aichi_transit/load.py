"""Load GTFS zips into partitioned Parquet and expose them as DuckDB views.

Layout: parquet/<table>/feed_key=<key>/version=<sha12>/data.parquet
Every GTFS / GTFS-JP file (stops.txt, trips.txt, office_jp.txt, ...) becomes a table.
Columns are kept as text at this stage; typing happens in later, table-specific steps,
because feeds differ in which optional columns they include.
"""

from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

import duckdb

from . import config
from .typed.static import create_typed_views

# Non-GTFS artifact added by the repository's virus-scan pipeline (CP932 note).
IGNORED_MEMBERS = {"result.txt"}


def _table_name(member: str) -> str | None:
    name = Path(member).name
    if not name.endswith(".txt") or name.startswith("."):
        return None
    if name.lower() in IGNORED_MEMBERS:
        return None
    return name[:-4].lower()


def decode_gtfs_bytes(data: bytes, name: str = "") -> str:
    """GTFS files are UTF-8 (often with BOM); a few JP feeds use CP932/Shift-JIS."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return data.decode("cp932")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{name or 'GTFS file'}: neither UTF-8 nor CP932") from exc


def load_zip(
    zip_path: Path,
    feed_key: str,
    parquet_dir: Path = config.PARQUET_DIR,
    con: duckdb.DuckDBPyConnection | None = None,
) -> dict[str, int]:
    """Convert one GTFS zip to Parquet. Returns {table: row_count}."""
    version = zip_path.stem
    con = con or duckdb.connect()
    counts: dict[str, int] = {}
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            table = _table_name(member)
            if table is None:
                continue
            text = decode_gtfs_bytes(zf.read(member), member)
            if not text.strip():
                continue
            src = Path(tmp) / Path(member).name
            src.write_text(text, encoding="utf-8")
            out = parquet_dir / table / f"feed_key={feed_key}" / f"version={version}"
            out.mkdir(parents=True, exist_ok=True)
            target = out / "data.parquet"
            con.execute(
                f"""
                COPY (
                    SELECT * FROM read_csv(?, all_varchar=true, header=true,
                                           quote='"', escape='"', ignore_errors=false)
                ) TO '{target.as_posix()}' (FORMAT parquet)
                """,
                [src.as_posix()],
            )
            counts[table] = con.execute(
                f"SELECT count(*) FROM read_parquet('{target.as_posix()}')"
            ).fetchone()[0]
    marker = parquet_dir / "_complete" / f"{feed_key}__{version}.done"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("ok\n", encoding="utf-8")
    return counts


_VERSIONS_DDL = (
    "CREATE TABLE IF NOT EXISTS feed_versions ("
    "feed_key VARCHAR, version VARCHAR, rid VARCHAR, sha256 VARCHAR, "
    "downloaded_at TIMESTAMP DEFAULT now(), PRIMARY KEY (feed_key, version, rid))"
)


def create_views(
    db_path: Path = config.DB_PATH, parquet_dir: Path = config.PARQUET_DIR
) -> list[str]:
    """One view per GTFS table across all feeds and versions, plus `<table>_current`
    (only the version most recently downloaded as rid=current for each feed)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(db_path.as_posix())
    con.execute(_VERSIONS_DDL)
    tables = (
        sorted(p.name for p in parquet_dir.iterdir() if p.is_dir() and any(p.rglob("*.parquet")))
        if parquet_dir.exists()
        else []
    )
    for t in tables:
        glob = (parquet_dir / t / "**" / "*.parquet").resolve().as_posix()
        con.execute(
            f"""CREATE OR REPLACE VIEW {t} AS
                SELECT * FROM read_parquet('{glob}', hive_partitioning=true, union_by_name=true,
                    hive_types={{'feed_key': VARCHAR, 'version': VARCHAR}})"""
        )
        con.execute(
            f"""CREATE OR REPLACE VIEW {t}_current AS
                SELECT t.* FROM {t} t
                JOIN (
                    SELECT feed_key, arg_max(version, downloaded_at) AS version
                    FROM feed_versions WHERE rid = 'current' GROUP BY feed_key
                ) c USING (feed_key, version)"""
        )
    create_typed_views(con)
    con.close()
    return tables


def parquet_version_exists(
    feed_key: str, version: str, parquet_dir: Path = config.PARQUET_DIR
) -> bool:
    """True only if load_zip finished this feed version completely."""
    return (parquet_dir / "_complete" / f"{feed_key}__{version}.done").exists()


def record_version(
    feed_key: str, version: str, rid: str, sha256: str, db_path: Path = config.DB_PATH
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(db_path.as_posix())
    con.execute(_VERSIONS_DDL)
    con.execute(
        "INSERT OR REPLACE INTO feed_versions (feed_key, version, rid, sha256) VALUES (?,?,?,?)",
        [feed_key, version, rid, sha256],
    )
    con.close()
