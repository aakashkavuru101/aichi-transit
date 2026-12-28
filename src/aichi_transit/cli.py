"""Command line: `uv run aichi-transit --help`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import duckdb
import httpx
import typer

from . import config
from .agent.llm import LLMProviderError, OpenCodeGoProvider
from .agent.loop import run_agent
from .bench.build import DEFAULT_SERVICE_DATE, build_benchmark, load_jsonl, write_jsonl
from .bench.build_v1 import DEFAULT_V1_SERVICE_DATE, build_benchmark_v1
from .bench.harness import (
    BenchmarkAborted,
    format_summary,
    run_benchmark,
    write_results_jsonl,
    write_summary_json,
)
from .bench.manifest import build_manifest, verify_manifest, write_manifest
from .catalog import attribution_markdown, fetch_feeds, record_feeds, save_catalog
from .collect.gtfs_rt import archive_once, effective_interval, realtime_targets, run_collector
from .collect.odpt import ingest_odpt_static, odpt_attribution_markdown, odpt_feeds
from .collect.xroad import XroadAccessError, xroad_status
from .collect.xroad_archive import collect_once as collect_xroad_once
from .collect.xroad_archive import parse_bbox
from .collect.xroad_archive import run_collector as run_xroad_collector
from .download import download_all
from .load import create_views, load_zip, parquet_version_exists, record_version
from .quality.drift import rt_drift_report, static_drift_report
from .typed.rt import create_rt_views
from .typed.rt import extract_rt as extract_rt_archive

app = typer.Typer(help="Aichi public transport open data toolkit", no_args_is_help=True)


@app.command()
def catalog(pref: int = config.DEFAULT_PREF) -> None:
    """Fetch the feed list and write catalog.json + ATTRIBUTION.md."""
    feeds = fetch_feeds(pref)
    save_catalog(feeds, config.DATA_DIR / "catalog.json")
    md = attribution_markdown(feeds)
    if pref == config.DEFAULT_PREF:
        md += odpt_attribution_markdown()
    Path("ATTRIBUTION.md").write_text(md, encoding="utf-8")
    rt = [f for f in feeds if f.real_time.available]
    typer.echo(f"{len(feeds)} feeds for pref={pref}; {len(rt)} with GTFS-RT:")
    for f in rt:
        typer.echo(f"  - {f.organization_name} / {f.feed_name}")


@app.command()
def ingest(
    pref: int = config.DEFAULT_PREF,
    history: bool = typer.Option(False, help="Also fetch prev_1..3 and next_1 versions"),
) -> None:
    """Download feeds and load them into Parquet + DuckDB views."""
    all_feeds = fetch_feeds(pref)
    record_feeds(all_feeds, config.DB_PATH)
    feeds = [f for f in all_feeds if not f.feed_is_discontinued]
    rids = ("prev_3", "prev_2", "prev_1", "current", "next_1") if history else ("current",)
    typer.echo(f"Downloading {len(feeds)} feeds x {len(rids)} version(s)...")
    results = download_all(feeds, rids)
    con = duckdb.connect()
    for d in results:
        if d.new or not parquet_version_exists(d.feed_key, d.path.stem):
            counts = load_zip(d.path, d.feed_key, con=con)
            typer.echo(f"  + {d.feed_key} [{d.rid}] {counts.get('stop_times', 0)} stop_times")
        record_version(d.feed_key, d.path.stem, d.rid, d.sha256)
    tables = create_views()
    typer.echo(f"Done. Views in {config.DB_PATH}: {', '.join(tables)}")


@app.command("ingest-odpt")
def ingest_odpt_cmd() -> None:
    """Download and load the public ODPT Nagoya SRT static GTFS-JP feed."""
    try:
        result = ingest_odpt_static()
    except (httpx.HTTPError, OSError, ValueError, RuntimeError) as exc:
        typer.echo(f"ODPT ingest failed: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"{'loaded' if result.loaded else 'already loaded'} "
        f"{result.feed_key} version={result.version} "
        f"stop_times={result.tables.get('stop_times', 0)}"
    )
    typer.echo(f"Views refreshed in {config.DB_PATH}")


@app.command("collect-rt")
def collect_rt(
    pref: int = config.DEFAULT_PREF,
    once: bool = typer.Option(False, "--once", help="Fetch one snapshot of every feed, then exit"),
    interval: float | None = typer.Option(
        None, help="Seconds between snapshots (default: fastest feed interval, min 20 s)"
    ),
) -> None:
    """Archive raw GTFS-RT protobufs 24/7 into data/raw_rt/."""
    feeds = [f for f in fetch_feeds(pref) if not f.feed_is_discontinued]
    if pref == config.DEFAULT_PREF:
        feeds += odpt_feeds()
    targets = realtime_targets(feeds)
    if not targets:
        typer.echo(f"No GTFS-RT endpoints advertised for pref={pref}")
        raise typer.Exit(code=1)
    typer.echo(f"{len(targets)} GTFS-RT endpoints across {len(feeds)} feeds")
    if once:
        results = archive_once(targets)
        ok = [r for r in results if r.ok]
        typer.echo(f"stored/checked {len(ok)}/{len(results)} snapshots in {config.RT_DIR}")
        for r in results:
            if not r.ok:
                typer.echo(f"  ! {r.feed_key}/{r.kind}: {r.error}")
        return
    seconds = interval if interval is not None else effective_interval(feeds)
    typer.echo(f"Collecting every {seconds:g}s into {config.RT_DIR} (Ctrl-C to stop)")
    try:
        run_collector(targets, interval=seconds)
    except KeyboardInterrupt:
        typer.echo("Stopped.")


@app.command("collect-xroad")
def collect_xroad(
    pref: int = config.DEFAULT_PREF,
    once: bool = typer.Option(False, "--once", help="Poll recent xROAD slots once, then exit"),
    interval: float | None = typer.Option(
        None, help="Seconds between poll cycles (default: XROAD_COLLECT_INTERVAL_SEC or 60 s)"
    ),
    bbox: str | None = typer.Option(
        None, help="min_lon,min_lat,max_lon,max_lat (EPSG:4326); default: XROAD_BBOX"
    ),
) -> None:
    """Archive xROAD 5-minute/hourly traffic counts locally (terms-gated)."""
    status = xroad_status()
    if not status["ready"]:
        typer.echo(
            "xROAD access is not enabled: missing "
            f"{', '.join(status['missing']) or 'terms acceptance'}. "
            "Read the terms and set XROAD_TERMS_ACCEPTED=true in .env first."
        )
        raise typer.Exit(code=1)
    try:
        target_bbox = parse_bbox(bbox) if bbox else parse_bbox(config.XROAD_BBOX)
    except ValueError as exc:
        typer.echo(f"Invalid bbox: {exc}")
        raise typer.Exit(code=2) from exc
    if once:
        try:
            result = collect_xroad_once(pref_code=pref, bbox=target_bbox)
        except XroadAccessError as exc:
            typer.echo(str(exc))
            raise typer.Exit(code=1) from exc
        typer.echo(json.dumps(result.summary(), ensure_ascii=False))
        for err in result.errors:
            typer.echo(f"  ! {err}")
        return
    seconds = interval if interval is not None else config.XROAD_COLLECT_INTERVAL_SEC
    typer.echo(
        f"Collecting xROAD 5m/1h pref={pref} into {config.XROAD_DIR} "
        f"every {seconds:g}s (Ctrl-C to stop)"
    )
    try:
        run_xroad_collector(
            interval_sec=seconds,
            pref_code=pref,
            bbox=target_bbox,
        )
    except KeyboardInterrupt:
        typer.echo("Stopped.")


@app.command("extract-rt")
def extract_rt_cmd(
    rebuild: bool = typer.Option(False, help="Reprocess all raw snapshots and overwrite Parquet"),
) -> None:
    """Parse archived GTFS-RT protobufs into typed Parquet + DuckDB views."""
    stats = extract_rt_archive(rebuild=rebuild)
    tables = create_rt_views()
    typer.echo(
        f"files: seen={stats.files_seen} parsed={stats.files_parsed} "
        f"skipped={stats.files_skipped} errors={stats.errors}; "
        f"partitions: written={stats.partitions_written} skipped={stats.partitions_skipped}"
    )
    if stats.rows_written:
        rows = ", ".join(f"{k}={v}" for k, v in sorted(stats.rows_written.items()))
        typer.echo(f"rows written: {rows}")
    for msg in stats.error_messages:
        typer.echo(f"  ! {msg}")
    if tables:
        typer.echo(f"Views in {config.RT_DB_PATH}: {', '.join(tables)}")
    else:
        typer.echo("No RT snapshots found yet; run `aichi-transit collect-rt` first.")


@app.command()
def ask(question: str) -> None:
    """Ask the bilingual GTFS-JP agent using OpenCode Go (DeepSeek V4.1 Flash 1214)."""
    provider = OpenCodeGoProvider()
    try:
        result = run_agent(question, provider)
    except LLMProviderError as exc:
        typer.echo(f"LLM error: {exc}")
        raise typer.Exit(code=1) from exc
    if result.answer:
        typer.echo(result.answer)
    if result.error:
        typer.echo(f"[error] {result.error}")
        raise typer.Exit(code=1)
    typer.echo(
        f"[tools={len(result.tool_calls)} turns={result.turns} "
        f"tokens={result.input_tokens}+{result.output_tokens}]",
        err=True,
    )


@app.command("build-bench")
def build_bench_cmd(
    output: Annotated[Path, typer.Option("--output", "-o", help="Output JSONL path")] = Path(
        "benchmark/benchmark_v0.jsonl"
    ),
    service_date: Annotated[
        str,
        typer.Option(help="Service date used by date-dependent questions (YYYY-MM-DD)"),
    ] = DEFAULT_SERVICE_DATE,
) -> None:
    """Generate the bilingual benchmark with answers computed by code."""
    result = build_benchmark(service_date=service_date)
    path = write_jsonl(result.items, output)
    by_lang: dict[str, int] = {}
    by_cat: dict[str, int] = {}
    for item in result.items:
        by_lang[item["lang"]] = by_lang.get(item["lang"], 0) + 1
        by_cat[item["category"]] = by_cat.get(item["category"], 0) + 1
    typer.echo(f"Wrote {len(result.items)} questions to {path}")
    typer.echo("By language: " + ", ".join(f"{k}={v}" for k, v in sorted(by_lang.items())))
    typer.echo("By category: " + ", ".join(f"{k}={v}" for k, v in sorted(by_cat.items())))
    if len(result.items) < 100:
        typer.echo("Warning: fewer than 100 questions generated (check loaded feeds).")


@app.command("build-bench-v1")
def build_bench_v1_cmd(
    output: Annotated[Path, typer.Option("--output", "-o", help="Output JSONL path")] = Path(
        "benchmark/benchmark_v1.jsonl"
    ),
    service_date: Annotated[
        str,
        typer.Option(help="Service date used by v1 temporal questions (YYYY-MM-DD)"),
    ] = DEFAULT_V1_SERVICE_DATE,
    v0_service_date: Annotated[
        str,
        typer.Option(help="Service date for the retained v0 questions (YYYY-MM-DD)"),
    ] = DEFAULT_SERVICE_DATE,
) -> None:
    """Generate benchmark v1: v0 + multi-step/temporal/aggregate questions."""
    result = build_benchmark_v1(service_date=service_date, v0_service_date=v0_service_date)
    path = write_jsonl(result.items, output)
    by_lang: dict[str, int] = {}
    by_cat: dict[str, int] = {}
    for item in result.items:
        by_lang[item["lang"]] = by_lang.get(item["lang"], 0) + 1
        by_cat[item["category"]] = by_cat.get(item["category"], 0) + 1
    typer.echo(f"Wrote {len(result.items)} questions to {path}")
    typer.echo("By language: " + ", ".join(f"{k}={v}" for k, v in sorted(by_lang.items())))
    typer.echo("By category: " + ", ".join(f"{k}={v}" for k, v in sorted(by_cat.items())))
    if len(result.items) < 100:
        typer.echo("Warning: fewer than 100 questions generated (check loaded feeds).")


@app.command("pin-bench")
def pin_bench_cmd(
    dataset: Annotated[Path, typer.Option("--dataset", "-d", help="Benchmark JSONL to pin")] = Path(
        "benchmark/benchmark_v1.jsonl"
    ),
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output manifest JSON path")
    ] = Path("benchmark/benchmark_v1.manifest.json"),
) -> None:
    """Write a manifest pinning a benchmark to current static feed versions."""
    if not dataset.exists():
        typer.echo(f"Benchmark file not found: {dataset}")
        raise typer.Exit(code=1)
    items = load_jsonl(dataset)
    manifest = build_manifest(items)
    path = write_manifest(manifest, output)
    result = verify_manifest(items, manifest)
    typer.echo(
        f"Wrote {path}: {result['item_count']} questions / {result['pair_count']} pairs, "
        f"sha256={result['items_sha256'][:16]}..."
    )


@app.command("drift")
def drift_cmd(
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to write the JSON report"),
    ] = None,
) -> None:
    """Print static-feed and archived-RT data drift/coverage reports as JSON."""
    try:
        report = {"static": static_drift_report(), "rt": rt_drift_report()}
    except (FileNotFoundError, duckdb.Error) as exc:
        typer.echo(f"Drift report unavailable: {exc}")
        raise typer.Exit(code=1) from exc
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
        typer.echo(f"Wrote drift report to {output}")
    else:
        typer.echo(text)


@app.command("bench")
def bench_cmd(
    dataset: Annotated[Path, typer.Option("--dataset", "-d", help="Benchmark JSONL")] = Path(
        "benchmark/benchmark_v0.jsonl"
    ),
    limit: Annotated[
        int | None, typer.Option(help="Evaluate only the first N selected questions")
    ] = None,
    lang: Annotated[str | None, typer.Option(help="Filter language: ja or en")] = None,
    category: Annotated[str | None, typer.Option(help="Filter category")] = None,
    ids: Annotated[
        str | None,
        typer.Option("--ids", help="Comma-separated question IDs to run (e.g. for retries)"),
    ] = None,
    results: Annotated[
        Path | None,
        typer.Option("--results", help="Write per-question results JSONL (summary beside it)"),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(help="Override OpenCode Go model id (default: deepseek-v4.1-flash)"),
    ] = None,
    max_turns: Annotated[int | None, typer.Option(help="Max agent tool turns per question")] = None,
) -> None:
    """Evaluate an LLM agent on the bilingual benchmark and print JA/EN metrics."""
    if not dataset.exists():
        typer.echo(f"Benchmark file not found: {dataset}. Run `aichi-transit build-bench` first.")
        raise typer.Exit(code=1)
    items = load_jsonl(dataset)
    if ids:
        wanted = {part.strip() for part in ids.split(",") if part.strip()}
        items = [item for item in items if item.get("id") in wanted]
        if not items:
            typer.echo(f"No benchmark questions matched --ids {ids!r}")
            raise typer.Exit(code=1)
    provider = OpenCodeGoProvider(model=model)

    def _progress(index: int, total: int, result: dict) -> None:
        typer.echo(
            f"[{index}/{total}] {result['id']} correct={result['correct']} "
            f"exec={result['execution_success']}"
            + (f" error={result['error']}" if result["error"] else "")
        )

    try:
        rows, summary = run_benchmark(
            items,
            provider,
            limit=limit,
            lang=lang,
            category=category,
            progress=_progress,
            max_turns=max_turns,
        )
    except BenchmarkAborted as exc:
        typer.echo(f"Benchmark aborted: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(format_summary(summary))
    if results is not None:
        write_results_jsonl(rows, results)
        summary_path = results.with_suffix(".summary.json")
        write_summary_json(summary, summary_path)
        typer.echo(f"Results: {results}")
        typer.echo(f"Summary: {summary_path}")


@app.command("delay-anomalies")
def delay_anomalies_cmd(
    threshold: float = typer.Option(3.5, help="Robust z-score anomaly threshold"),
    min_group: int = typer.Option(
        5, help="Minimum observations per feed/stop/hour before group baseline is used"
    ),
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output Parquet path for scored delays")
    ] = Path("data/anomalies_delays.parquet"),
) -> None:
    """Model A2 baseline: robust z-score schedule-delay anomalies from archived RT."""
    from .models.anomaly import load_stop_time_delays, score_delays, summarize_scores

    try:
        df = load_stop_time_delays()
    except (FileNotFoundError, duckdb.Error) as exc:
        typer.echo(
            f"RT delay data unavailable: {exc}. "
            "Run `aichi-transit collect-rt` over time and `aichi-transit extract-rt` first."
        )
        raise typer.Exit(code=1) from exc
    if df.is_empty():
        typer.echo("No TripUpdate delay observations in the RT database yet.")
        return
    scored = score_delays(df, min_group=min_group, threshold=threshold)
    output.parent.mkdir(parents=True, exist_ok=True)
    scored.write_parquet(output)
    summary = summarize_scores(scored)
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))
    typer.echo(f"Wrote {scored.height} scored rows to {output} (exploratory; small sample likely)")


@app.command("headway-anomalies")
def headway_anomalies_cmd(
    threshold: float = typer.Option(3.5, help="Robust z-score anomaly threshold"),
    min_group: int = typer.Option(
        5, help="Minimum observations per feed/stop/hour before group baseline is used"
    ),
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output Parquet path for scored headways")
    ] = Path("data/anomalies_headways.parquet"),
) -> None:
    """Model A2 baseline: headway deviation / bunching anomalies from TripUpdates."""
    from .models.anomaly import load_predicted_arrivals, score_headways, summarize_scores

    try:
        events = load_predicted_arrivals()
    except (FileNotFoundError, duckdb.Error) as exc:
        typer.echo(
            f"RT headway data unavailable: {exc}. "
            "Run `aichi-transit collect-rt` over time and `aichi-transit extract-rt` first."
        )
        raise typer.Exit(code=1) from exc
    if events.is_empty():
        typer.echo("No predicted stop arrivals in the RT database yet.")
        return
    scored = score_headways(events, min_group=min_group, threshold=threshold)
    output.parent.mkdir(parents=True, exist_ok=True)
    scored.write_parquet(output)
    summary = summarize_scores(scored)
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))
    typer.echo(f"Wrote {scored.height} scored rows to {output} (exploratory; small sample likely)")


@app.command()
def summary() -> None:
    """Quick sanity check of what's loaded."""
    con = duckdb.connect(config.DB_PATH.as_posix(), read_only=True)
    q = """
        SELECT feed_key, count(DISTINCT stop_id) AS stops
        FROM stops GROUP BY feed_key ORDER BY stops DESC
    """
    for row in con.execute(q).fetchall():
        typer.echo(f"{row[0]:<45} {row[1]:>6} stops")


if __name__ == "__main__":
    app()
