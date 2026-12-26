# aichi-transit

[English](README.md) | [日本語](README.ja.md)

Open-source ML + LLM toolkit for Aichi Prefecture public transport open data
(GTFS-JP timetables, GTFS-RT, later xROAD traffic counts).

Built for the [公共交通オープンデータチャレンジ2026](https://challenge2026.odpt.org/ja/outline.html).
Code is Apache-2.0; each data feed keeps its own licence (see [ATTRIBUTION.md](ATTRIBUTION.md)).

## Benchmark & data charts

![Bilingual benchmark accuracy and execution success](docs/assets/benchmark_languages.svg)

![Benchmark v1 accuracy and execution success by category](docs/assets/benchmark_v1_categories.svg)

![Archived Aichi GTFS and GTFS-RT data coverage](docs/assets/data_archive.svg)

![Exploratory Model A2 delay anomaly baseline](docs/assets/a2_validation.svg)

Chart source data: [`docs/data/benchmark_summary.json`](docs/data/benchmark_summary.json),
[`docs/data/archive_stats.json`](docs/data/archive_stats.json),
[`docs/data/a2_validation.json`](docs/data/a2_validation.json).
Regenerate the SVGs with `uv run python scripts/build_charts.py`.

## Status (2026-12-24)

| Part | What it does | Status |
|---|---|---|
| Static ingest | 32 GTFS Data Repository feeds (versioned) + Nagoya SRT via ODPT Center → 33 Aichi feeds | ✅ daily ingest; Nisshin/Chiryu updates detected |
| Typed layer | Typed stops/routes/stop-times views, calendar/service-date expansion, RT protobuf → Parquet | ✅ |
| GTFS-RT collector | Chita, Owariasahi, Tokoname + Nagoya SRT (12 endpoints across 33 feeds), every 20 s | ✅ **running 24/7 via launchd + caffeinate**; ~99% last-24h coverage |
| Agent tools + MCP | 9 deterministic tools incl. multi-leg `plan_journey`, MCP stdio server, OpenCode Go provider, tool loop | ✅ |
| Drift + provenance | `drift` reports (static/RT coverage, field warnings), `pin-bench` manifests pinning benchmarks to feed versions | ✅ |
| Benchmark v0 | 128 bilingual questions (64 JA + 64 EN pairs), code-computed answers, eval harness | ✅ clean combined: 100% accuracy, 98.4% execution success |
| Benchmark v1 | v0 + 100 new multi-step/temporal/aggregate questions (50 JA/EN pairs) | ✅ held-out run 1: 96.9% accuracy / 93.9% execution success (JA 96.5/93.0, EN 97.4/94.7); 6 new categories 100% accuracy |
| Model A2 baseline | Robust z-score delay and headway-deviation baselines from archived GTFS-RT | ✅ exploratory; temporal validation [report](reports/a2_validation.md) · [baseline report](reports/a2_baseline_v0.md) |
| Demo app | FastAPI + MapLibre map + chat UI + benchmark/A2 results panel + `/api/plan` | ✅ minimal; UI redesign with Codex pending |
| Model A1 forecasting | 15–60 min traffic forecasting | ⏳ after 6–8 weeks of archived xROAD data |

Not yet included: Nagoya City Bus (BODIK), xROAD counts (terms pending). ODPT developer registration
and Challenge 2026 entry are complete; Challenge-Limited datasets (80, none Aichi) are not used.

## Quick start (macOS)

```bash
brew install uv git
uv sync
uv run pytest                          # offline tests (105 tests)

# Static timetables → Parquet + data/aichi.duckdb
uv run aichi-transit catalog           # feed list + ATTRIBUTION.md
uv run aichi-transit ingest            # 32 GTFS Data Repository current feeds
uv run aichi-transit ingest-odpt       # Nagoya SRT static GTFS-JP (ODPT Center, CC BY 4.0)
uv run aichi-transit summary

# GTFS-RT archive (run continuously on a host; Ctrl-C to stop)
uv run aichi-transit collect-rt --once # one snapshot; omit --once for 20–30 s loop
uv run aichi-transit extract-rt        # protobuf snapshots → typed Parquet + aichi_rt.duckdb

# Benchmark + agent (OpenCode Go + DeepSeek V4.1 Flash 1214)
uv run aichi-transit build-bench       # regenerate benchmark/benchmark_v0.jsonl (128 Q)
uv run aichi-transit build-bench-v1    # benchmark v1 (228 Q, adds multi-step/temporal)
uv run aichi-transit pin-bench         # manifest pinning v1 to current feed versions
uv run aichi-transit drift             # static/RT data coverage + drift warnings (JSON)
export OPENCODE_API_KEY=...            # or put it in .env; never commit secrets
uv run aichi-transit ask "知多市のあいあいバスで朝倉駅前の停留所は？"
uv run aichi-transit bench --limit 10 --results benchmark/results_smoke.jsonl
uv run aichi-transit bench --dataset benchmark/benchmark_v1.jsonl --limit 10

# Model A2 baseline (once RT history exists)
uv run aichi-transit delay-anomalies
uv run aichi-transit headway-anomalies

# Interfaces
uv run aichi-transit-demo              # http://127.0.0.1:8000/ map + chat UI
uv run aichi-transit-mcp               # MCP stdio server (agent tools)
```

Query directly:

```bash
duckdb data/aichi.duckdb "SELECT feed_key, count(*) FROM stops_current GROUP BY 1"
```

## Agent tools (Model B)

All tools query read-only DuckDB views and are shared by the CLI, MCP server and benchmark:
`list_feeds`, `search_stops`, `list_routes`, `departures_at_stop`, `find_trips`, `trip_stops`,
`feed_diff`, `query_sql` (read-only SELECT/WITH/DESCRIBE/SHOW, 200-row cap, file/network function
guardrails; attaches archived RT as `rt_db`), `plan_journey` (static multi-leg journey planner
with nearby walking transfers, max 2 transfers, GTFS times ≥24h; exposed at `POST /api/plan`).
Tool feed arguments accept canonical `feed_key` or exact publisher/service names.

- `src/aichi_transit/agent/tools.py` — tool implementations and JSON schemas
- `src/aichi_transit/agent/mcp_server.py` — MCP server (`aichi-transit-mcp`)
- `src/aichi_transit/agent/llm.py` — provider-agnostic interface; `OpenCodeGoProvider` primary
  - OpenCode Go Chat Completions endpoint: `https://opencode.ai/inference/go/openai/v1`
  - Model: `deepseek-v4.1-flash` (DeepSeek V4.1 Flash 1214); override via
    `AICHI_OPENCODE_MODEL` or `--model`
  - Auth: `OPENCODE_API_KEY` from an OpenCode Console key with Go access (loaded from `.env`;
    `OPENCODE_GO_API_KEY` is also accepted). Each conversation gets a stable
    `x-opencode-session` header and the project `User-Agent`.
  - Rate limiting: minimum interval between requests (`AICHI_LLM_REQUEST_INTERVAL_SEC`,
    default `1.0` s), retries with `Retry-After`/exponential backoff on HTTP 429/5xx and
    transport timeouts (`AICHI_LLM_MAX_RETRIES` default `3`, `AICHI_LLM_BACKOFF_BASE_SEC`
    default `2.0`), request timeout `AICHI_LLM_TIMEOUT_SEC` default `180` s, output cap
    `AICHI_LLM_MAX_TOKENS` default `2048`.
- `src/aichi_transit/agent/loop.py` — small tool-calling loop

## Benchmark

See [benchmark/README.md](benchmark/README.md) for methodology, per-category tables, failure
analysis and manifest pinning. All expected answers are computed by code from DuckDB, never
hand-written or generated by an LLM. `bench` reports accuracy and execution-success rate
separately for JA and EN.

| Benchmark | Questions | Accuracy | Execution success |
|---|---:|---:|---:|
| v0 (clean combined) | 128 (64 JA/EN pairs, 13 categories) | **100.0%** | **98.4%** |
| v1 held-out run 1 | 228 (114 JA/EN pairs, 19 categories) | **96.9%** (JA 96.5, EN 97.4) | **93.9%** (JA 93.0, EN 94.7) |

v1's six new categories all scored 100% accuracy; all 7 incorrect v1 answers were
`max_turns_exceeded`, not wrong computed facts. The exact held-out run is frozen in
`benchmark/results_v1_run1.*` with `benchmark/benchmark_v1.manifest.json` pinning the static
feed versions.

## Model A2 (anomalies, exploratory — not validated findings)

- **Data quirks:** the three Aichi RT feeds publish predicted absolute `arrival_time` /
  `departure_time` but no explicit delay fields or `start_date`; Owariasahi omits `stop_id`.
  Delay is derived as predicted time minus static scheduled time, inferring the JST service
  date from static seconds (including `24:00+` GTFS times); stop/route ids are enriched from
  static views.
- **Baselines:** median/MAD robust z-score per feed/stop/hour of day (JST) for delay and
  for consecutive-arrival headways; threshold 3.5; feed-wide fallback when group n < 5;
  MAD=0 falls back to std then 1 s. `fit_robust_baseline`/`apply_robust_baseline` separate
  training stats from scoring for strict time-based rolling validation.
- **Validation:** `reports/a2_validation.md` — rolling 2-day-warmup over Dec 19–23 service
  dates: 838/15,170 flags = 5.52% (Wilson 95% CI 5.17–5.90%); daily rates 2.5–10.1%
  (unstable, small feeds, no ground truth). Alerts dedupe 41,844 snapshots → 2 unique
  recurring Chita notices, so weak-label precision/recall is not yet meaningful.
- **No ground truth yet:** treat anomaly stats as exploratory until audited labels or
  better weak labels exist.

## Data layout

```
data/raw/<org>__<feed>/<sha12>.zip                          # untouched downloads, deduplicated
data/parquet/<table>/feed_key=<key>/version=<sha12>/        # one table per GTFS file
data/aichi.duckdb                                           # views: <table>, <table>_current, *_typed
data/raw_rt/<feed_key>/<kind>/<YYYY-MM-DD>/<ts>.pb.gz       # raw GTFS-RT snapshots
data/parquet_rt/<rt_table>/feed_key=.../capture_date=.../   # typed RT tables
data/aichi_rt.duckdb                                        # views: rt_trip_updates, rt_stop_time_updates,
                                                            #        rt_vehicle_positions, rt_alerts
benchmark/benchmark_v0.jsonl                                # generated bilingual benchmark (128 Q)
benchmark/benchmark_v1.jsonl                                # v1 benchmark (228 Q)
benchmark/benchmark_v1.manifest.json                        # pinned feeds/versions/hash for v1
reports/                                                    # A2 baseline + validation reports
docs/assets/                                                # SVG benchmark & data charts
docs/data/                                                  # chart source data (JSON)
scripts/build_charts.py                                     # regenerates docs/assets/*.svg
```

All static raw columns stay text; typed views convert times (`25:10:00` → `90600` seconds),
coordinates and service dates. GTFS files are decoded as UTF-8 (BOM tolerated) with CP932
fallback; Tokoname's non-GTFS `result.txt` artifact is skipped.

## Data sources and licences

- Timetables + GTFS-RT: [GTFS Data Repository](https://gtfs-data.jp/) (AIGID with the Japan Bus
  Information Association). Licences vary by feed; see [ATTRIBUTION.md](ATTRIBUTION.md).
- Nagoya SRT static GTFS-JP + GTFS-RT: [ODPT Center / CKAN](https://ckan.odpt.org/dataset) (public
  endpoints, CC BY 4.0). Challenge-Limited data (80 datasets, none Aichi) is not redistributed.
- Not yet included: Nagoya City Bus (BODIK), xROAD traffic counts (JARTIC).

Secrets belong in `.env`; `data/` and `.env` are gitignored.

## 日本語

日本語版の全文は [README.ja.md](README.ja.md) を参照してください。愛知県の公共交通オープンデータ
（GTFS-JP / GTFS-RT）を使ったオープンソースの ML + LLM ツールキットで、公共交通オープンデータ
チャレンジ2026 向けに開発しています。

## Licence

Code: Apache-2.0. Data keeps its original licence.
