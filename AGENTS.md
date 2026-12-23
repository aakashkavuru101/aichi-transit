# AGENTS.md: project brief for coding agents

Read this file fully before making changes. It applies to Claude Code, Codex and opencode.

## 1. What this project is

`aichi-transit` is an open-source toolkit that combines **predictive ML** and an
**LLM agent layer** over **Aichi Prefecture public transport open data**.

- **Purpose:** portfolio and open-source contribution. Not a commercial product.
- **Scope:** Aichi Prefecture only (prefecture code `23`). Keep the prefecture as a parameter
  (`--pref`) so the code works elsewhere, but don't add data or features for other prefectures.
- **Deadline:** first version submitted to 公共交通オープンデータチャレンジ2026 (ODPT + MLIT).
  - Applications close **2027-01-11 23:59 JST**.
  - First-round screening: 2027-01-23 to 01-24 (online, with hearings).
  - Awards: 2027-02-20 at INIAD Hall.
  - Entries must use data from the ODPT center or the GTFS Data Repository. PLATEAU and
    Project LINKS data are encouraged.
  - Source: https://challenge2026.odpt.org/ja/outline.html
- Development continues after the deadline.

## 2. Components and status

| # | Component | Description | Status |
|---|---|---|---|
| 0 | Static ingest | All Aichi GTFS-JP feeds, every version → Parquet + DuckDB views | **Done (v0.1)** |
| 1 | Collectors | Archive GTFS-RT (every 20–30 s) and xROAD traffic counts (every 5 min) 24/7 | Next |
| 2 | Extra static sources | Nagoya City Bus (BODIK), Nagoya SRT (ODPT) | Next |
| 3 | Typed layer | Typed, validated tables built from the raw text layer (times, dates, coords) | Planned |
| 4 | Model B: GTFS-JP agent | Japanese/English Q&A over GTFS-JP using tools (SQL, feed diff), packaged as an MCP server | Planned, **deadline priority** |
| 5 | Benchmark | Bilingual (JA/EN) benchmark, 100+ questions, answers computed by code, eval harness | Planned, **deadline priority** |
| 6 | Model A2: anomalies | Bus delay / headway (bunching) anomaly detection on archived GTFS-RT | Planned (early version by deadline) |
| 7 | Model A1: forecasting | Short-horizon (15–60 min) traffic volume forecasting per site | After 6–8 weeks of archived data |
| 8 | Demo app | Map + chat UI | Planned (minimal by deadline) |

### Deadline priority
Components 4 and 5 are the contribution most likely to stand out. No published benchmark or
open tool for Japanese-language questions over GTFS-JP was found in research (an inference,
not proof). Prior LLM + GTFS work is all US data, in English:
- "ChatGPT for GTFS" (arXiv 2308.02618)
- TransitGPT
- "Transit Pulse" (arXiv 2410.15016)
- ChatPlanner (arXiv 2606.15315)

Their lesson: don't put whole feeds in the prompt. Use tool-calling and code generation.

## 3. Data sources (verified unless marked)

| Source | What | Access | Licence | Notes |
|---|---|---|---|---|
| GTFS Data Repository `https://api.gtfs-data.jp/v2` | 32 Aichi feeds (live call 2026-12-15): community buses, Chita Bus, Aoi Kotsu, Meitetsu Tobu Kotsu, ferries | No key needed in testing; API is **beta** | Per feed: mostly CC BY 4.0, some CC0 1.0, Chiryu CC BY 2.1 JP | `/feeds?pref=23`, `/files`, `.../files/feed.zip?rid=prev_3..next_3`. The `feed.zip` path is from the docs and **not yet tested live**. Terms of use (kiyaku.pdf) **not yet read**. |
| GTFS-RT in the repository | Chita あいあいバス, Tokoname グルーン, Owariasahi あさぴー号 (20 s) | URLs come from the `/feeds` response (`real_time`) | Same as the feed | Real-time only, no history → must be archived |
| Nagoya City Bus GTFS-JP | BODIK dataset `231002_7109030000_bus-gtfs-jp` | Download | CC BY 4.0 | Static only; **no GTFS-RT found** |
| Nagoya SRT | ODPT dataset `nagoya_housing_city_planning_bureau_nagoya_srt_all_lines` | ODPT developer registration (pending) | CC BY 4.0 | GTFS + GTFS-RT (VehiclePosition, TripUpdates, Alert). Route 名駅名城ルート added 2026-09-11 |
| xROAD traffic counts (via JARTIC) | 5-min and hourly directional counts, national roads | Free, terms acceptance (pending) | Terms | ~20 min lag; 5-min data kept 1 month, hourly 3 months. **Coverage of Centrair toll roads unverified.** |
| Nagoya subway boardings | One-day average per station, FY2012–FY2024 | BODIK CSV | CC BY 4.0 | Annual only; context feature |
| Centrair traffic results | Monthly passengers (PDF) | Download | **Reuse terms unverified** | Context feature only |
| MLIT people-flow 1 km mesh | Monthly mean stay, 2019-01 to 2021-12, frozen | geospatial.jp | Government Standard Terms | Static demand-potential features |
| PLATEAU Nagoya | CityGML 3D city model | geospatial.jp | Gov. Standard Terms v2.0 | Optional; heavy to process |
| JMA weather, holidays | Exogenous features | — | **Terms unverified** | Verify before use |

**Not available. Don't build on them:**
- Meitetsu Bus GTFS and ridership.
- Any data from Aichi's autonomous-driving trials (no logs, ridership, APIs or code published).
- Boarding logs.

Anything about the autonomous trials must be labelled simulation/synthetic.

**Unrelated-looking but useful:** Nisshin's くるりんばす feed includes an autonomous bus route
(feed expires 2027-01-10). Chiryu's feed expires 2026-12-31. Watch both for replacements.

## 4. Architecture

```
collectors (24/7 host) ──► raw archive (protobuf/JSON, gzip) ──► Parquet (partitioned by date)
static ingest ──────────► data/raw/*.zip ──► data/parquet/<table>/feed_key=/version=/
                                                     │
                                             DuckDB views (data/aichi.duckdb)
                                                     │
                      ┌──────────────────────────────┼─────────────────────────┐
                 Model A1/A2 (ML)            Model B agent (LLM + tools)    Demo app
                                              └─ MCP server (GTFS-JP tools)
```

- **Raw layer is immutable and text-typed.** Never parse GTFS times as clock times:
  `25:10:00` is valid GTFS.
- **Versioning:** feeds are stored by content hash (`<sha12>.zip`). `feed_versions` records
  which hash was `current`/`prev_n`/`next_n` when. `<table>_current` views show the latest
  current version.
- **`feed_key` = `<organization_id>__<feed_id>`** everywhere.
- **The collector host is undecided** (small VPS / Oracle free tier / always-on Windows PC).
  Write collectors to run on any Linux or macOS machine via cron or systemd. No vendor lock-in.

## 5. Tech stack

- **Python 3.12**, `uv` for envs and deps, `ruff` (lint + format, line length 100), `pytest`
- **Data:** DuckDB, Parquet, Polars (preferred over pandas for new code), httpx, pydantic
- **GTFS-RT:** `gtfs-realtime-bindings` (protobuf)
- **ML:** LightGBM, Nixtla `mlforecast`/`statsforecast`, scikit-learn, Optuna, MLflow (local)
- **Deep models (optional, later):** N-HiTS/TFT via NeuralForecast. Run on Apple Silicon MPS
  or free cloud GPUs, never required for tests.
- **LLM:** OpenCode Go subscription (DeepSeek V4.1 Flash 1214, model id `deepseek-v4.1-flash`)
  via the OpenAI-compatible Chat Completions endpoint
  `https://opencode.ai/inference/go/openai/v1`. Authenticate with `OPENCODE_API_KEY` (loaded
  from `.env`). Send a stable `x-opencode-session` header per conversation, pace requests
  client-side, and retry 429/5xx with `Retry-After`/backoff. Keep the model call behind an
  interface so another provider (via Ollama/MLX) can be swapped in for reproducibility.
- **Agent:** tool-calling; LangGraph allowed. **MCP server** for GTFS-JP tools.
- **App:** FastAPI backend; React + TypeScript + MapLibre frontend.
- **Dev machine:** MacBook Pro 14" M1 Pro, 16 GB RAM (Apple Silicon, arm64).

## 6. ML evaluation rules

- Always report a **baseline**:
  - Forecasting: seasonal-naive (same slot last week).
  - Anomalies: robust z-score.
- **Forecasting:**
  - Validate with rolling-origin backtests.
  - Report MAE and MAPE per site and per horizon.
  - No random train/test splits on time series.
- **Anomalies:**
  - Compute schedule delay and headway deviation per stop and time of day.
  - GTFS-RT Alerts may be used as weak labels.
  - SRT has few routes and a short history, so label early results as exploratory.
- **Agent:**
  - Every benchmark answer must be computed by code from the data, never written by hand
    or by an LLM.
  - Report accuracy and execution-success rate, in Japanese and English separately.

## 7. Engineering rules

1. **Don't assume, verify.**
   - Before coding against an endpoint or file format, check the docs or a real response.
   - Mark anything unverified with `# UNVERIFIED:` in code and say so in the PR.
2. **Tests are offline.**
   - No network in `pytest`. Use fixtures (`tests/fixtures/`) and `httpx.MockTransport`.
   - Fixtures from real responses must say when they were captured.
3. **Never commit** `data/`, `.env`, API keys, ODPT/xROAD credentials, or downloaded datasets.
   Secrets go in `.env` (read via environment variables).
4. **Licences:**
   - Code is Apache-2.0.
   - Every data source keeps its own licence. Update `ATTRIBUTION.md` when adding a source.
   - CC BY data requires attribution in the app and README.
5. **Encoding:** UTF-8 everywhere. GTFS files may have a BOM. Japanese text must round-trip
   unchanged.
6. **Be polite to public APIs:**
   - Identify with the project user-agent.
   - Pause between requests (`config.REQUEST_PAUSE_SEC`).
   - Respect each source's update interval.
7. **Keep `--pref` working.** Don't hard-code Aichi IDs outside config or fixtures.
8. **Small PRs**, each with tests. Run `uv run ruff check . && uv run ruff format . && uv run pytest`
   before committing.
9. **Docs:** user-facing README sections in English and Japanese by the deadline. Code
   comments in English.
10. **No fabricated data.** Synthetic data is allowed only when clearly labelled (column,
    filename and docs).

## 8. Repository layout

```
src/aichi_transit/
  config.py      settings (env overridable)
  catalog.py     /feeds → Feed models, ATTRIBUTION.md
  download.py    versioned, deduplicated zip downloads
  load.py        zip → Parquet, DuckDB views, feed_versions
  cli.py         `uv run aichi-transit {catalog,ingest,summary}`
tests/           offline tests + fixtures
data/            gitignored
```

Planned modules: `collect/` (gtfs_rt.py, xroad.py), `typed/`, `models/` (anomaly.py,
forecast.py), `agent/` (tools.py, mcp_server.py), `bench/`, `app/`.

## 9. Milestones (to the 2027-01-11 deadline)

| Dates | Goal |
|---|---|
| Dec 16–20 | Collectors running 24/7 (GTFS-RT ×3, then SRT and xROAD once registered); Nagoya City Bus + SRT static ingest |
| Dec 21–Jan 3 | Typed layer; GTFS-JP agent tools + MCP server; benchmark v0 (100 questions) + harness |
| Dec 28–Jan 6 | Model A2 baseline on archived GTFS-RT |
| Jan 6–10 | Demo app, bilingual README, results table, submission |
| After Jan 11 | Model A1 forecasting, benchmark expansion, community feedback |

## 10. Open items (owner: Aakash)

- [ ] ODPT developer registration (needed for SRT)
- [ ] Accept xROAD/JARTIC API terms; check Aichi site coverage
- [ ] Read challenge entry rules (individual eligibility) and gtfs-data.jp terms
- [ ] Decide the collector host
- [ ] Confirm the `feed.zip` endpoint works live (first `ingest` run)
