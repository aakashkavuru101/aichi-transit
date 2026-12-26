# Bilingual Aichi GTFS-JP Benchmark v0

Generated on 2026-12-17 from the live Aichi DuckDB (32 current GTFS-JP feeds,
5,792 stops, default service date `2026-12-17`).

## Composition

`benchmark_v0.jsonl` has **128 questions**: 64 semantic pairs, each asked in Japanese
(`lang=ja`) and English (`lang=en`) with the same expected answer and answer type.
Every question includes its `pair_id`, `category`, `feed_key`, `service_date`, `params`,
`answer`, `answer_type`, and `question`.

| Category | Pairs | What it tests |
|---|---:|---|
| `feed_count` | 1 | total number of Aichi GTFS-JP feeds |
| `feed_operator` | 5 | publisher/organization for a named feed |
| `feed_license` | 5 | data licence for a named feed |
| `stop_count` | 5 | distinct stop count per feed |
| `route_count` | 5 | distinct route count per feed |
| `stop_search_name` | 6 | stop_id from a unique Japanese stop name |
| `stop_name_by_id` | 6 | stop name from stop_id |
| `departure_count` | 6 | scheduled departures at a stop on the service date |
| `earliest_departure` | 5 | earliest departure time (GTFS time) |
| `latest_departure` | 5 | latest departure time (includes `24:00+` times) |
| `travel_time` | 5 | minutes between first and last stop of a trip |
| `stop_sequence_count` | 5 | stop count on a trip |
| `route_serve_stop` | 5 | unique route serving a stop |
| **Total** | **64 pairs / 128 questions** | |

## Benchmark v1 (created 2026-12-21)

`benchmark_v1.jsonl` contains **228 questions = 114 mirrored JA/EN pairs**: v0 plus
**50 new pairs / 100 questions** across 6 harder multi-step / temporal / aggregate categories:

| New category | Pairs | What it tests |
|---|---:|---|
| `stop_routes_count` | 10 | distinct routes serving a stop (multi-route joins) |
| `stops_named_count` | 6 | distinct stop_ids sharing a name within a feed |
| `trips_on_date` | 8 | distinct trips active on a service date (calendar/weekday/exception expansion) |
| `longest_trip_stop_count` | 6 | max stops on any active trip in a feed/date (aggregation) |
| `earliest_pair_departure` | 10 | earliest scheduled departure from stop A to B on a date |
| `stop_pair_trip_count` | 10 | number of trips from A to B on a date |

Temporal questions use service date `2026-12-21` by default (override with
`--service-date`); retained v0 questions keep `2026-12-17`. Generate with:

```bash
uv run aichi-transit build-bench-v1
# writes benchmark/benchmark_v1.jsonl
uv run aichi-transit pin-bench       # writes benchmark/benchmark_v1.manifest.json
uv run aichi-transit bench --dataset benchmark/benchmark_v1.jsonl --results benchmark/results_v1_run1.jsonl
```

**Reproducibility / drift:** `benchmark/benchmark_v1.manifest.json` pins every referenced feed
key to its static feed version + SHA, records `service_dates`, item counts and a canonical
`items_sha256` of the 228 questions/answers. `uv run aichi-transit pin-bench` rebuilds/verifies
it. The v1 run uses a frozen copy of `aichi.duckdb` (`AICHI_DATA_DIR=data/bench_snapshot`) so the
daily 04:00 ingest cannot change expected answers mid-evaluation.

## v1 results (run 1, 2026-12-24)

Full held-out evaluation of `benchmark_v1.jsonl` on a frozen static DB snapshot
(`data/bench_snapshot/aichi.duckdb`), pinned manifest `benchmark_v1.manifest.json`.
Note: the frozen snapshot predates the Nagoya SRT (ODPT Center) addition; v0/v1 answers stay
pinned to that 32-feed snapshot. The live DB now has 33 Aichi feeds (32 GTFS Data Repository +
Nagoya SRT); regenerate a new benchmark version when evaluating updated coverage.
Artifacts: `results_v1_run1.jsonl`, `results_v1_run1.summary.json`, log `data/logs/bench_v1_run1.log`.
Runtime: 04:23–05:11 JST (~48 min). Model: `deepseek-v4.1-flash` via OpenCode Go.

| Language | Questions | Accuracy | Execution success |
|---|---:|---:|---:|
| Japanese (ja) | 114 | 96.5% (110/114) | 93.0% (106/114) |
| English (en) | 114 | 97.4% (111/114) | 94.7% (108/114) |
| **Overall** | **228** | **96.9% (221/228)** | **93.9% (214/228)** |

- Avg 3.73 turns/question; 5,947,385 input + 149,023 output tokens.
- All six new v1 categories scored **100% accuracy**: `stop_routes_count`,
  `stops_named_count`, `trips_on_date`, `longest_trip_stop_count`,
  `earliest_pair_departure`, `stop_pair_trip_count`.
- **7 incorrect, all `max_turns_exceeded`** (the agent kept exploring SQL/calendars
  after already finding evidence): `q0037_ja/en`, `q0043_ja`, `q0048_ja/en`, `q0053_ja`,
  `q0058_en`.
- **7 additional execution failures were `query_sql` Binder/SQL errors with correct final
  answers**: `q0044_ja`, `q0064_ja`, `q0095_ja/en`, `q0096_en`, `q0104_en`, `q0112_ja`.
  So all 7 factual errors are turn-budget loops, not wrong computed facts.
- Failure categories: departure_count 10/12, earliest_departure 9/10, latest_departure 8/10,
  travel_time 9/10, stop_sequence_count 9/10; the other 14 categories were 100% accuracy.
- Run policy: no question was retried or edited after seeing results; v1 stays held-out.
  A later resource-limit retry (higher `AICHI_AGENT_MAX_TURNS` / fixed tool prompt) should
  be reported separately, not folded into this run.

## Combined clean v0 result

`results_combined.jsonl` / `results_combined.summary.json` combine run 1 with the 4-item
retry substituted (128 questions): **JP/EN accuracy 100% each; execution success JA 96.9%,
EN 100%, overall 98.4%** (2 remaining execution failures are the model's own `query_sql`
tool errors on q0034_ja / q0058_ja, with correct answers).

## Answer integrity

- Expected answers are computed entirely by code in `src/aichi_transit/bench/build.py`
  from SQL/Python over DuckDB; none are handwritten or written by an LLM.
- Regenerate deterministically with:
  ```bash
  uv run aichi-transit build-bench
  ```
  Re-running against the same loaded feed versions produces the same question set.
- File layout: one JSON object per line (JSONL, UTF-8). JA and EN questions share a
  `pair_id` and identical `answer` / `answer_type`.

## Grading heuristics

`src/aichi_transit/bench/check.py` uses deterministic code, not an LLM judge:

- `text`: expected value(s) appear as normalized substrings (NFKC, case/whitespace folded).
- `number`: expected number appears after stripping dates, clock times, GTFS times and
  identifier-like tokens from the response (so dates like `2026-12-17` do not match count
  answers).
- `time`: expected `HH:MM:SS` matches a normalized clock time (`7:00`, `07:00:00`, `午前7時`).

These heuristics are intentionally conservative and documented; additional exact-match or
structured-output evaluation could be added in later versions.

## Running the evaluation

Requires `OPENCODE_API_KEY` in the environment (or `.env`). The default provider is OpenCode Go
with model `deepseek-v4.1-flash` (DeepSeek V4.1 Flash 1214). Requests are paced by a minimum
interval (`AICHI_LLM_REQUEST_INTERVAL_SEC`, default 1.0 s) and 429/5xx responses are retried
with `Retry-After`/exponential backoff (`AICHI_LLM_MAX_RETRIES` default 3,
`AICHI_LLM_BACKOFF_BASE_SEC` default 2.0); the benchmark itself runs questions sequentially.

```bash
uv run aichi-transit bench --results benchmark/results_run1.jsonl
uv run aichi-transit bench --lang ja --limit 20
uv run aichi-transit bench --category travel_time
uv run aichi-transit bench --ids q0052_en,q0053_ja --results benchmark/results_retry.jsonl
```

The harness runs the full tool-calling agent loop (`run_agent`) per question and prints a
Markdown table. Results JSONL stores each predicted answer, expected answer, correctness,
execution success, error, tool calls and token counts. The summary JSON reports by language
and by category.

Metrics:
- **Accuracy** = correct / questions.
- **Execution success rate** = agent produced a final answer without reaching the max-turn
  limit, every tool call succeeded, and no provider exception occurred. This is reported
  separately from accuracy because a tool failure can be recovered from or can yield a
  wrong answer independently.

## v0 results (run 1, 2026-12-17)

Model: `deepseek-v4.1-flash` (DeepSeek V4.1 Flash 1214) via OpenCode Go. Full
per-question output: `results_run1.jsonl`, summary: `results_run1.summary.json`.

| Language | Questions | Accuracy | Execution success |
|---|---:|---:|---:|
| Japanese (ja) | 64 | 96.9% (62/64) | 93.8% (60/64) |
| English (en) | 64 | 96.9% (62/64) | 96.9% (62/64) |
| Overall | 128 | 96.9% (124/128) | 95.3% (122/128) |

- Average 3.17 agent turns/question; 2,514,546 input + 60,969 output tokens.
- Accuracy was 100% in 12 of 13 categories. `travel_time` was 6/10; all 4 wrong
  answers were transient OpenCode Go **HTTP 503 “Account authentication is unavailable”**
  errors (`q0052_en`, `q0053_ja`, `q0053_en`, `q0054_ja`), not wrong reasoning.
- The 2 additional execution failures were the model issuing invalid `query_sql`
  queries (`q0034_ja`, `q0058_ja`), though both answers were still correct.
- Retry of the 4 provider-failed items (`results_run1_retry.jsonl` / `.summary.json`):
  **4/4 correct, 4/4 execution success** (all 100% on re-run, 2026-12-18 17:51 JST).
  `results_combined.jsonl` / `.summary.json` substitute these into run 1:
  **128/128 = 100% accuracy**, **126/128 = 98.4% execution success** (likely 4/4 provider
  retry + 2 model `query_sql` errors on q0034_ja / q0058_ja, answers still correct).
- Next: evaluate benchmark v1 (228 questions), then add real-time/RT questions once static
  and RT tools are exposed together.
