# Layer A: xROAD traffic volume forecasting readiness

Status: **terms accepted; local archive collector active; live metrics still pending
enough archived history**. The adapter, feature builder, baselines, LightGBM
evaluation and offline tests are implemented. `XROAD_TERMS_ACCEPTED=true` is set
locally (gitignored `.env`), and `aichi-transit collect-xroad` is running a polite
local archive under gitignored `data/xroad/` (raw payloads + tidy Parquet). No
real evaluation metrics have been produced yet; rolling-origin evaluation needs
sufficient history. A written clarification on publication/redistribution scope
was requested from the xROAD contact. The CLI entry point on a machine without
terms acceptance or local data still returns:

```json
{
  "status": "blocked",
  "reason": "blocked: no xROAD data/credentials",
  "message": "blocked: no xROAD data/credentials: local xROAD data file not found at data/xroad/traffic_observations.parquet. xROAD access is not configured in this environment (missing terms acceptance: ['XROAD_TERMS_ACCEPTED']); complete terms acceptance and archive xROAD observations before running.",
  "data_path": "data/xroad/traffic_observations.parquet",
  "xroad": {"ready": false, "terms_accepted": false, "api_token_configured": false, "missing": ["XROAD_TERMS_ACCEPTED"]}
}
```

All numbers in tests are **synthetic** and are never presented as real findings.

## 1. xROAD / JARTIC access, data and terms (research findings)

Primary sources read on 2026-12-27:

- xROAD portal, database entry 233 "常時観測交通量（国管理道路）":
  https://www.xroad.mlit.go.jp/database/233/
- JARTIC open traffic guidance site: https://www.jartic-open-traffic.org/
- API request specification (交通量 API 仕様書 / API リクエストの作成方法):
  https://www.jartic-open-traffic.org/action_method.pdf
- Data user guide (交通量データ利用の手引き):
  https://www.jartic-open-traffic.org/国土交通省交通量API仕様書（APIリクエストの作成方法）.pdf
- 交通量 API 利用規約 v3:
  https://www.jartic-open-traffic.org/xROAD%E4%BA%A4%E9%80%9A%E9%87%8FAPI%E6%A9%9F%E8%83%BD%E5%88%A9%E7%94%A8%E8%A6%8F%E7%B4%84v3.pdf
- JARTIC site terms: https://www.jartic.or.jp/attention/terms/
- JARTIC open data terms: https://www.jartic.or.jp/d/opendata/riyou_kiyaku.pdf
- JARTIC open data page: https://www.jartic.or.jp/service/opendata/
- MLIT press release (2025-05-12):
  https://www.mlit.go.jp/report/press/road01_hh_001930.html

### Access method

| Item | Finding | Source / status |
|---|---|---|
| Endpoint | `https://api.jartic-open-traffic.org/geoserver`, HTTP GET, WFS 2.0.0 `GetFeature` | Official spec (action_method.pdf) |
| Layers (`typeNames`) | `t_travospublic_measure_5m` (permanent counters, 5-min), `t_travospublic_measure_1h` (permanent, hourly), `t_travospublic_measure_5m_img` (CCTV/AI counters, 5-min), `t_travospublic_measure_1h_img` (CCTV, hourly) | Official spec and guidance |
| Required WFS params | `service=WFS`, `version=2.0.0`, `request=GetFeature`, `typeNames`, `srsName=EPSG:4326`, `outputFormat=application/json` (or `csv`), `exceptions=application/json`, `cql_filter` | Official spec |
| CQL filter | `道路種別=<1 or 3> AND 時間コード=YYYYMMDDhhmm AND BBOX(ジオメトリ,min_lon,min_lat,max_lon,max_lat,'EPSG:4326')`; time ranges (`>=`/`<=`) and `常時観測点コード` (8-digit zero-padded per spec) are also documented | Official spec; quoted vs unquoted field names both appear in examples — unquoted form was exercised in our probe |
| Output formats | GeoJSON (`application/json`) or CSV. CSV is documented but a third-party report says its line breaks are malformed; this adapter uses **GeoJSON only** | Official spec; CSV caveat: third-party, **UNVERIFIED** by us |
| Authentication | Spec overview table lists `認証方式 有`, but no credential parameter, user/password, consumer key or header is documented and every worked request example is unauthenticated. A read-only probe without any credential returned HTTP 200 GeoJSON on 2026-12-27. | Official spec + our probe; whether JARTIC may introduce/enforce auth later is **UNVERIFIED** |
| Registration / API key | No registration form or key issuance was found on the guidance site. Use is free of charge but requires agreement to the terms. | Guidance + API terms; **no API key configured here** |
| Rate limits | No numeric rate limit published. Terms prohibit "短時間における大量のアクセス" and other interference; operator may restrict access based on load. Adapter uses a configurable pause (default `config.REQUEST_PAUSE_SEC` = 1.0 s) between range requests and identifies itself with the project User-Agent. | API terms Art 3.3, 6.1(2) |
| Road type codes | Spec table: `1` = 高速自動車国道, `3` = 一般国道; examples and our probe used `3`. One error-handling note only mentions correcting to `3`; third-party observations report some expressway records. Adapter permits 1 or 3, default 3; road type 1 is **UNVERIFIED** live by us. | Spec; **UNVERIFIED** |

### Data characteristics, retention and backfill

- Directional counts by vehicle class: upper/lower direction (上り / 下り in the API;
  mapped by the adapter to `"up"` / `"down"`), each with small, large and
  unclassifiable counts. Units: **veh/5min** for 5-minute layers and **veh/hour**
  for hourly layers. The adapter's tidy `count` is `small + large + unknown`
  (null unknown treated as 0); for CCTV layers, where component counts are blank
  but the documented `自動車交通量` total exists, that total is used as fallback.
- Measurement interval convention: `時間帯`/`時間コード` `0600` for 5-minute data
  covers 06:00–06:04; for hourly data it covers 06:00–06:59. Timestamps are Japan
  Standard Time without a timezone field; the tidy frame stores **naive JST**
  without implicit timezone conversion.
- Publication latency: roughly 20 minutes after observation (xROAD entry says
  about 25 minutes before current time for 5-min values and about 85 minutes for
  hourly values; guidance/spec say about 20 minutes after observation / about 20
  minutes past each hour). Treat as approximate, not guaranteed.
- Retention: documented as **about one month for 5-minute values** and **about
  three months for hourly values**. There is no permanent history API; any longer
  archive must be built by continuous collection. A third-party report measured
  longer retention (~57 days for 5-min, ~119 days for hourly in 2026-09), but that
  is **not guaranteed** and may shrink; the adapter should not rely on it.
- Backfill/retrieval: historical slots within the retention window can be
  requested via `時間コード` ranges or repeated single-slot requests. Large ranges
  risk payload errors (specification and third-party report mention a ~6 MB
  response ceiling and a runtime out-of-memory error). Both can arrive as **HTTP
  200 with an error envelope and no `features` key**; out-of-retention queries
  return a valid empty `FeatureCollection`. The adapter validates the payload
  structure and raises `XroadResponseError` for error envelopes, and exposes
  single-slot and paced multi-slot fetching.
- Missing values / quality flags: rows can have blank counts and flags such as
  `停電`, `ループ異常`, `超音波異常`, `欠測` (permanent counters) or camera/weather
  flags such as `カメラプリセット位置`, `照度不足`, `気象影響による映像不良`
  (CCTV). The API says data are reference values, not official MLIT survey
  results, are not manually checked, and some sites are omitted due to failures.
  The adapter keeps missing rows with `count = None`, `quality_ok = False` and a
  `quality_flags` note rather than dropping or zero-filling them.

### Licence / attribution obligations

Two terms documents apply, and the API terms defer content-use conditions to the
distributing website's terms:

- 交通量API利用規約: free use; content is a reference value and not an official
  MLIT traffic survey; MLIT gives no warranty and may change/suspend/discontinue/
  delete data without notice; **attribution is mandatory** (API terms Art 5):
  - when a service uses the API: 「このサービスは、交通量API機能を使用していますが、
    サービスの内容は国土交通省によって保証されたものではありません。」 shown where
    end users can confirm it each time they use the service;
  - for published websites/materials: 「交通量API（国土交通省）機能による交通量(参考値)」
    and, when processed, 「国土交通省API機能による交通量(参考値)を加工して作成」;
  - must not present the content as if MLIT created it.
- JARTIC open data terms: reproduction, public transmission, translation and
  adaptation are permitted including commercial use; attribution to JARTIC and
  the page URL, a note when edited/processed, and no false representation of
  authorship are required; the terms state compatibility with CC BY 4.0.
- The separate JARTIC site terms restrict re-use of JARTIC site content; the open
  data terms (linked from the open data page) are the ones governing this open
  dataset according to the open data page and a third-party analysis. Legal
  sign-off remains an owner open item; the app/README attribution text must be
  added by the relevant owners before publication.

No schedule or implementation date commitments are implied by this report.

### Aichi coverage and Centrair toll road caveat

- Our one-off read-only probe (2026-12-27, `道路種別=3`, a bounding box covering
  Aichi and neighbouring prefectures, no credentials) returned GeoJSON features
  with `開発建設部／都道府県コード` `"23"` (Aichi, Chubu regional bureau 85) in both
  the 5-minute and hourly permanent-counter layers. This shows Aichi national-road
  counters are present in the open layer, but it is **not** a complete coverage
  census and no archive/evaluation was produced from it. The official open data
  is described as a subset of MLIT's ~2,600 national traffic counters, and some
  sites are withheld when out of service.
- The API scope is MLIT-managed national roads (直轄国道; road type 3 in the
  worked examples). **Centrair's toll access road (中部国際空港連絡道路) is not a
  national road under MLIT direct management, so coverage is expected to be
  absent; this is UNVERIFIED.** No counter on that toll road was identified in
  our probe, and no Aichi site inventory has been verified. Before using any
  site, query its area/layer, verify the site code and direction convention, and
  record coverage gaps. Do not assume coverage of Centrair, expressways or
  prefectural roads.
- Direction convention: the spec defines 上り/下り relative to route start/end
  points and notes that route re-numbering can invert direction; verify per site
  using the national traffic survey web map / location table as the spec
  suggests. The adapter does not guess route geometry.

## 2. Adapter implementation (`src/aichi_transit/collect/xroad.py`)

### Environment / configuration

No secrets have defaults. Names are chosen from the discovered docs where they
exist; authentication and bbox/site selection remain explicit caller inputs:

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `XROAD_TERMS_ACCEPTED` | **Yes for network access** | unset | Set to `true`/`1` only after reading the terms. Gates `fetch_*` and `xroad_credentials_present()`. No credential is needed by the documented unauthenticated WFS examples. |
| `XROAD_API_BASE` | No | `https://api.jartic-open-traffic.org/geoserver` | Override endpoint. |
| `XROAD_API_TOKEN` | No | unset | Forward-compatible optional bearer token (`Authorization: Bearer ...`). **UNVERIFIED** hook: no auth header is documented and our probe worked without it. |
| `XROAD_REQUEST_PAUSE_SEC` | No | `config.REQUEST_PAUSE_SEC` (1.0 s) | Pause between requests in `fetch_xroad_range`. |
| `XROAD_TIMEOUT_SEC` | No | `config.HTTP_TIMEOUT` (60 s) | HTTP timeout when the adapter creates its own client. |

`bbox` is a required `(min_lon, min_lat, max_lon, max_lat)` EPSG:4326 argument
instead of a hard-coded Aichi box, so the caller controls `--pref`/coverage.
`time_code` is required per request.

### Public API

- Readiness: `xroad_credentials_present() -> bool`, `terms_accepted() -> bool`,
  `xroad_status() -> dict` (readiness, missing env names, URLs; never exposes
  tokens), `require_xroad_access() -> None` (raises `XroadAccessError`).
- Request construction: `time_code_from_datetime`, `iter_time_codes`,
  `build_cql_filter`, `build_wfs_params`, `resolve_layer`, `LAYERS` mapping
  aliases `5m`/`1h`/`5m_img`/`1h_img` to WFS `typeNames`.
- Networking: `fetch_xroad_payload(...) -> dict` (raw GeoJSON),
  `fetch_xroad_observations(...) -> pl.DataFrame` (tidy),
  `fetch_xroad_range(time_codes, ...) -> pl.DataFrame` (paced backfill across
  multiple slots; sleeps between requests via injectable `sleep`). An injected
  `httpx.Client` is reused and not closed, enabling `httpx.MockTransport`
  tests. HTTP 404/5xx raise `httpx.HTTPStatusError`; timeouts raise
  `httpx.TimeoutException`; HTTP-200 error envelopes, missing/mistyped
  `features`, and non-JSON bodies raise `XroadResponseError`.
- Normalization: `normalize_xroad_payload(payload, *, layer=None) -> pl.DataFrame`.
  Handles all four layers by `id` prefix, layer flag, or tolerant Japanese
  property-name lookup (CCTV `（集計値）` suffixes and `小型大型判別不能交通量`
  variants are handled). Malformed features (missing site code, invalid
  timestamp, non-mapping properties) are skipped; genuine missing measurements
  are retained with null counts and quality flags.
- Persistence: `save_xroad_observations(frame, path, *, synthetic=False,
  write_csv=False) -> Path` writes to an **explicit** caller path with parent
  directories created; `synthetic=True` adds an `is_synthetic` column and CSV
  label. There is no default output path in the adapter and tests only write
  under `tmp_path`.

### Tidy schema (`OBSERVATION_SCHEMA`)

One row per `(site_id, direction, observed_at)`:

| Column | Type | Notes |
|---|---|---|
| `observed_at` | Datetime("us"), naive | Start of measurement interval, JST as published |
| `site_id` | String | `常時観測点コード` as returned (e.g. `"5110175"`) |
| `direction` | String | `"up"` = 上り, `"down"` = 下り |
| `count` | Int64 nullable | Total vehicles in interval (units below); null if unusable |
| `small_count`, `large_count`, `unknown_count` | Int64 nullable | Component counts; unknown null is treated as 0 in `count` |
| `unit` | String | `veh/5min` for 5-min layers, `veh/hour` for hourly layers |
| `layer` | String | `5m`, `1h`, `5m_img`, `1h_img` |
| `road_type` | String nullable | `道路種別` code (`"3"`, `"1"`) |
| `pref_code` | String nullable | `開発建設部／都道府県コード` (`"23"` for Aichi) |
| `regional_bureau_code` | Int64 nullable | `地方整備局等番号` (e.g. 85 Chubu) |
| `latitude`, `longitude` | Float64 nullable | First point of MultiPoint geometry (GeoJSON lon, lat order converted) |
| `quality_ok` | Boolean | True only when count is present and no abnormal fault flag was seen |
| `quality_flags` | String | Semicolon list of abnormal flags; `"missing"` when count is null without a flag |

Unit conversion is intentionally not done in the adapter: 5-minute counts remain
vehicles per 5 minutes and hourly counts remain vehicles per hour; use the
forecasting module's `aggregate_traffic(..., target_minutes=15|30|60, agg="sum")`
to obtain vehicles per 15/30/60 minutes.

### Offline test coverage (`tests/test_xroad.py`)

23 tests, all using synthetic payloads clearly labelled as synthetic and
`httpx.MockTransport`, with no network and no writes outside `tmp_path`:
normalization/schema/types for 5-minute, hourly and CCTV layers; unknown-count
null handling; partial/missing direction rows with flags; malformed feature
skipping; timestamp fallback; error envelopes; missing credentials gate without
network; request parameter/CQL checks; optional token header; HTTP 404/500/503;
timeouts; non-JSON bodies; paced multi-slot range fetch; explicit-path save with
synthetic label.

## 3. Forecasting pipeline (`src/aichi_transit/models/forecast_traffic.py`)

### Public API

- `TrafficModelConfig` (frozen dataclass of LightGBM settings),
  `TrafficEvaluationResult` (`status`, `reason`, `predictions`,
  `metrics_by_horizon`, `metrics_by_horizon_site`, `baseline_comparison`,
  `baseline_comparison_by_site`, `model_card`, `folds`,
  `to_summary_dict()`).
- `aggregate_traffic(...)`, `build_traffic_features(...)`,
  `evaluate_traffic_forecast(...)`, `traffic_feature_names(...)`,
  `resolve_series_cols(...)`, `predict_quantiles(...)` (optional quantile bands),
  `infer_freq_min(...)`, `load_local_xroad_observations(...)`,
  `xroad_data_path(...)`, `run_live_evaluation(...)`, `main(argv=None) -> int`.
- Shared contract usage: imports `rolling_origin_folds`, `metrics_by_group` and
  relies on the same `forecast_metrics` semantics from
  `aichi_transit.models.forecast` (no edits made there).

### Target definition and leakage boundary

A supervised example is identified by `(series, issue_at T, horizon_min H)`:

- `target_at = T + H` (interval-start timestamp; e.g. a 15-minute horizon from a
  06:00 5-minute issue targets the bucket starting 06:15).
- `target` = `count` at `target_at` (null near the end of history).
- Features at `T` use only values with timestamp `<= T`: lags at
  `T-1step`, `T-24h`, `T-7d`; slot lags at `target_at - 1d` and
  `target_at - 7d` (these remain `<= T` because `H <= 24h` is enforced);
  trailing rolling means/maxima over 15/30/60-minute windows ending at `T`;
  LOCF persistence; and forward-filled optional covariates at `T`.
- Calendar features are deterministic from `target_at`: `hour_sin/cos`,
  `minute_sin/cos`, `dow_sin/cos`, `is_weekend` (Monday=0, weekend Sat/Sun).
- `series_cols` defaults to `("site_id", "direction")` when the direction
  column has values (or exists on an empty frame), else `("site_id",). Site
  totals can be produced before feature building with
  `aggregate_traffic(series_cols=("site_id",), agg="sum", target_minutes=None)`.
- Rolling-origin folds are computed on **`target_at`** using the shared
  `rolling_origin_folds`: train rows have `target_at < test_start`, test rows
  `test_start <= target_at < test_end`. No target from the test window enters
  training; features for test rows still use only observations `<= issue_at`.
- Horizons must be positive multiples of `freq_min` and `<= 1440` minutes;
  otherwise `TrafficDataError` is raised (e.g. 15-minute horizon needs 5-minute
  data or 5m→15m resampling). Default 5-minute grid supports 15/30/60 minutes;
  hourly data supports a 60-minute horizon with `freq_min=60`.

### Resampling helper

`aggregate_traffic(observations, *, target_minutes=None, source_freq_min=5,
agg="sum"|"mean", series_cols=None, complete_only=True, ...)` truncates
timestamps into `target_minutes` bins (e.g. 5m→15m sum gives vehicles per 15
minutes) and, with `complete_only=True`, drops bins missing any expected
`target_minutes / source_freq_min` non-null observation so partial bins are not
silently under-counted. With `target_minutes=None`, rows sharing
`(series_cols, timestamp)` are combined (used to sum directions into a site
total).

### Features, baselines and model

- Numeric features: `lag_now`, `lag_prev_step`, `lag_24h`, `lag_168h`,
  `slot_lag_1d`, `slot_lag_7d`; `roll_mean_*`/`roll_max_*` for 15/30/60-minute
  trailing windows (windows shorter than the grid collapse to one step);
  calendar features listed above; optional numeric passthrough columns
  (e.g. `precip_mm`, `temperature_c`, `holiday_flag`). Categorical features:
  `site_id` and `direction` (if in series keys), mapped from training rows only
  into non-negative integer codes; unseen categories become missing (NaN) and
  are handled by LightGBM. Missing numeric values and NaNs pass through to
  LightGBM natively; timestamps must lie on the `freq_min` grid.
- Baselines (reported for every horizon overall and per series, all use the
  shared `forecast_metrics`; MASE scale is seasonal-naive):
  - `seasonal_naive`: same target slot previous week (`target_at - 7d`), else
    previous day (`target_at - 1d`), else LOCF persistence, else training median.
  - `persistence`: count at issue time `T` or last observed value `<= T` (LOCF),
    else training median.
  - `recent_window`: trailing 60-minute mean ending at `T`, else training median.
  - Training medians are computed from the fold's training rows only.
- Model: `LightGBM.LGBMRegressor` with small, fixed hyperparameters (default
  `regression_l1` objective, 120 trees, 15 leaves, learning rate 0.05,
  min_child_samples 20, subsample/colsample 0.8, `random_state=42`, `n_jobs=1`,
  deterministic). No tuning is performed on test folds; predictions are clipped
  at 0 because counts are non-negative. One model is fitted per horizon per
  fold; folds with fewer than `min_train_rows` training rows or unusable
  features/targets are skipped and recorded. Optional quantiles: configure
  `objective="quantile"` with `alpha`, or use `predict_quantiles(train, test,
  ...)` for multiple alphas on already-built horizon frames.
- Optional weather/holiday pass-through: columns supplied by the caller are cast
  to Float64 and forward-filled within each series to issue time; no external
  source is fetched. See section 5 for leakage/terms considerations.
- Output schema (`predictions`): series columns + `fold_id`, `horizon_min`,
  `issue_at`, `target_at`, `y_true`, `y_pred`, `y_naive`, `y_persistence`,
  `y_recent_window`. Metrics rows contain group columns plus `n`, `mae`, `rmse`,
  `wape`, `smape`, `mase`; `baseline_comparison` adds model/baseline MAE & RMSE,
  model WAPE/sMAPE/MASE and relative MAE improvements over each baseline
  (`None` when the baseline MAE is 0/absent). `model_card` records model type,
  library versions, target/units, features, categorical columns, pass-through
  columns, hyperparameters, baseline definitions, fold settings, leakage guard
  and status. Empty data or insufficient history returns
  `status="insufficient_data"` with empty predictions/metrics lists; it never
  invents metrics.

### Live/local entry point and environment

- Variables: `XROAD_DATA_PATH` (default
  `data/xroad/traffic_observations.parquet`), optional `XROAD_FREQ_MIN` and
  comma-separated `XROAD_HORIZONS_MIN` overrides. Without overrides, spacing is
  inferred from the local file (5 minutes → horizons 15/30/60; hourly → 60).
- `python -m aichi_transit.models.forecast_traffic [--data-path PATH]` prints a
  JSON summary; exit code 0 for `ok`/`insufficient_data`, 1 for `blocked`. It
  reads only a local Parquet/CSV archive and makes no network request. If the
  file is missing, empty, unreadable or lacks required columns, it returns
  `status="blocked"` and no metrics. If the file contains an `is_synthetic`
  column, the summary reports `input_synthetic_flag`.
- A local synthetic-file test verifies the local-read path without fabricating
  live results; it is labelled synthetic in code and tests only.

### Offline test coverage (`tests/test_forecast_traffic.py`)

13 tests, all offline on small synthetic Polars frames: feature names and
horizon targets/lags/calendar; one-week lags and slot lags; no future leakage
(counts and covariates mutated after a cutoff leave earlier features unchanged;
appending future rows leaves earlier features unchanged); covariate
forward-fill; short-history and missing-count baseline fallbacks; resampling
sum/mean/completeness and direction totals; rolling-origin fold integration,
metric agreement with shared `forecast_metrics`, baseline improvements and
output schema; unseen categorical sites and NaN passthrough columns; empty/tiny
data and invalid horizon/frequency handling; hourly grid and 5m→15m resampled
evaluation; optional quantile forecasts; blocked live CLI without data and
local synthetic-file path plus corrupt/empty file handling.

## 4. Validation summary

- `uv run ruff format` and `uv run ruff check` on the four owned Python files:
  passed.
- `uv run pytest tests/test_xroad.py tests/test_forecast_traffic.py -q`:
  **36 passed** (23 xROAD + 13 forecasting), no network, no repository data
  writes, labelled synthetic data only.
- Local archive collector (`src/aichi_transit/collect/xroad_archive.py`,
  `tests/test_xroad_archive.py`): 11 offline tests cover recent-slot alignment,
  pref filtering, immutable raw `.json.gz` writes, empty-slot retry, error
  isolation, pacing, recovery from raw files, hourly units and the terms gate.
  The daemon runs every 60 s with ~1 s pacing, polls 6 h of 5-minute slots and
  12 hourly slots for catch-up, and stores data only under `data/xroad/`.
- Real-data evaluation metrics: **none yet** (archive is accumulating; no
  fabricated metrics).

## 5. Weather / exogenous integration considerations

- No JMA, holiday-calendar or other external provider is called by this code.
  JMA weather terms and holiday source terms are **unverified** per AGENTS.md and
  must be reviewed before integrating any external data.
- Use `passthrough_cols=("precip_mm", "temperature_c", "holiday_flag", ...)` with
  numeric columns attached to observation rows. The feature builder forward-fills
  each covariate to issue time `T`, so only values at or before `T` can enter a
  training/inference row.
- **Leakage warning:** observed weather at target time `T+H` is future
  information at issue time and must not be used as a feature. For operational
  forecasts, feed weather forecasts that are known at `T` (e.g. forecast issued
  `<= T`) or lagged observations; never join future observed weather. The
  no-leakage test mutates covariates after a cutoff and verifies earlier features
  are unchanged. If forecast weather is supplied, its valid/issue times must be
  aligned to the observation grid by the caller (this module does not as-of
  join a separate forecast table).
- `holiday_flag` is treated as an optional numeric passthrough; the caller owns
  sourcing and licensing. Calendar cyclic features are computed purely from
  timestamps without a holiday library.

## 6. What must be true to enable live evaluation

1. Read and accept the JARTIC site terms, the 交通量API利用規約 and the JARTIC
   open data terms; set `XROAD_TERMS_ACCEPTED=true` only after acceptance. No API
   key/registration was found, but keep `XROAD_API_TOKEN` available in case
   JARTIC introduces auth.
2. Define the Aichi `bbox` (and road type) explicitly, verify candidate sites and
   direction conventions via the WFS response, and confirm whether Centrair toll
   road and expressway coverage exist (currently unverified/expected absent for
   the toll road).
3. Archive xROAD observations with `fetch_xroad_observations` /
   `fetch_xroad_range` using polite pacing and bounded request windows; persist
   with `save_xroad_observations` outside version control (never commit `data/`).
   Retention is limited (~1 month for 5-minute; ~3 months for hourly by
   documentation), so long-horizon history and weekly seasonality require
   continuous archiving going forward.
4. Once a local archive spans enough time for rolling-origin folds (and ideally
   multiple weeks for weekly lags), run
   `uv run python -m aichi_transit.models.forecast_traffic` or
   `run_live_evaluation(data_path=...)` to produce real per-horizon/per-site
   metrics against the baselines and a populated model card. Treat API traffic
   counts as reference values (not official MLIT survey results) in all reporting.
5. Add the required attribution/disclaimer texts in the app/README/ATTRIBUTION
   files (owned by the relevant workers) and complete legal review of terms.

Until steps 1–4 are complete, the honest status is **blocked: no xROAD
data/credentials; no real metrics**.
