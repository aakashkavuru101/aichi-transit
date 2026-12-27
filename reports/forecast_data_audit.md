# Forecast data audit and feature feasibility (bus GTFS-RT, xROAD traffic, JMA weather)

Audit snapshot: **2026-12-27 16:03:14 JST** (2026-12-27T07:03:14 UTC).
Machine-readable numbers: [`docs/data/forecast_data_audit.json`](../docs/data/forecast_data_audit.json).
Reproduce: `uv run python scripts/audit_forecast_data.py` (read-only DuckDB; no network).

Provenance: `data/aichi_rt.duckdb` (mtime 2026-12-27 15:39:21 JST) and
`data/aichi.duckdb` (mtime 2026-12-27 05:07:37 JST), plus raw archive scan of
`data/raw_rt/`. No files in `data/` were written. The live collector was still appending
during the audit; the JSON records timestamps and counts for this snapshot.

## Verdicts at a glance

| Layer | Verdict | Main reason |
|---|---|---|
| Bus delay, 15 min | **Feasible now** as a proxy-label baseline study | 18,205 leakage-safe events across 4 feeds; 11 service dates for 3 bus feeds |
| Bus delay, 30 min | **Conditionally feasible** | 12,466 events, but Tokoname contributes only 205 |
| Bus delay, 60 min | **Thin / exploratory only** | 6,083 events (19% of events), only Chita + Owari; Tokoname 0, SRT 5 |
| Bus headway / bunching | **Not feasible as supervised bunching target now** | 26,964 headway pairs but only 51 (<0.2%) are <5 min; bunching is almost nonexistent in these small feeds |
| xROAD traffic | **Blocked locally; technically accessible** | No local data/collector; API works unauthenticated in a live test; terms acceptance and redistribution clarity are open |
| JMA weather | **Not advisable now for bus; optional later for traffic** | No local weather archive; past forecasts are not freely backfillable; short bus history cannot support weather effects |

## A. Bus GTFS-RT audit

### A1. Coverage, volume, freshness

Freshness at snapshot: every feed's latest extracted `captured_at` is **2026-12-27
15:37:23 JST**, i.e. **25.9 min** old. Raw polling continued to 16:03:12 JST; **77 raw
trip_update files per feed** are newer than the latest DB capture (pending extraction). This
is an extraction lag, not necessarily feed lag. Freshness should be monitored separately from
feed availability.

| Feed | Service dates | Captured range (JST, STU) | STU rows | Events | Non-empty snapshots (raw files) | Raw empty poll estimate | Trips/stops/routes (static; RT enriched) |
|---|---:|---|---:|---:|---:|---:|---|
| `chitacity__chita-aiaibus` | 11 (Dec 17–27) | 12-17 08:07 → 12-27 15:37 | 1,267,050 | 6,783 | 17,444 (38,192) | 20,671 | 41/119/4; 41/119/4 |
| `nagoyacity__srt` | 1 (Dec 27) | 12-27 08:20 → 12-27 15:37 | 15,143 | 105 | 1,292 (1,950) | 581 | 20/11/2; 16/11/2 |
| `owariasahicity__communitybus` | 11 (Dec 17–27) | 12-17 08:10 → 12-27 15:37 | 1,835,365 | 14,582 | 16,138 (38,192) | 21,977 | 76/169/4; 56/169/4 |
| `tokonamecity__Gruun` | 11 (Dec 17–27) | 12-17 08:07 → 12-27 15:37 | 674,204 | 10,522 | 22,297 (38,193) | 15,819 | 108/98/5; 108/98/5 (raw 111) |
| **Total** | | | **3,791,762** | **31,992** | | | |

Other RT table rows: `rt_trip_updates` 161,978; `rt_vehicle_positions` 162,006;
`rt_alerts` 60,419 (all Chita, 2 unique alert entities/texts — recurring service notices,
not useful labels).

Coverage quirks:

- **SRT has one day only** (105 events, 08:20–15:37 JST). Static has 20 trips; RT saw 16.
  Exclude SRT from model training/evaluation claims until it accumulates history.
- Coverage is uneven. Dec 17 starts at 08:07–08:10 and ends ~08:51; Dec 18 has low
  snapshot counts across feeds; Dec 19 stops ~18:03 for Owari; some later days are partial
  for Owari; Dec 27 ends ~15:37. Dec 17–18 show visibly fewer events per feed.
- Static trips never seen in RT: Owari 20/76, SRT 4/20. Tokoname RT has 3 trip_ids (1,519
  rows, 0.23%) matching no current static stop_times; excluded from delay/forecast tables.
- Service dates inferred from predicted time + static schedule match static
  `service_active_dates` with **0 mismatches** for all feeds (active dates cover observed
  dates; no static active date missing in observed range).

### A2. Snapshot cadence and empty snapshots

- Raw polling cadence: **median 20 s, p90 21 s** for every feed (collector polls every
  ~20 s). Raw trip_update files per feed: ~38.2k (SRT ~1.95k).
- Non-empty snapshot cadence: median 20 s, p90 21 s; p99 58 s (Tokoname), otherwise 21 s.
  DB snapshot gaps include overnight/off-service periods (max gaps 59–64k s) and early
  collector gaps (3 feeds: 78 gaps >300 s within polling, 2 gaps >1 h; up to ~12.6 h).
- **Empty snapshots are frequent**: e.g. Chita 20,671 of 38,192 raw polls (54%) are empty
  (mostly off-service hours); Owari 21,977 (58%); Tokoname 15,819 (41%); SRT 581 (30%,
  before service start). DB tables omit empty snapshots entirely, so row-presence cannot be used
  as a sampling grid; features must be time-indexed, not snapshot-row-indexed.
- No duplicate rows within an event-snapshot (`0` across all feeds and in joined table).

### A3. Field quirks (schema findings)

| Quirk | Chita | SRT | Owari | Tokoname |
|---|---|---|---|---|
| Explicit `arrival_delay`/`departure_delay` rows | 0 | 0 | 0 | 0 |
| `arrival_time` / `departure_time` non-null | 1,260,760 / 1,222,579 | 15,143 / 11,979 | 1,835,365 / **0** | 669,982 / 609,653 |
| `stop_id` non-null | all | all | **0** (filled by static trip+seq) | all |
| `route_id` non-null in STU / TU | 0 / 0 | 0 / 0 | all / all | 0 / 0 |
| `direction_id` non-null in STU / TU | 0 / 0 | 0 / 0 | 0 / all | 0 / 0 |
| `start_date` non-null | 0 | 0 | 0 | 0 |
| `stop_schedule_relationship = NO_DATA` | 5,219 | 0 | 0 | 2,195 |
| Rows without any predicted time | 6,164 | 0 | 0 | 3,507 |
| Static join unmatched | 0 | 0 | 0 | 1,519 rows (3 trips; 8 stop IDs) |
| `vehicle_positions` lat/lon non-null | 30,409 / 32,248 | 2,293 / 2,293 | 75,003 / 75,003 | 52,234 / 52,462 |
| `vehicle_positions` speed non-null | **0** | **0** | **0** | **0** |
| `trip_timestamp` non-null / `delay` non-null | 32,241 / 0 | 2,292 / 0 | **0** / 0 | 52,446 / 0 |

Consequences: delays **must be derived** (`predicted absolute epoch − static schedule epoch`,
departure-preferred; service date inferred in JST via `date_JST(pred) - floor(sched_sec/86400)`).
Route/direction must be filled from `trips_current`; Owari stop IDs from static
`stop_times_typed` by `(trip_id, stop_sequence)`. `speed` is unusable; vehicle positions are
usable only for lat/lon/status/time. Alerts are too sparse to be labels.

### A4. Derived delay distribution

Event-level target = **final pre-arrival prediction** (last snapshot with
`captured_at <= predicted time` at that stop). All 31,992 events have one. Row-level stats
are shown only to expose pseudo-replication.

| Feed | Row-level n / median / p95 | Event n | Event mean | Median | p05 | p95 | >300 s | >900 s | Negative |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chita | 1,260,886 / 125.0 s / 488.0 s | 6,783 | 194.1 s | 142.0 s | 0.0 s | 598.9 s | 21.6% | 0.3% | 2.1% |
| SRT | 15,143 / 0.0 s / 123.9 s | 105 | -27.8 s | 0.0 s | -404.4 s | 117.4 s | 0.0% | 0.0% | 17.1% |
| Owari | 1,835,365 / 210.0 s / 1,031.0 s | 14,582 | 382.8 s | 255.0 s | 19.0 s | 1,177.9 s | 44.4% | 9.0% | 0.0% |
| Tokoname | 669,178 / 108.0 s / 351.0 s | 10,522 | 166.4 s | 110.0 s | 0.0 s | 391.0 s | 8.3% | 2.9% | 4.3% |

- Row-level vs event-level differs (e.g. Owari row median 210 s vs event median 255 s;
  long trips contribute many rows), so training/evaluation must aggregate or weight by
  event/time, not treat the 3.79M rows as independent samples.
- Per-hour (final-pre event median range): Chita 61–247 s (peak hour 18, 247 s; min hour 7,
  61 s); Owari 148–888 s (peak hour 18, 888 s; min hour 9, 148 s); Tokoname 51–204 s (peak
  hour 6, 204 s; min hour 21, 51 s); SRT 0 s in all observed hours (3–15 events/hour). Full
  hourly rows are in JSON `delay.by_hour_final_pre`.
- Per-day event counts and median final delay (seconds; full stats in JSON):

| Service date | Chita events (median) | Owari events (median) | Tokoname events (median) | SRT events (median) |
|---|---:|---:|---:|---:|
| 12-17 | 308 (145) | 1,070 (198) | 452 (86) | — |
| 12-18 | 527 (236) | 1,600 (267) | 1,102 (114) | — |
| 12-19 | 261 (337) | 930 (326) | 1,030 (132) | — |
| 12-20 | 524 (49) | 930 (131) | 925 (104) | — |
| 12-21 | 796 (128) | 1,676 (272) | 1,137 (104) | — |
| 12-22 | 796 (136) | 1,673 (330) | 1,058 (111) | — |
| 12-23 | 796 (160) | 1,675 (209) | 963 (121) | — |
| 12-24 | 796 (113) | 1,678 (316) | 1,182 (109) | — |
| 12-25 | 796 (177) | 1,673 (299) | 1,114 (112) | — |
| 12-26 | 592 (193) | 932 (245) | 972 (119) | — |
| 12-27 | 591 (101) | 745 (125) | 587 (91) | 105 (0) |

- Day drift is material: Chita median ranges 49–337 s; Owari 125–330 s; Tokoname's p90
  spikes to 1,779 s on 12-23 (mean 380.3 s vs 92–223 s on its other days) while its median
  stays 121 s. Owari has the largest persistent delays (44% of events >5 min). SRT is mostly
  on time/early.

### A5. Staleness, missingness, and last-observed risk

| Metric | Chita | SRT | Owari | Tokoname |
|---|---:|---:|---:|---:|
| Snapshots per event (median / p90) | 213 / 269 | 161 / 172 | 119 / 256 | 74 / 99 |
| Consecutive predictions unchanged | 57.5% | 88.0% | 9.1% | 54.8% |
| Rows captured after predicted time | 50.5% | 44.4% | 1.2% | 51.6% |
| Rows captured >60 s after predicted time | 48.7% | 41.3% | 0.0% | 46.0% |
| Events where last observed ≠ final pre-arrival | 87.9% (5,959/6,783) | 72.4% (76/105) | 65.0% (9,478/14,582) | 79.0% (8,309/10,522) |
| Median last-observed minus final-pre snapshot | 1,878 s | 606 s | 20 s | 546 s |
| Final pre-arrival lead time (pred − capture), median / p95 | 13 s / 462 s | 56 s / 1,021 s | 15 s / 604 s | 13 s / 223 s |
| First seen before scheduled time, median / p10 / p90 | 1,733 / 256 / 3,997 s | 1,671 / 584 / 3,406 s | 2,548 / 423 / 4,697 s | **400 / 36 / 1,185 s** |
| Header timestamp − captured_at (median) | 0 s | +1 s | −12 s | 0 s |

Key findings:

- **Do not use the last observed snapshot as target**: it is post-arrival in 44–52% of rows
  for Chita/SRT/Tokoname and differs from the final pre-arrival value in 65–88% of events.
  For Chita/Tokoname, roughly half of all STU rows are predictions already in the past.
- **Do not treat all rows/snapshots as samples**: per-event snapshots are 74–213 median;
  effective independent sample size is the event count (31,992), not 3.79M rows.
- **Tokoname is the horizon bottleneck**: trips first appear a median 400 s (6.7 min)
  before scheduled time; only 205/10,522 events are visible ≥30 min ahead and **0** ≥60 min.
  Chita/Owari/SRT first-seen medians are ~28–42 min.
- Final pre-arrival lead is only ~13–15 s (SRT 56 s) for the last pre-arrival snapshot;
  some events have `pred == captured_at` or negative lead (p05 negative for SRT/Tokoname).
- Header/capture lag is ~0 s; collector/extractor freshness (above) is the real latency.

### A6. Candidate target definitions and leakage-safe sample sizes

Definitions (in JSON `methodology`):

1. **Final pre-arrival delay (recommended proxy target)** — delay of last snapshot with
   `captured_at <= predicted time` for each event. 31,992 events (all feeds). Proxy only:
   no ground-truth arrival exists.
2. **Last-observed delay (not recommended)** — last snapshot regardless of time; 31,992
   events but post-arrival/stale as above.
3. **Horizon samples** — at prediction cutoff `t0`, use only snapshots with
   `captured_at <= t0`; target is the final pre-arrival delay of the event:
   - *schedule-anchored*: `t0 = scheduled stop time − h`; sample usable only if the target
     snapshot is strictly after `t0`. This is the strict no-leakage count; cutoff is known
     from static schedule before prediction.
   - *target-anchored*: `t0 = final pre-arrival predicted time − h`; uses future target
     time to select the cutoff, so it is an upper-bound/sensitivity count only.
   - *rows_sched_ahead*: joined STU rows whose scheduled time is ≥ h after capture (row
     volume, not independent samples).

| Feed | Events | 15m sched-anchored | 15m target-anchored | 30m sched-anchored | 30m target-anchored | 60m sched-anchored | 60m target-anchored |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chita | 6,783 | 4,791 | 5,000 | 3,221 | 3,615 | 1,067 | 1,267 |
| Owari | 14,582 | 11,123 | 11,654 | 8,992 | 9,567 | 5,011 | 5,891 |
| Tokoname | 10,522 | 2,210 | 3,204 | 205 | 329 | **0** | **1** |
| SRT | 105 | 81 | 81 | 48 | 48 | 5 | 2 |
| **Total** | **31,992** | **18,205** | **19,939** | **12,466** | **13,559** | **6,083** | **7,161** |

Rows scheduled ≥h ahead (joined rows): 15m 1,482,565; 30m 901,209; 60m 209,723 (Chita
345,022/182,041/27,592; Owari 1,092,250/713,362/182,108; Tokoname 39,953/3,454/0; SRT
5,340/2,352/23).

**Headway feasibility:**

- Headway pairs from consecutive final pre-arrival predictions within
  `(feed, route, direction, stop, service_date)`, excluding same-trip repeats: 26,964 pairs
  total (Chita 5,292; Owari 12,530; Tokoname 9,062; SRT 80). Median headway 4,865.5 s
  (~81 min). Per feed medians: Chita 6,669 s, Owari 4,246 s, Tokoname 5,253 s, SRT 3,600 s.
- **Bunching proxy (<300 s)**: 51 pairs (0.19%): Tokoname 50 (0.55%), SRT 1 (1.25%),
  Chita/Owari 0. `<600 s`: 80 pairs total. Observed-to-scheduled headway ratio median ≈1.0;
  median |observed − scheduled| headway 106.5 s (Chita), 162 s (Owari), 57 s (Tokoname),
  38 s (SRT).
- Headway horizon availability (schedule-anchored, both trips seen before cutoff and
  current trip's target snapshot after cutoff): 15m 15,224 pairs; 30m 10,581; 60m 5,184
  (Chita 3,875/2,698/926; Owari 9,522/7,679/4,258; Tokoname 1,767/171/0; SRT 60/33/0).
  Requiring both previous and current targets after cutoff leaves 5 pairs at 15m, 41 at
  30m, 1,531 at 60m (preceding bus usually has already passed at long headways).
- Headway data are too sparse for supervised bunching classification. Delay forecasting is
  the defensible first target; headway deviation can be a secondary descriptive/regression
  target (continuous seconds or ratio) with wide uncertainty.

## B. xROAD traffic volume feasibility

### B1. Local presence

**None.** No `data/` files match xroad/jartic/traffic; no environment or `.env` key names
match (only the OpenCode and ODPT keys exist at audit time). Script output:
`external_data_presence.xroad.local_data_present = false`. (Other workers may add a
collector in parallel; no xROAD data archive exists yet.)

### B2. Access, endpoint, schema (documentation + live check)

Sources: guidance site <https://www.jartic-open-traffic.org/>, API spec
<https://www.jartic-open-traffic.org/action_method.pdf> (PDF, Rev. 2026-01), API terms v3
<https://www.jartic-open-traffic.org/xROAD%E4%BA%A4%E9%80%9A%E9%87%8FAPI%E6%A9%9F%E8%83%BD%E5%88%A9%E7%94%A8%E8%A6%8F%E7%B4%84v3.pdf>,
MLIT release <https://www.mlit.go.jp/report/press/road01_hh_001930.html>, road data
platform <https://www.xroad.mlit.go.jp/database/233>.

- **Endpoint**: `https://api.jartic-open-traffic.org/geoserver`, WFS 2.0.0 `GetFeature`,
  HTTPS GET. Layers: `t_travospublic_measure_5m` (様式1, 常設, 5-min),
  `t_travospublic_measure_1h` (様式2, 常設, hourly), `t_travospublic_measure_5m_img`
  (様式3, CCTV, 5-min), `t_travospublic_measure_1h_img` (様式4, CCTV, hourly).
- **Request filters** (from spec): `typeNames`, `srsName=EPSG:4326`,
  `outputFormat=application/json` or `csv`, `exceptions=application/json`, `cql_filter` with
  `道路種別` (1 expressway national highway, 3 general national highway), `時間コード`
  (`YYYYMMDDhhmm`, 5-min multiple; range queries allowed), `常時観測点コード`, and
  `BBOX(ジオメトリ,minx,miny,maxx,maxy,'EPSG:4326')`.
- **Live check (2026-12-27 ~15:50–15:55 JST, single polite unauthenticated GETs)**:
  `道路種別=3 AND 時間コード=202612271500 AND BBOX(136.6,34.5,137.4,35.5)` on the 5-min
  layer returned HTTP 200 with **24 features** (24 unique site codes): 16 with
  `開発建設部／都道府県コード = "23"` (Aichi), 5 Gifu, 3 Mie; all `道路種別 = "3"`; no
  nulls. Same bbox on 1h layer for `202612271400` returned 24 features (16 Aichi);
  `202612271500` returned 0 at 15:54 JST (hour slot not yet published).
- **Response schema**: GeoJSON `FeatureCollection`; geometry `MultiPoint` with
  `coordinates: [[lon, lat]]`; `properties` (Japanese keys):
  `地方整備局等番号` (85 = 中部), `開発建設部／都道府県コード` (23 = Aichi),
  `常時観測点コード`, `収集時間フラグ（5分間／1時間）` (1 or 2), `観測年月日`, `時間帯`,
  directional counts `上り/下り` × `小型交通量`, `大型交通量`, `車種判別不能交通量`,
  directional fault flags `上り/下り` × `停電`, `ループ異常`, `超音波異常`, `欠測`
  (0 normal / 1 fault or missing), `道路種別`, `時間コード`. Missing counts are blank/null.
  Counts are per 5 minutes or per hour (per spec).
- **Credentials/config**: No API key, token, or account registration is documented in the
  request spec or terms, and the live GET returned data without authentication. The spec
  table says "認証方式 有" but lists no auth parameter; this discrepancy and any future
  key/quota requirement are **unverified**. Terms acceptance is required by the terms
  themselves (using the API implies agreement). No xROAD credential is set in the shell or
  `.env` at audit time. (A companion adapter being added in parallel gates access on
  `XROAD_TERMS_ACCEPTED=true` and accepts optional `XROAD_API_TOKEN`, `XROAD_API_BASE`,
  pause/timeout env settings; none are currently set.)

### B3. Terms, retention, backfill, coverage

- **Retention / timing** (guidance site, spec, MLIT release): 5-min values are generated
  about 20 min after observation and searchable for the **past 1 month**; hourly values are
  generated about 20 min after each hour and searchable for the **past 3 months**. Road
  data platform viewer notes ~25 min (5m) / ~85 min (1h) lag for real-time views. Live
  15:54 JST check matched: 14:00 hour present, 15:00 hour not yet.
- **Backfill**: Only within those rolling windows. The spec supports time-code range
  filters, so bulk-ish WFS range pulls may be possible, but result-size limits, quotas and
  practical pacing are **unverified**, and the API terms prohibit short-time mass access
  (Art. 6). No downloadable historical archive is documented. For this project, long
  history requires continuous archiving; older data cannot be recovered after it rolls out.
  A separate JARTIC/geospatial.jp "断面交通量データ（位置情報付）提供API"
  (<https://www.geospatial.jp/ckan/dataset/traffic-apiv2>) offers police vehicle-detector
  data from July 2018 with an API key after application — **different dataset**, not xROAD,
  not verified live.
- **Aichi coverage**: At the tested slot, 16 unique Aichi sites (pref code 23) were
  returned at 5-min and hourly layers; the 24-feature bbox also included Gifu/Mie. Docs say
  ~2,600 national traffic counters exist nationwide and only a subset is open. This is a
  single-slot sample, not a full site inventory. For forecasting, the Aichi footprint may
  be **only ~16 counters on national highways**, spread across the prefecture.
- **Centrair toll-road caveat**: xROAD provides direction counts for **直轄国道** (national
  highways managed by MLIT). Centrair access/toll roads are not national highways and are
  not documented as covered. Live check of the airport-island bbox
  `(136.78,34.82,136.90,34.92)` at `202612271500` returned **0 features**. Treat Centrair
  toll roads as out of scope/likely uncovered; this was one slot, so not proof about every
  nearby national-road counter.
- **Terms / redistribution**: MLIT 交通量 API 利用規約 (effective 2025-05-12):
  - Free, no warranty, content is a reference value (not an official MLIT traffic survey),
    service may change/stop, operator may restrict access by load (Art. 3).
  - Attribution mandatory: apps/services must show in a place users check on each use:
    「このサービスは、交通量 API 機能を使用していますが、サービスの内容は国土交通省によって保証されたものではありません。」 Publications must cite
    「交通量 API（国土交通省）機能による交通量(参考値)」, or when processed
    「国土交通省 API 機能による交通量(参考値)を加工して作成」; must not imply MLIT
    created it (Art. 5).
  - Prohibited: obstructing operation, short-time mass access, threatening public safety,
    harming operator/third parties, illegal/public-morals acts; operator may suspend
    without notice (Art. 6).
  - Art. 4 defers content use to these terms and the mediating website's terms. JARTIC's
    site terms (<https://www.jartic.or.jp/attention/terms/>, Art. 2) restrict unauthorized
    third-party disclosure/public transmission/resale and reproduction/modification.
  - **No CC license or explicit redistribution permission was found.** Keep raw xROAD data
    gitignored under `data/`; obtain written clarification from JARTIC/MLIT before
    publishing raw or derived bulk data in the open repo. Attribution must be added to the
    app/README/ATTRIBUTION when xROAD is used.

**xROAD feasibility verdict**: Technically collectable now with no key in a live test, and
sufficient for a later per-site hourly/5-min volume study (16 Aichi sites, directional
counts, fault flags), but **blocking gaps are**: (1) zero local data and no collector;
(2) terms acceptance/redistribution clarity; (3) rolling retention means any delay loses
history beyond 3 months hourly / 1 month 5-min; (4) sparse Aichi footprint (~16 national
highway counters) and likely no Centrair toll-road coverage. For forecasting: use target
= directional volume per site (e.g. small+large or total per direction) at 15/30/60-min
horizons; rolling-origin by time; seasonal-naive same slot last week + last-value
persistence as baselines; features = lags, time-of-day/day-of-week, recent slope, fault/
missing flags; optionally weather later.

## C. Weather (JMA) feasibility

### C1. Local presence

**None.** No weather/JMA/AMeDAS files in `data/` and no matching env/`.env` keys at audit
time. Script output: `external_data_presence.weather_jma.local_data_present = false`.

### C2. Terms and access options

Sources: JMA terms <https://www.jma.go.jp/jma/kishou/info/coment.html>; JMA weather data
portal <https://www.data.jma.go.jp/developer/index.html>; past-data download
<https://www.data.jma.go.jp/risk/obsdl/index.php> and notes
<https://www.data.jma.go.jp/risk/obsdl/top/attention.html>; forecast JSON live URL
<https://www.jma.go.jp/bosai/forecast/data/forecast/230000.json>; JMBSC paid cloud
<https://www.jmbsc.or.jp/jp/online/x-online0.html>.

- **Licence**: JMA website content is under the **Public Data License 1.0** (公共データ利用
  規約 第1.0版, <https://www.digital.go.jp/resources/open_data/public_data_license_v1.0>)
  unless a separate rights notice applies: commercial use allowed; attribution required
  (e.g. 「出典：気象庁ホームページ（URL）」), modifications must be noted, must not imply
  government authorship. Logos are excluded; individual laws still apply — notably the
  Weather Service Act (気象業務法) Art. 17 forecast-business permit and Art. 23 warning
  restrictions. Whether displaying model outputs or weather-derived features triggers a
  permit is **unverified / needs legal review**.
- **Forecast JSON** (prototype convenience, not an officially specified API): Live GET for
  Aichi area `230000` at ~15:55 JST returned HTTP 200 with 2 entries:
  `publishingOffice = 名古屋地方気象台`, `reportDatetime = 2026-12-27T11:00:00+09:00`,
  areas include 西部/東部; no key required. It is screen JSON: no published API spec/SLA,
  URL/content may change without notice, and it only exposes the **latest** run. It must
  be snapshotted with capture time if used.
- **Official-ish alternatives**: JMA 防災情報XML pull feed (no user registration, official
  XML format/spec, update list; <https://xml.kishou.go.jp/> / pull page); 過去の気象データ・
  ダウンロード CSV (station/period/element selectable; **previous days only**, today not
  available; data may be revised after quality control; large requests limited); 最新の気象
  データ CSV (latest AMeDAS items). Aichi station-level mapping and AMeDAS time resolution
  have not been audited yet.
- **Paid/stable route**: JMBSC online weather / 気象庁クラウド (application + fees; cloud
  retains some products only ~6 months; historical forecast/GPV archives available under
  contract) — needed if stable API/SLA or historical forecast runs are required.

### C3. Leakage constraints and advisability

- **Forecast history is not freely backfillable** for short-range forecasts: the free JSON
  contains only the current run; GPV sample files are samples, and 2-week/1-month
  probability products are long-range temperature only. To train/evaluate leak-free
  forecast features, forecasts must be archived from now on with their issue time, or
  obtained via a paid archive. Using today's forecast or future observations to explain a
  past prediction time is leakage.
- **Observed AMeDAS** can be backfilled from CSV for past dates, but values may be revised;
  join only observations timestamped ≤ prediction time for features. For 15–60 min
  horizons, JMA short-range forecast JSON resolution is coarse (hourly / 6-hour buckets)
  and high-resolution precipitation nowcast is not in the free JSON (unverified for
  alternative free feeds); weather is likely a weak signal at these horizons compared
  with delay/lag dynamics.
- **Bus**: Not advisable now. Only 11 service dates for 3 bus feeds (1 day for SRT), 31,992
  events total, 6,083 usable at 60 min; no weather archive; weather-regime confounding and
  overfit risk are high. If explored later, start with observed rain at t0 only after
  accumulating multi-week data and archived forecast snapshots.
- **Traffic**: Advisable only as a phase-2 optional feature after baseline traffic models
  and an archive exist. Use archived forecasts issued ≤ t0 plus observed AMeDAS at t0,
  mapped to the ~16 xROAD sites; rain/wind could explain residuals, but do not block the
  initial volume model on weather. Local station mapping and forecast-history collection
  are still missing.

## D. Recommendations

### Bus delay forecasting

- **Target**: use event-level **final pre-arrival delay** (departure-preferred, JST service
  date inferred) as the primary proxy label; event key `(feed_key, service_date, trip_id,
  stop_sequence)`. Report negative delays as-is (especially SRT) rather than clipping
  silently. Do not use last-observed snapshots. Keep a sensitivity check using arrival-time
  target instead of departure-preferred.
- **Horizons**: primary **15 min** (18,205 events); secondary **30 min** (12,466) with
  per-feed reporting and Tokoname (205) flagged as sparse; **60 min** is exploratory and
  pooled Chita+Owari only (6,078 events across those two; 6,083 including 5 SRT). Tokoname
  cannot support 60 min (0 schedule-anchored events; feed appears only ~6.7 min ahead
  median). SRT has 105 events on one day — exclude from training/claims.
- **Splitting**: strictly **rolling-origin expanding window by time** (day-sized test
  blocks, no random splits), grouped so no event's snapshots span train/test. Require
  training labels/targets to finish strictly before test start, with an embargo of at least
  the maximum horizon (60 min). Fit all historical baselines, medians and encoders on
  training folds only. Given 11 days (with partial first/last days), expect few robust
  folds; report fold-level variance and do not over-interpret.
- **Baselines** (same sample masks): (1) schedule baseline delay = 0; (2) cutoff
  **persistence** — predicted delay at the cutoff snapshot; (3) historical median delay by
  feed/stop/hour/day-type fitted on train only; (4) seasonal-naive same slot last week once
  enough weeks exist. Metrics: MAE, RMSE, WAPE/MAPE per feed × horizon, plus execution
  success/coverage.
- **Features available at t0**: static schedule (scheduled time, stop sequence, route,
  direction, headsign, dwell, remaining stops, stop coordinates, scheduled headway, day
  type/calendar); snapshot at t0 (predicted delay at cutoff, prediction age/lead time,
  revision over last 5/15 min, snapshot cadence/missingness flags, vehicle position
  lat/lon/status/timestamp — speed is null everywhere); same-trip upstream stop delays and
  trip-level delay; train-only historical aggregates (stop/route/hour/day-type median delay,
  prior-trip delay at same stop); calendar/holiday. Exclude alerts (2 recurring Chita
  notices only), weather now, and xROAD (different geography/roads).
- **Pitfalls**: proxy target with no ground truth; stale/post-arrival rows; row-level
  pseudo-replication; missing fields (explicit delays, start_date, route/stop IDs, Owari
  departure_time); Tokoname unmatched static rows (1,519) and horizon unavailability; JST
  date inference including GTFS times ≥24h; tiny per-stop/hour groups and rare extremes;
  day-to-day drift and partial/empty collector periods; target-anchored sample selection
  leaks future timing — use schedule-anchored counts for training/eval. For headways, do
  not build a supervised bunching classifier on 51 positive pairs; start with continuous
  delay or headway-deviation targets and treat results as exploratory.

### Traffic (xROAD) and weather next steps

- Resolve xROAD terms acceptance and written redistribution/archival clarification before
  any code or public data release; record required attribution strings in the app/README/
  ATTRIBUTION. Once approved, build a polite collector that inventories Aichi sites
  (`都道府県コード=23`) and archives raw JSON/CSV under gitignored `data/`, capturing 5-min
  values before the 1-month window rolls and hourly values before the 3-month window;
  backfill only within those windows and pace requests per terms. Initial traffic model
  should be a simple site-level directional-volume baseline (persistence/seasonal-naive)
  with rolling-origin evaluation; add weather only after a forecast/observed archive exists
  and station-to-site mapping is validated.
- For weather, prefer official XML/CSV routes or a paid stable contract if operational
  reliability is needed; archive forecast runs with issue timestamps and use only
  observations ≤ t0. Confirm Weather Service Act implications before exposing any
  weather-derived forecast to end users.

## E. Explicit data gaps

1. **xROAD**: no local files, env keys, collector, or accepted-terms record; redistribution
   permission ambiguous (no open licence found); rolling retention prevents recovering
   missed history beyond 1 month (5-min) / 3 months (hourly); Aichi sample only 16 sites at
   one slot; Centrair toll-road coverage not indicated (airport-island bbox returned 0).
2. **Weather**: no local archive/keys; free short-range forecast history unavailable for
   backfill; Aichi station mapping and precipitation-nowcast access not audited; Weather
   Service Act licensing question unresolved; no weather features currently usable
   leak-free.
3. **Bus RT**: only 10–11 days (SRT 1 day, 105 events); DB extraction was ~25.9 min behind
   live raw at snapshot with 77 pending raw trip_update files/feed; many empty snapshots
   and 3-feed collector gaps up to 45–64 ks; no ground-truth actual arrivals (proxy target
   only); all explicit delay fields/start_date absent; route_id absent in STU for 3 feeds,
   stop_id absent for Owari, departure_time absent for Owari, speed null everywhere;
   Tokoname has 1,519 unmatched rows and zero 60-min samples; Chita alerts are only 2
   recurring notices; headways are long (median ~81 min) with only 51 sub-5-min pairs, so
   bunching supervision is not viable yet.

## Sources (accessed 2026-12-27 JST)

- xROAD guidance: <https://www.jartic-open-traffic.org/>
- xROAD API spec: <https://www.jartic-open-traffic.org/action_method.pdf>
- xROAD API terms (v3): <https://www.jartic-open-traffic.org/xROAD%E4%BA%A4%E9%80%9A%E9%87%8FAPI%E6%A9%9F%E8%83%BD%E5%88%A9%E7%94%A8%E8%A6%8F%E7%B4%84v3.pdf>
- JARTIC site terms: <https://www.jartic.or.jp/attention/terms/>
- MLIT release: <https://www.mlit.go.jp/report/press/road01_hh_001930.html>
- MLIT road data platform traffic counts: <https://www.xroad.mlit.go.jp/database/233>
- JARTIC open-data page: <https://jartic.or.jp/service/opendata/>
- Separate geospatial.jp cross-section traffic API: <https://www.geospatial.jp/ckan/dataset/traffic-apiv2>
- JMA terms: <https://www.jma.go.jp/jma/kishou/info/coment.html>
- JMA weather data portal: <https://www.data.jma.go.jp/developer/index.html>
- JMA past weather download + notes: <https://www.data.jma.go.jp/risk/obsdl/index.php>, <https://www.data.jma.go.jp/risk/obsdl/top/attention.html>
- JMA forecast JSON (Aichi): <https://www.jma.go.jp/bosai/forecast/data/forecast/230000.json>
- JMBSC paid cloud: <https://www.jmbsc.or.jp/jp/online/x-online0.html>
