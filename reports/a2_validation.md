# Model A2 validation report — rolling delay check (exploratory)

Run date: **2026-12-24** (run window 04:25–04:26 JST), live read-only run against the
local archive. **Status: exploratory.** There is **no ground truth** anomaly label set;
GTFS-RT Alerts are weak, sparse labels and are not yet meaningful for scoring precision
or recall. Do not read the rates below as validated anomaly findings.

## Data used and coverage caveat

`load_stop_time_delays()` on `data/aichi_rt.duckdb` + `data/aichi.duckdb` (opened
read-only; no files in `data/` were written):

- **20,229** derived delay observations (latest forecast per trip/stop/service date).
- **7 service dates**: 2026-12-17 → 2026-12-23 (daily counts: 1,830; 3,229; 2,221;
  2,379; 3,609; 3,527; 3,434).
- **3 feeds**: Chita あいあいバス (`chitacity__chita-aiaibus`, 4,008), Owariasahi
  あさぴー号 (`owariasahicity__communitybus`, 9,554), Tokoname グルーン
  (`tokonamecity__Gruun`, 6,667).
- Loader `captured_at` range: `2026-12-17 08:10:28` → `2026-12-23 21:00:15`
  (DuckDB session time zone `Asia/Tokyo`, so JST).
- All three feeds omit explicit delays/`start_date`; `delay_sec` is derived from
  predicted absolute times minus static schedule times, so bus-location/stop-matching
  and collector gaps affect the counts. The first two days have visibly fewer
  observations and only 5 of the 7 dates can be scored with a 2-day minimum training
  window.

## Method

- Rolling-origin, strictly **time-based expanding window** over sorted `service_date`
  (no random train/test split, no future rows in training).
- `rolling_delay_validation(df, min_train_days=2, min_group=5, threshold=3.5)`.
  Target dates are those with at least 2 strictly earlier dates, i.e.
  **2026-12-19 → 2026-12-23** (5 target days; 15 date × feed rows).
- For each target date: baseline fitted with `fit_robust_baseline` on all prior dates,
  then applied with `apply_robust_baseline` to the target date only. Baseline is
  median/MAD per `(feed_key, stop_id, hour_of_day JST)`; groups with `n < 5` in
  training and unseen groups fall back to training feed-level median/MAD (then the
  global training row for an unseen feed). Scale is `MAD * 1.4826`, falling back to
  training std if MAD is 0, then 1.0. Flag when `|robust_z| > 3.5`.
- Uncertainty: Wilson score 95% intervals (`z = 1.96`), reported per date × feed and
  pooled. Alert snapshots deduped by
  `(feed_key, entity_id, header_text, effect, cause)`, keeping the latest
  `captured_at`.

## Rolling results per target day and feed

| Service date | Feed | Observations | Anomalies | Rate | Wilson 95% CI |
|---|---|---:|---:|---:|---|
| 2026-12-19 | chitacity__chita-aiaibus | 261 | 1 | 0.38% | 0.07% – 2.14% |
| 2026-12-19 | owariasahicity__communitybus | 930 | 69 | 7.42% | 5.90% – 9.28% |
| 2026-12-19 | tokonamecity__Gruun | 1,030 | 73 | 7.09% | 5.67% – 8.82% |
| 2026-12-20 | chitacity__chita-aiaibus | 524 | 0 | 0.00% | 0.00% – 0.73% |
| 2026-12-20 | owariasahicity__communitybus | 930 | 17 | 1.83% | 1.14% – 2.91% |
| 2026-12-20 | tokonamecity__Gruun | 925 | 80 | 8.65% | 7.00% – 10.64% |
| 2026-12-21 | chitacity__chita-aiaibus | 796 | 4 | 0.50% | 0.20% – 1.28% |
| 2026-12-21 | owariasahicity__communitybus | 1,676 | 20 | 1.19% | 0.77% – 1.84% |
| 2026-12-21 | tokonamecity__Gruun | 1,137 | 67 | 5.89% | 4.67% – 7.42% |
| 2026-12-22 | chitacity__chita-aiaibus | 796 | 13 | 1.63% | 0.96% – 2.77% |
| 2026-12-22 | owariasahicity__communitybus | 1,673 | 62 | 3.71% | 2.90% – 4.72% |
| 2026-12-22 | tokonamecity__Gruun | 1,058 | 86 | 8.13% | 6.63% – 9.93% |
| 2026-12-23 | chitacity__chita-aiaibus | 796 | 57 | 7.16% | 5.57% – 9.17% |
| 2026-12-23 | owariasahicity__communitybus | 1,675 | 27 | 1.61% | 1.11% – 2.34% |
| 2026-12-23 | tokonamecity__Gruun | 963 | 262 | 27.21% | 24.49% – 30.10% |

Daily totals (pooled across feeds):

| Service date | Observations | Anomalies | Rate | Wilson 95% CI |
|---|---:|---:|---:|---|
| 2026-12-19 | 2,221 | 143 | 6.44% | 5.49% – 7.54% |
| 2026-12-20 | 2,379 | 97 | 4.08% | 3.35% – 4.95% |
| 2026-12-21 | 3,609 | 91 | 2.52% | 2.06% – 3.09% |
| 2026-12-22 | 3,527 | 161 | 4.56% | 3.92% – 5.30% |
| 2026-12-23 | 3,434 | 346 | 10.08% | 9.11% – 11.13% |

Pooled across the 5 target days: **838 / 15,170 = 5.52%** anomalies, Wilson 95% CI
**5.17% – 5.90%**. Min daily rate 2.52% (2026-12-21), max daily rate 10.08%
(2026-12-23), mean of daily rates 5.54%.

Interpretation must stay cautious: only 5 evaluable days, small per-stop/hour groups,
and no ground truth. The Tokoname 2026-12-23 rate (27.21%) is a clear outlier relative
to earlier target days and could reflect real disruption, stale/invalid predictions, a
schedule/version change, or baseline drift; it is **not yet validated** as a real
anomaly increase. Likewise the low first-day rates for Chita partly reflect a sparse
first training day.

## Alert deduplication summary (weak labels)

`load_unique_alerts()` + `alert_summary()` on the live `rt_alerts` view:

- Raw `rt_alerts` snapshots: **41,844** (raw `captured_at` range from read-only DB
  check: 2026-12-17 03:00:36 → 2026-12-24 03:34:13 JST).
- After dedupe: **2 unique alerts**, both from `chitacity__chita-aiaibus` (only 1 of 3
  feeds has alerts; Owariasahi and Tokoname have none in this archive):
  1. `ALERT00001` — 「年末年始(12/29~1/3)の運休のお知らせ」 — 23,155 raw snapshots.
  2. `ALERT00002` — 「あいあい北部系統①コース代車運行のおしらせ」 — 18,689 raw snapshots.
- Latest `captured_at` for both unique alerts: `2026-12-23T18:34:13+00:00`
  (2026-12-24 03:34:13 JST), so unique-alert `captured_at` min = max (the dedupe keeps
  only the latest snapshot); `snapshot_count` sums to 41,844.

These are recurring service notices, not timestamped stop-level disruption labels.
They cannot yet be joined to per-stop/hour delay anomalies at face value, so weak-label
alignment metrics (precision/recall against alerts) are **not reported and not yet
meaningful**. Repeated snapshots would have massively overweighted one notice without
the dedupe step.

## Caveats

- **No ground truth** exists for anomaly events in this dataset; all rates above are
  model-flagged rates, not measured error rates.
- **Exploratory only**: 7 service dates (5 evaluable), 3 small community-bus feeds,
  derived delays, early collector gaps, and strong day-to-day drift in flagged rates.
- Alert weak labels are too sparse (2 unique alerts, 1 feed, no stop/time alignment)
  and mostly informational. Do not claim validated anomaly detection performance.
- Tiny groups (n < 5 in training) rely on feed/global fallbacks; flagged rates are
  sensitive to `min_group`, `threshold`, and how many days the baseline has seen.

## Next validation steps

1. Accumulate at least 2–3 weeks of continuous days (covering weekdays, weekends and
   holidays) and re-run rolling validation to check rate stability and drift.
2. Investigate the 2026-12-23 Tokoname spike against raw trip updates, stale
   predictions, and any static feed version change before treating it as a signal.
3. Join deduped alerts to informed entities/active periods and align with trip/stop/
   time windows to build proper weak-label matching (precision/recall vs alerts as a
   secondary, explicitly exploratory check).
4. Add missing ground-truth proxies where possible (e.g., large schedule deviations
   verified in raw data) and compare the robust z-score against alternative baselines
   and thresholds.
5. Expand per-route headway validation with the same expanding-window design rather
   than relying on pooled day rates.
