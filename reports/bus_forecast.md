# Bus delay short-horizon forecast — Layer B backtest

Run timestamp (UTC): **2026-12-27 07:12 UTC**

Status: **ok / exploratory research backtest** on the local GTFS-RT archive (read-only). Numbers below are computed from the archived predictions, not from observed bus arrivals. Results should be read with the limitations in the final section.

## 1. Data coverage

- RT stop-time update rows loaded: **3,765,429**
- Service dates in archive slice: **2026-12-17** → **2026-12-27**
- Feeds: `chitacity__chita-aiaibus`, `owariasahicity__communitybus`, `tokonamecity__Gruun`
- Realized target events with complete issue-time features: **29,472**
- Feature rows (events × horizons): **83,953**

Availability per horizon and feed:

| Horizon (min) | Feed | Rows | Trip prediction fresh at T | Trend available | Mean snapshot age (s) | Mean target delay proxy (s) | Median (s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 15 | chitacity__chita-aiaibus | 6,144 | 75.8% | 58.7% | 29.5 | 174.8 | 133.0 |
| 15 | owariasahicity__communitybus | 13,312 | 80.0% | 65.7% | 43.9 | 343.0 | 238.0 |
| 15 | tokonamecity__Gruun | 9,279 | 23.6% | 4.4% | 27.7 | 96.1 | 94.0 |
| 30 | chitacity__chita-aiaibus | 5,987 | 51.9% | 33.8% | 31.0 | 175.3 | 132.0 |
| 30 | owariasahicity__communitybus | 13,161 | 65.3% | 53.2% | 42.4 | 345.5 | 240.0 |
| 30 | tokonamecity__Gruun | 9,159 | 2.1% | 0.6% | 27.6 | 94.8 | 93.0 |
| 60 | chitacity__chita-aiaibus | 5,683 | 18.0% | 7.5% | 32.2 | 177.3 | 137.0 |
| 60 | owariasahicity__communitybus | 12,515 | 38.4% | 24.1% | 42.9 | 350.0 | 246.0 |
| 60 | tokonamecity__Gruun | 8,713 | 0.0% | 0.0% | 28.9 | 93.7 | 94.0 |

Realized delay proxy distribution by feed (unique events):

| Feed | Events | Mean (s) | Median (s) | P10 (s) | P90 (s) | Min (s) | Max (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| chitacity__chita-aiaibus | 6,317 | 175.2 | 132.0 | 10.0 | 396.0 | -398.0 | 1084.0 |
| owariasahicity__communitybus | 13,750 | 341.8 | 237.0 | 36.0 | 765.0 | 0.0 | 2989.0 |
| tokonamecity__Gruun | 9,405 | 96.0 | 94.0 | -55.0 | 226.0 | -476.0 | 1898.0 |

## 2. Target definition, exclusions and leakage safeguards

- **Target proxy (no observed-arrival ground truth):** for each scheduled stop event `(feed_key, trip_id, service_date, stop_sequence)`, realized delay is the delay in the **last pre-arrival GTFS-RT prediction** captured in `[scheduled_epoch - target_stale_sec, scheduled_epoch]` (`target_stale_sec = 900 s`). The prediction time is `COALESCE(arrival_time, departure_time)` minus the matching static schedule time (`arrival_sec`, else `departure_sec`). Positive delay = late; unit is seconds.
- **Service date derivation:** feeds omit `start_date`; JST service date is derived from the predicted timestamp and static schedule seconds, including GTFS times ≥ 24:00:00.
- **Exclusions:** rows with non-`SCHEDULED` schedule relationship, missing predicted time, missing static schedule match, conflicting `stop_id`, no pre-arrival prediction within 15 min before scheduled time, or no fresh feed snapshot at issue time T (`max_snapshot_age_sec = 600 s`) are excluded. Target-trip, trend-probe and vehicle state are treated as missing when their last snapshot at T is older than 600 s.
- **Issue time:** for horizon h minutes, `T = scheduled_epoch - 60·h`; features use only snapshots with `captured_epoch ≤ T` and static schedule data known in advance.
- **Fold separation:** rolling-origin folds are built on whole JST service dates (`rolling_origin_folds`); a trip/stop target (and all three horizons) lives entirely in one service date, so it cannot appear in both training and test. The newest service date is excluded from CV by the framework's `t_max`-exclusive anchor.
- **Training-only statistics:** historical delay features use strictly earlier training service dates for training rows and training-window labels only for test rows; category maps and seasonal-naive medians are fitted on training rows only. No hyperparameter tuning is performed on test folds.

## 3. Method

- **Model:** LightGBM `LGBMRegressor(objective="regression_l1")` predicting the residual over an anchor: `y_pred = anchor + model`. At test/serving time the anchor is `baseline_persistence` (latest fresh target-stop prediction at T, else `baseline_seasonal_naive`); for training rows without a trip prediction the anchor is the strictly prior-day historical median/mean proxy (no label leakage). One model per horizon (15/30/60 min), fixed hyperparameters. Key parameters: `n_estimators=300`, `learning_rate=0.05`, `num_leaves=31`, `min_child_samples=30`, `subsample=0.8`, `colsample_bytree=0.8`.
- **Feature groups:** schedule/calendar (hour, minute, day-of-week, weekend, stop sequence, progress), snapshot freshness, target-stop predicted delay at T, trip-snapshot delay summary (mean/min/max/std/count and adjacent-stop deltas), prediction trend vs T−10 min (delay change and slope), vehicle position progress when available, and training-only hierarchical historical delay means/counts (feed/stop/route × hour, smoothed toward parent levels with `prior_weight=10.0`). Categorical features: feed, route, stop codes from training-only mappings.
- **Baselines:** `baseline_seasonal_naive` = training-only median delay by `(feed_key, stop_id, hour_of_day)` (≥5 training observations; fallback stop → feed → global median). `baseline_persistence` = latest fresh predicted delay at the target stop at T, otherwise the seasonal-naive baseline. MASE in tables uses the seasonal-naive scale (`y_naive = baseline_seasonal_naive`).
- **Folds:** expanding-window rolling origin on service dates; test windows from `n_folds=4`, `test_hours=24`, `step_hours=24`, `min_train_hours=72` (unless a fold had too few rows). Shared metrics via `aichi_transit.models.forecast`.

Fold summary:

| Fold | Train window | Test window | Train rows | Test rows | Horizon status |
|---:|---|---|---:|---:|---|
| 0 | 2026-12-17T00:00:00 → 2026-12-23T00:00:00 | 2026-12-23T00:00:00 → 2026-12-24T00:00:00 | 41,830 | 9,525 | h15: ok (train 14339, test 3242); h30: ok (train 14109, test 3209); h60: ok (train 13382, test 3074) |
| 1 | 2026-12-17T00:00:00 → 2026-12-24T00:00:00 | 2026-12-24T00:00:00 → 2026-12-25T00:00:00 | 51,355 | 10,486 | h15: ok (train 17581, test 3571); h30: ok (train 17318, test 3529); h60: ok (train 16456, test 3386) |
| 2 | 2026-12-17T00:00:00 → 2026-12-25T00:00:00 | 2026-12-25T00:00:00 → 2026-12-26T00:00:00 | 61,841 | 10,303 | h15: ok (train 21152, test 3502); h30: ok (train 20847, test 3468); h60: ok (train 19842, test 3333) |
| 3 | 2026-12-17T00:00:00 → 2026-12-26T00:00:00 | 2026-12-26T00:00:00 → 2026-12-27T00:00:00 | 72,144 | 6,760 | h15: ok (train 24654, test 2330); h30: ok (train 24315, test 2279); h60: ok (train 23175, test 2151) |

## 4. Results

### 4.1 Per horizon (pooled across feeds)

| Horizon (min) | n | Model MAE (s) | Model RMSE (s) | WAPE | sMAPE (%) | Model MASE (vs seasonal) | Persistence MAE (s) | Seasonal-naive MAE (s) | MAE improvement vs persistence | MAE improvement vs seasonal |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 15 | 12,645 | 83.5 | 131.7 | 0.329 | 49.0 | 0.604 | 106.7 | 138.3 | 21.7% | 39.6% |
| 30 | 12,485 | 112.2 | 182.4 | 0.440 | 55.9 | 0.808 | 136.0 | 138.9 | 17.5% | 19.2% |
| 60 | 11,944 | 135.8 | 229.6 | 0.525 | 59.4 | 0.971 | 159.8 | 139.8 | 15.0% | 2.9% |

### 4.2 Per horizon × feed

| Horizon | Feed | n | Model MAE | RMSE | WAPE | sMAPE (%) | MASE | Persistence MAE | Seasonal MAE | MAE improvement vs persistence | MAE improvement vs seasonal |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 15 | chitacity__chita-aiaibus | 2,880 | 76.2 | 106.5 | 0.388 | 52.8 | 0.636 | 88.3 | 119.8 | 13.7% | 36.4% |
| 15 | owariasahicity__communitybus | 5,795 | 111.1 | 162.8 | 0.298 | 48.7 | 0.541 | 142.2 | 205.5 | 21.9% | 45.9% |
| 15 | tokonamecity__Gruun | 3,970 | 48.5 | 91.0 | 0.397 | 46.7 | 0.903 | 68.2 | 53.7 | 28.9% | 9.7% |
| 30 | chitacity__chita-aiaibus | 2,825 | 99.5 | 140.2 | 0.499 | 60.9 | 0.825 | 110.4 | 120.6 | 9.9% | 17.5% |
| 30 | owariasahicity__communitybus | 5,740 | 160.9 | 235.5 | 0.429 | 59.6 | 0.778 | 203.7 | 206.6 | 21.0% | 22.2% |
| 30 | tokonamecity__Gruun | 3,920 | 50.1 | 102.9 | 0.416 | 47.0 | 0.946 | 55.4 | 52.9 | 9.6% | 5.4% |
| 60 | chitacity__chita-aiaibus | 2,700 | 116.4 | 164.7 | 0.574 | 65.6 | 0.948 | 129.9 | 122.8 | 10.4% | 5.2% |
| 60 | owariasahicity__communitybus | 5,504 | 205.0 | 309.9 | 0.538 | 65.0 | 0.978 | 249.3 | 209.5 | 17.8% | 2.2% |
| 60 | tokonamecity__Gruun | 3,740 | 48.0 | 86.1 | 0.401 | 46.7 | 0.968 | 49.6 | 49.6 | 3.2% | 3.2% |

### 4.3 Segmentation: day type and time-of-day bucket

Day type (weekday vs weekend/holiday schedule dates):

| Horizon | Day type | n | Model MAE | Persistence MAE | Seasonal MAE | MASE | MAE improvement vs persistence |
|---:|---|---:|---:|---:|---:|---:|---:|
| 15 | weekday | 10,315 | 83.6 | 107.7 | 136.5 | 0.612 | 22.4% |
| 15 | weekend | 2,330 | 83.1 | 102.5 | 146.5 | 0.568 | 18.9% |
| 30 | weekday | 10,206 | 112.2 | 136.6 | 136.9 | 0.820 | 17.8% |
| 30 | weekend | 2,279 | 112.1 | 133.8 | 148.1 | 0.757 | 16.2% |
| 60 | weekday | 9,793 | 135.4 | 160.1 | 138.2 | 0.980 | 15.4% |
| 60 | weekend | 2,151 | 137.5 | 158.1 | 147.4 | 0.933 | 13.0% |

Time-of-day bucket:

| Horizon | Bucket | n | Model MAE | Persistence MAE | Seasonal MAE | MASE | MAE improvement vs persistence |
|---:|---|---:|---:|---:|---:|---:|---:|
| 15 | afternoon_14_17 | 4,742 | 88.2 | 109.9 | 144.6 | 0.610 | 19.7% |
| 15 | evening_18_21 | 1,360 | 90.9 | 119.1 | 201.7 | 0.451 | 23.7% |
| 15 | midday_10_13 | 4,430 | 81.1 | 107.7 | 134.9 | 0.601 | 24.7% |
| 15 | morning_06_09 | 2,113 | 73.1 | 89.5 | 90.6 | 0.808 | 18.3% |
| 30 | afternoon_14_17 | 4,739 | 123.2 | 143.4 | 144.7 | 0.851 | 14.1% |
| 30 | evening_18_21 | 1,362 | 127.3 | 170.2 | 201.4 | 0.632 | 25.2% |
| 30 | midday_10_13 | 4,434 | 106.6 | 133.7 | 134.7 | 0.791 | 20.3% |
| 30 | morning_06_09 | 1,950 | 87.8 | 99.6 | 90.8 | 0.967 | 11.9% |
| 60 | afternoon_14_17 | 4,740 | 147.9 | 163.7 | 144.6 | 1.023 | 9.7% |
| 60 | evening_18_21 | 1,362 | 183.0 | 239.7 | 201.4 | 0.909 | 23.6% |
| 60 | midday_10_13 | 4,418 | 126.5 | 154.3 | 134.3 | 0.942 | 18.0% |
| 60 | morning_06_09 | 1,424 | 79.2 | 87.2 | 82.1 | 0.965 | 9.1% |

### 4.4 Error diagnostics

| Horizon | Feed | n | Bias (s) | Median AE (s) | P90 AE (s) | P95 AE (s) | Frac err > 120s | Frac err > 300s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 15 | chitacity__chita-aiaibus | 2,880 | -12.6 | 54.2 | 175.2 | 218.5 | 21.0% | 1.7% |
| 15 | owariasahicity__communitybus | 5,795 | -24.9 | 76.2 | 252.8 | 338.1 | 31.9% | 6.5% |
| 15 | tokonamecity__Gruun | 3,970 | -6.9 | 28.3 | 110.5 | 153.8 | 8.6% | 1.0% |
| 30 | chitacity__chita-aiaibus | 2,825 | -17.5 | 68.2 | 232.9 | 296.7 | 30.9% | 4.8% |
| 30 | owariasahicity__communitybus | 5,740 | -41.4 | 107.4 | 365.9 | 495.7 | 46.4% | 14.9% |
| 30 | tokonamecity__Gruun | 3,920 | -4.5 | 26.5 | 113.0 | 155.8 | 8.6% | 1.3% |
| 60 | chitacity__chita-aiaibus | 2,700 | -22.8 | 78.3 | 278.0 | 346.7 | 36.6% | 7.9% |
| 60 | owariasahicity__communitybus | 5,504 | -50.7 | 128.5 | 471.6 | 641.5 | 52.1% | 21.7% |
| 60 | tokonamecity__Gruun | 3,740 | -2.0 | 27.5 | 113.5 | 156.3 | 8.9% | 1.0% |

Per-fold stability (model MAE, s):

| Fold | Horizon | n | Model MAE | Persistence MAE | Seasonal MAE |
|---:|---:|---:|---:|---:|---:|
| 0 | 15 | 3,242 | 84.8 | 99.6 | 145.1 |
| 0 | 30 | 3,209 | 109.8 | 119.3 | 145.0 |
| 0 | 60 | 3,074 | 132.9 | 147.5 | 146.1 |
| 1 | 15 | 3,571 | 81.4 | 106.2 | 130.8 |
| 1 | 30 | 3,529 | 109.7 | 136.8 | 131.4 |
| 1 | 60 | 3,386 | 132.1 | 162.5 | 132.6 |
| 2 | 15 | 3,502 | 84.7 | 116.6 | 134.3 |
| 2 | 30 | 3,468 | 117.0 | 152.3 | 134.9 |
| 2 | 60 | 3,333 | 141.1 | 169.4 | 136.6 |
| 3 | 15 | 2,330 | 83.1 | 102.5 | 146.5 |
| 3 | 30 | 2,279 | 112.1 | 133.8 | 148.1 |
| 3 | 60 | 2,151 | 137.5 | 158.1 | 147.4 |

### 4.5 Feature importance (mean gain share across fold models)

Horizon 15 min (top 12):

| Rank | Feature | Mean gain | Gain share |
|---:|---|---:|---:|
| 1 | `stop_code` | 69094.5 | 34.8% |
| 2 | `stop_sequence` | 15911.0 | 8.0% |
| 3 | `hist_stop_hour_median` | 12867.9 | 6.5% |
| 4 | `hour_of_day` | 5877.0 | 3.0% |
| 5 | `hist_feed_hour_median` | 5571.1 | 2.8% |
| 6 | `hist_route_hour_mean` | 5401.2 | 2.7% |
| 7 | `route_code` | 4591.9 | 2.3% |
| 8 | `hist_feed_hour_mean` | 4563.2 | 2.3% |
| 9 | `vehicle_current_stop_seq` | 4501.3 | 2.3% |
| 10 | `next_stop_delay` | 4467.9 | 2.2% |
| 11 | `minute_of_hour` | 4415.6 | 2.2% |
| 12 | `hist_route_hour_count` | 4001.0 | 2.0% |

Horizon 30 min (top 12):

| Rank | Feature | Mean gain | Gain share |
|---:|---|---:|---:|
| 1 | `stop_code` | 67450.7 | 31.9% |
| 2 | `hist_stop_hour_median` | 13750.1 | 6.5% |
| 3 | `stop_sequence` | 11511.5 | 5.4% |
| 4 | `hist_route_hour_mean` | 9304.6 | 4.4% |
| 5 | `hist_feed_hour_median` | 8666.1 | 4.1% |
| 6 | `next_stop_delay` | 8107.5 | 3.8% |
| 7 | `hour_of_day` | 7413.4 | 3.5% |
| 8 | `hist_feed_hour_mean` | 6517.3 | 3.1% |
| 9 | `hist_route_hour_count` | 6316.4 | 3.0% |
| 10 | `hist_feed_hour_count` | 5821.1 | 2.7% |
| 11 | `hist_stop_median` | 5723.9 | 2.7% |
| 12 | `route_code` | 5413.7 | 2.6% |

Horizon 60 min (top 12):

| Rank | Feature | Mean gain | Gain share |
|---:|---|---:|---:|
| 1 | `stop_code` | 53994.8 | 24.6% |
| 2 | `hist_stop_hour_median` | 18042.5 | 8.2% |
| 3 | `stop_sequence` | 15038.2 | 6.8% |
| 4 | `hist_route_hour_mean` | 12800.2 | 5.8% |
| 5 | `trip_delay_min` | 9397.6 | 4.3% |
| 6 | `hist_route_hour_count` | 9362.5 | 4.3% |
| 7 | `hist_feed_hour_median` | 9052.7 | 4.1% |
| 8 | `hour_of_day` | 8388.4 | 3.8% |
| 9 | `hist_feed_hour_mean` | 8101.4 | 3.7% |
| 10 | `hist_feed_hour_count` | 7875.6 | 3.6% |
| 11 | `route_code` | 6740.8 | 3.1% |
| 12 | `day_of_week` | 6438.0 | 2.9% |

## 5. Interpretation and limitations

- **Proxy target, not ground truth.** GTFS-RT gives predictions, not observed stop passages. The realized delay proxy is the last pre-arrival prediction, so it shares feed/collector idiosyncrasies and cannot validate against actual bus arrivals. Absolute metric levels should be treated as proxy-based.
- **Short history and few feeds.** The archive slice covers ~10 days and three community-bus feeds; fold results are sensitive to a few days, weather, holidays and collection gaps. Only four full service dates are used as test windows.
- **Sparse trip-state availability.** Tokoname グルーン's RT feed publishes a trip's predictions mainly after the trip becomes active, so 30/60-min issue times often have no trip-level prediction; those forecasts rely on schedule/calendar and training-only historical statistics. This is a real data limitation, not a modelling error.
- **Stale/derived delay.** Service dates are inferred from predicted times (no `start_date`), delays are derived versus static schedule seconds, and repeated snapshots can contain stale predictions. Rows without a pre-arrival prediction within 15 min or without a fresh feed snapshot at T are excluded.
- **Model scope.** A single lightweight LightGBM per horizon (fixed params, L1 objective) was used; no test-fold tuning, no uncertainty intervals, no alert/vehicle-distance features (speed is null across the archived feeds). Stop/route categories may overfit rare stops with only a few training days.
- **Drift.** Route schedules, service calendars, traffic and collection gaps can shift feature/label distributions; rolling-origin evaluation is a snapshot, not a guarantee of future performance.

## 6. Next steps

- Accumulate longer GTFS-RT history and additional Aichi feeds to stabilise per-feed and per-stop effects; monitor drift with periodic rolling-origin reruns.
- Improve the realized-delay proxy with archived vehicle positions/stop passages or trip-completion evidence, and quantify proxy error.
- Add uncertainty intervals (quantile LightGBM or residual calibration) and alert/headway context for downstream anomaly and UI use.
- Wire `train_and_backtest_bus_forecast` artifacts and `predict_next_horizons` into the orchestrator/API layer for live upcoming-stop forecasts after further validation.
