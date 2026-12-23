# Model A2 anomaly baseline — exploratory report v0 (updated 2026-12-21)

Status: **exploratory** on ~2.5 days of continuous archive after fixing laptop sleep.
Both robust z-score baselines run on all three GTFS-RT feeds.

## Archive coverage (as of 2026-12-21 11:29 JST)

- Raw snapshots: **107,782** gzip protobuf files (**421 MB**) across 3 feeds × 3 endpoints
  (Chita あいあいバス, Owariasahi あさぴー号, Tokoname グルーン).
- Capture range: Dec 17 03:00 → Dec 21 11:29 JST (104.5 h span, ~66.5 h active overall
  due to early sleep gaps); **last 24 h: 23.37 h active = 97.4% coverage** with
  `caffeinate -s -m` + LaunchAgent.
- Extracted tables in `data/aichi_rt.duckdb` (at 11:29 JST):
  - `rt_stop_time_updates`: **828,179** (Chita 242,416 · Owariasahi 390,868 · Tokoname 194,895)
  - `rt_trip_updates`: 36,925
  - `rt_vehicle_positions`: 36,930
  - `rt_alerts`: 19,140 (repeated snapshots of notices; dedupe before using as labels)
- Hourly `extract-rt` 0 errors; daily static ingest exit 0 (detected a new Nisshin feed version).

## Feed quirks handled

- All three feeds omit explicit `arrival_delay`/`departure_delay` and `start_date`; they
  publish predicted absolute `arrival_time`/`departure_time` (sometimes arrival only).
- Chita/Tokoname publish `stop_id` but not `route_id`; Owariasahi publishes `route_id` and
  `direction_id` but **not `stop_id`** (only trip + stop_sequence).
- Loaders join static `stop_times_typed` / `trips_current`:
  - delay = predicted time − scheduled time, inferring JST service date from the predicted
    instant and static schedule seconds (handles GTFS `24:00+` times);
  - headway events fill missing `stop_id`/`route_id` from static data and normalise the
    service date; latest forecast deduped per trip/stop/service-date.

## Schedule-delay baseline

Method: robust median/MAD z-score per `(feed_key, stop_id, hour_of_day JST)`; group
baseline when `n >= 5`, else feed-wide fallback; MAD=0 falls back to std then 1 s; flag
`|z| > 3.5`. Latest forecast per trip/stop/service-date.

```bash
uv run aichi-transit delay-anomalies --output data/anomalies_delays.parquet
```

**13,085 observations, 656 flags (5.01%)**:

| Feed | Observations | Flags | Rate |
|---|---:|---:|---:|
| Chita あいあいバス | 2,416 | 77 | 3.2% |
| Owariasahi あさぴー号 | 6,206 | 219 | 3.5% |
| Tokoname グルーン | 4,463 | 360 | 8.1% |

## Headway / bunching baseline

Observed headway = difference between consecutive predicted arrivals within
`(feed_key, route_id, direction_id, stop_id, service_date)`; scored with the same robust
z-score baseline per `(feed_key, stop_id, hour_of_day JST)`.

```bash
uv run aichi-transit headway-anomalies --output data/anomalies_headways.parquet
```

**11,117 observations, 862 flags (7.75%)**:

| Feed | Observations | Flags | Rate |
|---|---:|---:|---:|
| Chita あいあいバス | 1,894 | 119 | 6.3% |
| Owariasahi あさぴー号 | 5,276 | 451 | 8.5% |
| Tokoname グルーン | 3,947 | 292 | 7.4% |

The headway flag rate rose from 2.0% (6,635 obs) to 7.7% as a second day of predictions
entered the archive; still exploratory and not yet tuned per time-of-day/route.

## Caveats / next steps

- Still **exploratory**: small community-bus routes, short history, repeated snapshots and
  possible stale predictions; do not present these rates as final findings yet.
- `rt_alerts` snapshots need dedupe by `(feed_key, entity_id, active period)` before using
  as weak labels or counting notices.
- Next: accumulate continuous days, stabilize per-route headway baselines, compare against
  alert weak labels, and monitor per-feed drift.
