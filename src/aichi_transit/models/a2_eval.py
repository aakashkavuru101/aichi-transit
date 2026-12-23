"""Model A2 evaluation helpers: time-based validation, Wilson CIs, alert dedupe.

All functions here are exploratory evaluation utilities for the robust z-score
anomaly baseline. They assume no ground-truth anomaly labels; GTFS-RT Alerts are
only weak, sparse labels. Validation is strictly time-based (expanding window
over ``service_date``), never a random train/test split.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from .. import config
from .anomaly import _query_polars, apply_robust_baseline, fit_robust_baseline

ALERT_COLUMNS = (
    "feed_key",
    "entity_id",
    "header_text",
    "description_text",
    "effect",
    "cause",
    "severity_level",
    "captured_at",
    "snapshot_count",
)

ROLLING_COLUMNS = (
    "service_date",
    "feed_key",
    "observations",
    "anomalies",
    "anomaly_rate",
    "rate_ci_low",
    "rate_ci_high",
)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> dict[str, float | None]:
    """Wilson score interval for a binomial proportion.

    Returns ``{"lo": ..., "hi": ...}`` clamped to ``[0, 1]``. When ``total`` is
    zero both bounds are ``None``. ``z=1.96`` corresponds to ~95% confidence.
    """
    if z <= 0:
        raise ValueError("z must be positive")
    if total < 0 or successes < 0 or successes > total:
        raise ValueError(
            f"invalid counts for Wilson interval: successes={successes}, total={total}"
        )
    if total == 0:
        return {"lo": None, "hi": None}
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    lo = min(1.0, max(0.0, center - half))
    hi = min(1.0, max(0.0, center + half))
    return {"lo": lo, "hi": hi}


def _empty_rolling_frame(
    service_date_dtype: pl.DataType | None = None,
    feed_key_dtype: pl.DataType | None = None,
) -> pl.DataFrame:
    sd_dtype: pl.DataType = (
        service_date_dtype
        if service_date_dtype is not None and service_date_dtype != pl.Null
        else pl.String
    )
    fk_dtype: pl.DataType = (
        feed_key_dtype if feed_key_dtype is not None and feed_key_dtype != pl.Null else pl.String
    )
    return pl.DataFrame(
        schema={
            "service_date": sd_dtype,
            "feed_key": fk_dtype,
            "observations": pl.Int64,
            "anomalies": pl.Int64,
            "anomaly_rate": pl.Float64,
            "rate_ci_low": pl.Float64,
            "rate_ci_high": pl.Float64,
        }
    )


def _date_key(value: Any) -> str:
    if hasattr(value, "isoformat"):
        return str(value.isoformat())
    return str(value)


def rolling_delay_validation(
    df: pl.DataFrame,
    min_train_days: int = 2,
    group_cols: tuple[str, ...] = ("feed_key", "stop_id", "hour_of_day"),
    min_group: int = 5,
    threshold: float = 3.5,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Expanding-window, time-based validation of the delay robust z-score.

    Requires ``feed_key``, ``stop_id``, ``hour_of_day``, ``service_date`` and
    either ``delay_sec`` or ``departure_delay``/``arrival_delay`` columns.
    Service dates are sorted; for each target date the baseline is fitted on
    all strictly earlier dates (at least ``min_train_days`` prior dates) and
    then applied to the target date only. No future rows and no random splits
    are used.

    Returns ``(per_date_feed, summary)``. ``per_date_feed`` has one row per
    target date and feed with observation/anomaly counts, anomaly rate and
    Wilson 95% bounds. When fewer than ``min_train_days + 1`` dates exist,
    ``per_date_feed`` is empty and ``summary["notes"]`` explains why.
    """
    if min_train_days < 0:
        raise ValueError("min_train_days must be >= 0")
    required = ["feed_key", "stop_id", "hour_of_day", "service_date"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    keys = list(group_cols)
    if not keys:
        raise ValueError("group_cols must not be empty")
    missing_groups = [c for c in keys if c not in df.columns]
    if missing_groups:
        raise ValueError(f"missing group columns: {missing_groups}")

    has_delay_sec = "delay_sec" in df.columns
    delay_cols = [c for c in ("departure_delay", "arrival_delay") if c in df.columns]
    if not has_delay_sec and not delay_cols:
        raise ValueError("delay_sec, departure_delay or arrival_delay column is required")

    work = df
    if not has_delay_sec:
        work = work.with_columns(pl.coalesce([pl.col(c) for c in delay_cols]).alias("delay_sec"))

    notes: list[str] = []
    valid = work.filter(pl.col("service_date").is_not_null())
    if valid.height != work.height:
        notes.append(f"excluded {work.height - valid.height} row(s) with null service_date")

    date_dtype = df.schema.get("service_date")
    dates = valid["service_date"].unique().sort().to_list() if valid.height else []
    target_dates = dates[min_train_days:] if dates else []
    if not target_dates:
        if not dates:
            notes.append("no service_date values available; no rolling validation performed")
        else:
            notes.append(
                f"need at least {min_train_days + 1} service dates for expanding-window "
                f"validation with min_train_days={min_train_days}; found {len(dates)}"
            )
        summary = {
            "n_target_days": 0,
            "total_observations": 0,
            "total_anomalies": 0,
            "overall_rate": None,
            "overall_rate_ci95": wilson_interval(0, 0),
            "min_rate": None,
            "max_rate": None,
            "mean_rate": None,
            "by_date": {},
            "notes": notes,
        }
        return _empty_rolling_frame(date_dtype, df.schema.get("feed_key")), summary

    rows: list[dict[str, Any]] = []
    by_date: dict[str, dict[str, Any]] = {}
    total_obs = 0
    total_anomalies = 0
    daily_rates: list[float] = []

    for index, target in enumerate(dates):
        if index < min_train_days:
            continue
        prior_dates = dates[:index]
        train_df = valid.filter(pl.col("service_date").is_in(prior_dates))
        test_df = valid.filter(pl.col("service_date") == target)
        if test_df.is_empty():
            continue
        baseline = fit_robust_baseline(train_df, "delay_sec", group_cols=keys, min_group=min_group)
        scored = apply_robust_baseline(
            test_df,
            baseline,
            "delay_sec",
            group_cols=keys,
            min_group=min_group,
            threshold=threshold,
        )
        day_key = _date_key(target)
        day_obs = 0
        day_anomalies = 0
        ordered = scored.sort("feed_key", nulls_last=True)
        for feed_value, group in ordered.partition_by("feed_key", as_dict=True).items():
            feed_key = feed_value[0] if isinstance(feed_value, tuple) else feed_value
            obs = group.height
            anomalies = int(group.filter(pl.col("is_anomaly").fill_null(False)).height)
            rate = anomalies / obs if obs else None
            ci = wilson_interval(anomalies, obs)
            rows.append(
                {
                    "service_date": target,
                    "feed_key": feed_key,
                    "observations": obs,
                    "anomalies": anomalies,
                    "anomaly_rate": rate,
                    "rate_ci_low": ci["lo"],
                    "rate_ci_high": ci["hi"],
                }
            )
            day_obs += obs
            day_anomalies += anomalies
        day_rate = day_anomalies / day_obs if day_obs else None
        by_date[day_key] = {
            "obs": day_obs,
            "anomalies": day_anomalies,
            "rate": day_rate,
            "ci": wilson_interval(day_anomalies, day_obs),
        }
        total_obs += day_obs
        total_anomalies += day_anomalies
        if day_rate is not None:
            daily_rates.append(day_rate)

    sd_dtype = valid.schema["service_date"]
    fk_dtype = valid.schema["feed_key"]
    empty_frame = _empty_rolling_frame(sd_dtype, fk_dtype)
    if rows:
        per_date = pl.DataFrame(rows, schema=empty_frame.schema)
    else:
        per_date = empty_frame
    overall_rate = total_anomalies / total_obs if total_obs else None
    min_rate = min(daily_rates) if daily_rates else None
    max_rate = max(daily_rates) if daily_rates else None
    mean_rate = sum(daily_rates) / len(daily_rates) if daily_rates else None
    summary = {
        "n_target_days": len(by_date),
        "total_observations": total_obs,
        "total_anomalies": total_anomalies,
        "overall_rate": overall_rate,
        "overall_rate_ci95": wilson_interval(total_anomalies, total_obs),
        "min_rate": min_rate,
        "max_rate": max_rate,
        "mean_rate": mean_rate,
        "by_date": by_date,
        "notes": notes,
    }
    return per_date, summary


def _empty_alerts_frame() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "feed_key": pl.String,
            "entity_id": pl.String,
            "header_text": pl.String,
            "description_text": pl.String,
            "effect": pl.String,
            "cause": pl.String,
            "severity_level": pl.String,
            "captured_at": pl.Datetime("us", "UTC"),
            "snapshot_count": pl.Int64,
        }
    )


def _normalize_alerts(df: pl.DataFrame) -> pl.DataFrame:
    casts: list[pl.Expr] = []
    for col in ALERT_COLUMNS:
        if col == "captured_at" or col == "snapshot_count":
            continue
        if col in df.columns and df.schema[col] != pl.String:
            casts.append(pl.col(col).cast(pl.String))
    if "snapshot_count" in df.columns and df.schema["snapshot_count"] != pl.Int64:
        casts.append(pl.col("snapshot_count").cast(pl.Int64))
    if casts:
        df = df.with_columns(casts)
    if "captured_at" in df.columns:
        dtype = df.schema["captured_at"]
        if isinstance(dtype, pl.Datetime):
            if dtype.time_zone is not None:
                df = df.with_columns(pl.col("captured_at").dt.convert_time_zone("UTC"))
            else:
                df = df.with_columns(pl.col("captured_at").dt.replace_time_zone("UTC"))
        else:
            df = df.with_columns(pl.col("captured_at").cast(pl.Datetime("us", "UTC")))
    return df.select(list(ALERT_COLUMNS))


def load_unique_alerts(rt_db_path: Path | str = config.RT_DB_PATH) -> pl.DataFrame:
    """Load deduplicated GTFS-RT alerts from the RT DuckDB archive (read-only).

    Repeated alert snapshots are collapsed by
    ``(feed_key, entity_id, header_text, effect, cause)``; the latest
    ``captured_at`` snapshot's text/severity is kept and ``snapshot_count``
    records how many raw snapshots were collapsed. Returns an empty frame with
    the expected columns when the ``rt_alerts`` table/view is absent.
    """
    path = Path(rt_db_path)
    if not path.exists():
        raise FileNotFoundError(f"RT DuckDB not found: {path}. Run `aichi-transit extract-rt`.")
    con = duckdb.connect(path.as_posix(), read_only=True)
    try:
        found = con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'rt_alerts'"
        ).fetchone()[0]
        if not found:
            return _empty_alerts_frame()
        sql = """
            WITH base AS (
                SELECT feed_key, entity_id, header_text, description_text,
                       effect, cause, severity_level,
                       CAST(captured_at AS TIMESTAMPTZ) AS captured_at
                FROM rt_alerts
            ),
            ranked AS (
                SELECT *,
                       COUNT(*) OVER (
                           PARTITION BY feed_key, entity_id, header_text, effect, cause
                       ) AS snapshot_count,
                       ROW_NUMBER() OVER (
                           PARTITION BY feed_key, entity_id, header_text, effect, cause
                           ORDER BY captured_at DESC
                       ) AS rn
                FROM base
            )
            SELECT feed_key, entity_id, header_text, description_text,
                   effect, cause, severity_level, captured_at, snapshot_count
            FROM ranked
            WHERE rn = 1
            ORDER BY feed_key, entity_id, captured_at
        """
        df = _query_polars(con, sql)
    finally:
        con.close()
    if df.is_empty():
        return _empty_alerts_frame()
    return _normalize_alerts(df)


def _iso_ts(value: Any) -> str | None:
    if value is None:
        return None
    iso = getattr(value, "isoformat", None)
    if callable(iso):
        return str(iso())
    return str(value)


def alert_summary(alerts_df: pl.DataFrame) -> dict[str, Any]:
    """Summarise unique alerts: counts, per-feed breakdown, headings and time range."""
    n = alerts_df.height
    has_snapshots = "snapshot_count" in alerts_df.columns
    raw_snapshots: int | None = None
    if has_snapshots:
        raw_snapshots = int(alerts_df["snapshot_count"].fill_null(0).sum()) if n else 0

    by_feed: dict[str, dict[str, Any]] = {}
    if n and "feed_key" in alerts_df.columns:
        for key, group in alerts_df.partition_by("feed_key", as_dict=True).items():
            feed_key = str(key[0] if isinstance(key, tuple) else key)
            headings = (
                sorted({str(h) for h in group["header_text"].to_list() if h is not None})
                if "header_text" in group.columns
                else []
            )
            entry: dict[str, Any] = {"unique_alerts": group.height, "headings": headings}
            if has_snapshots:
                entry["raw_snapshots"] = int(group["snapshot_count"].fill_null(0).sum())
            by_feed[feed_key] = entry

    heading_counts: dict[str, int] = {}
    if "header_text" in alerts_df.columns and n:
        for value, count in alerts_df["header_text"].drop_nulls().value_counts().iter_rows():
            heading_counts[str(value)] = int(count)
    ordered = sorted(heading_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    headings = [text for text, _ in ordered]
    top_headings = [{"header_text": text, "count": count} for text, count in ordered[:10]]

    captured_at_min: str | None = None
    captured_at_max: str | None = None
    if n and "captured_at" in alerts_df.columns:
        series = alerts_df["captured_at"].drop_nulls()
        if series.len():
            captured_at_min = _iso_ts(series.min())
            captured_at_max = _iso_ts(series.max())

    return {
        "unique_alerts": int(n),
        "raw_snapshots": raw_snapshots,
        "by_feed": by_feed,
        "headings": headings,
        "heading_counts": heading_counts,
        "top_headings": top_headings,
        "captured_at_min": captured_at_min,
        "captured_at_max": captured_at_max,
    }


def _score_metrics(group: pl.DataFrame, anomaly_col: str) -> dict[str, Any]:
    obs = group.height
    anomalies = int(group.filter(pl.col(anomaly_col).fill_null(False)).height) if obs else 0
    return {
        "observations": obs,
        "obs": obs,
        "anomalies": anomalies,
        "anomaly_rate": (anomalies / obs) if obs else None,
        "rate_ci95": wilson_interval(anomalies, obs),
    }


def summarize_scores_with_ci(
    scored: pl.DataFrame,
    anomaly_col: str = "is_anomaly",
    group_cols: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Like :func:`summarize_scores` but adds Wilson 95% CIs for anomaly rates.

    Returns overall metrics, per-feed metrics, and an optional ``by_group``
    breakdown when ``group_cols`` is supplied. Empty frames return zero counts
    and ``None`` rates/bounds without error.
    """
    n = scored.height
    if n and anomaly_col not in scored.columns:
        raise ValueError(f"missing anomaly column: {anomaly_col}")
    if n == 0:
        out: dict[str, Any] = {
            "observations": 0,
            "obs": 0,
            "anomalies": 0,
            "anomaly_rate": None,
            "rate_ci95": wilson_interval(0, 0),
            "by_feed": {},
        }
    else:
        out = _score_metrics(scored, anomaly_col)
        by_feed: dict[str, dict[str, Any]] = {}
        if "feed_key" in scored.columns:
            for key, group in scored.partition_by("feed_key", as_dict=True).items():
                feed_key = str(key[0] if isinstance(key, tuple) else key)
                by_feed[feed_key] = _score_metrics(group, anomaly_col)
        out["by_feed"] = by_feed

    if group_cols is not None:
        groups = list(group_cols)
        if not groups:
            raise ValueError("group_cols must not be empty")
        by_group: dict[str, dict[str, Any]] = {}
        if n:
            missing = [c for c in groups if c not in scored.columns]
            if missing:
                raise ValueError(f"missing group columns: {missing}")
            for key, group in scored.partition_by(
                groups, as_dict=True, maintain_order=True
            ).items():
                values = key if isinstance(key, tuple) else (key,)
                label = "|".join(str(v) for v in values)
                by_group[label] = _score_metrics(group, anomaly_col)
        out["by_group"] = by_group
    return out
