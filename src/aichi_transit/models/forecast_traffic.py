"""Layer A (xROAD) short-horizon traffic volume forecasting.

This module turns tidy xROAD observations (see
``aichi_transit.collect.xroad``) into supervised per-horizon tabular examples,
trains a small LightGBM regressor per horizon, and evaluates it with strictly
time-based rolling-origin folds from ``aichi_transit.models.forecast``.

Target definition and leakage boundary
--------------------------------------
Observations are interval-start timestamps. For a grid of ``freq_min`` minutes
(5 minutes for xROAD 5-minute counts, 60 for hourly counts), a training row is
identified by an issue time ``T`` and a horizon ``H`` (minutes):

- every feature at issue time ``T`` uses only observations and optional
  covariates whose timestamp is ``<= T`` (lags, trailing rolling windows,
  forward-filled passthrough covariates and baselines);
- calendar features are computed from ``target_at = T + H`` (deterministic and
  known at issue time);
- the target is ``count`` at ``target_at = T + H`` (the same measurement slot
  ``H`` minutes later; for 5-minute data this is the 5-minute bucket starting
  at ``T + H``, for hourly data the hourly bucket starting ``H`` minutes later).

Horizons must be a positive multiple of ``freq_min`` and at most 24 hours so
that even the "previous day at the target slot" lag stays at or before ``T``.
Folds are computed on ``target_at``: training rows satisfy
``target_at < test_start`` and test rows ``test_start <= target_at < test_end``,
so no target from the test window enters training.

Units
-----
Counts are modelled in the units supplied by the tidy frame (``veh/5min`` for
5-minute xROAD layers, ``veh/hour`` for hourly layers). Use
:func:`aggregate_traffic` to resample 5-minute counts to 15/30/60-minute sums
(``veh/15min`` etc.) before building features if a coarser grid is desired.

Weather / exogenous covariates
------------------------------
Optional numeric columns (for example ``precip_mm``, ``temperature_c``,
``holiday_flag``) can be passed via ``passthrough_cols``. They are forward-filled
within each series to issue time ``T``; this module never fetches weather or
holiday data and makes no assumption about external licences/terms. For genuine
forecasting, only covariates knowable at issue time ``T`` (e.g. forecasts issued
``<= T`` or lagged observations) should be attached to each timestamp; observed
future weather must not be used.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from ..collect.xroad import xroad_status
from .forecast import metrics_by_group, rolling_origin_folds

DEFAULT_HORIZONS_MIN: tuple[int, ...] = (15, 30, 60)
DEFAULT_ROLL_WINDOWS_MIN: tuple[int, ...] = (15, 30, 60)
DEFAULT_FREQ_MIN = 5
DATA_PATH_ENV = "XROAD_DATA_PATH"
DEFAULT_DATA_PATH = "data/xroad/traffic_observations.parquet"
FREQ_ENV = "XROAD_FREQ_MIN"
HORIZONS_ENV = "XROAD_HORIZONS_MIN"

_LAG_FEATURES: tuple[str, ...] = (
    "lag_now",
    "lag_prev_step",
    "lag_24h",
    "lag_168h",
    "slot_lag_1d",
    "slot_lag_7d",
)
_CALENDAR_FEATURES: tuple[str, ...] = (
    "hour_sin",
    "hour_cos",
    "minute_sin",
    "minute_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
)
_META_COLUMNS: tuple[str, ...] = (
    "issue_at",
    "target_at",
    "horizon_min",
    "target",
    "persistence",
    "recent_window",
    "seasonal_naive_week",
    "seasonal_naive_day",
    "seasonal_naive",
)


class TrafficDataError(ValueError):
    """Raised when the input observations or configuration are invalid."""


@dataclass(frozen=True)
class TrafficModelConfig:
    """Small, fixed LightGBM configuration (no test-set tuning)."""

    objective: str = "regression_l1"
    alpha: float | None = None  # used only when objective="quantile"
    n_estimators: int = 120
    learning_rate: float = 0.05
    num_leaves: int = 15
    max_depth: int = -1
    min_child_samples: int = 20
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.8
    reg_lambda: float = 0.0
    random_state: int = 42
    n_jobs: int = 1
    min_train_rows: int = 30
    clip_nonnegative: bool = True


@dataclass
class TrafficEvaluationResult:
    """Result bundle returned by :func:`evaluate_traffic_forecast`."""

    status: str
    reason: str
    horizons_min: tuple[int, ...]
    freq_min: int
    series_cols: tuple[str, ...]
    predictions: pl.DataFrame
    metrics_by_horizon: list[dict[str, Any]] = field(default_factory=list)
    metrics_by_horizon_site: list[dict[str, Any]] = field(default_factory=list)
    baseline_comparison: list[dict[str, Any]] = field(default_factory=list)
    baseline_comparison_by_site: list[dict[str, Any]] = field(default_factory=list)
    model_card: dict[str, Any] = field(default_factory=dict)
    folds: pl.DataFrame = field(default_factory=pl.DataFrame)

    def to_summary_dict(self) -> dict[str, Any]:
        """JSON-friendly summary (excludes per-row predictions)."""
        return {
            "status": self.status,
            "reason": self.reason,
            "horizons_min": list(self.horizons_min),
            "freq_min": self.freq_min,
            "series_cols": list(self.series_cols),
            "n_predictions": self.predictions.height,
            "metrics_by_horizon": self.metrics_by_horizon,
            "metrics_by_horizon_site": self.metrics_by_horizon_site,
            "baseline_comparison": self.baseline_comparison,
            "baseline_comparison_by_site": self.baseline_comparison_by_site,
            "model_card": self.model_card,
        }


# ---------------------------------------------------------------------------
# Feature names / validation helpers
# ---------------------------------------------------------------------------


def _validate_freq_and_horizons(
    horizons_min: Sequence[int], freq_min: int, roll_windows_min: Sequence[int]
) -> tuple[tuple[int, ...], int, tuple[int, ...]]:
    if isinstance(freq_min, bool) or not isinstance(freq_min, int) or freq_min < 1:
        raise TrafficDataError("freq_min must be a positive integer")
    if 1440 % freq_min != 0:
        raise TrafficDataError(
            "freq_min must divide 1440 minutes (e.g. 5, 10, 15, 30, 60) so daily lags align"
        )
    if not horizons_min:
        raise TrafficDataError("horizons_min must contain at least one horizon")
    horizons: list[int] = []
    for horizon in horizons_min:
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
            raise TrafficDataError(f"invalid horizon_min: {horizon!r}")
        if horizon % freq_min != 0:
            raise TrafficDataError(
                f"horizon_min={horizon} is not a multiple of freq_min={freq_min}; "
                "use matching granularity (e.g. 5-minute data for 15/30/60, "
                "or hourly data with 60-minute horizon)"
            )
        if horizon > 1440:
            raise TrafficDataError("horizon_min must be <= 1440 (24 hours) to avoid leakage")
        if horizon not in horizons:
            horizons.append(horizon)
    roll_windows: list[int] = []
    for window in roll_windows_min:
        if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
            raise TrafficDataError(f"invalid rolling window: {window!r}")
        if window not in roll_windows:
            roll_windows.append(window)
    return tuple(horizons), freq_min, tuple(roll_windows)


def traffic_feature_names(
    series_cols: Sequence[str],
    *,
    roll_windows_min: Sequence[int] = DEFAULT_ROLL_WINDOWS_MIN,
    passthrough_cols: Sequence[str] = (),
) -> tuple[list[str], list[str]]:
    """Return ``(numeric_feature_names, categorical_feature_names)``."""
    numeric: list[str] = list(_LAG_FEATURES)
    numeric.extend(f"roll_mean_{int(w)}m" for w in roll_windows_min)
    numeric.extend(f"roll_max_{int(w)}m" for w in roll_windows_min)
    numeric.extend(_CALENDAR_FEATURES)
    numeric.extend(passthrough_cols)
    categorical = list(series_cols)
    return numeric, categorical


def resolve_series_cols(
    observations: pl.DataFrame, series_cols: Sequence[str] | None = None
) -> tuple[str, ...]:
    """Resolve series keys: explicit, else (site_id, direction) when present."""
    if "site_id" not in observations.columns:
        raise TrafficDataError("observations must contain a 'site_id' column")
    if series_cols is not None:
        cols = tuple(series_cols)
        if not cols:
            raise TrafficDataError("series_cols must not be empty")
        missing = [c for c in cols if c not in observations.columns]
        if missing:
            raise TrafficDataError(f"missing series columns: {missing}")
        if "site_id" not in cols:
            raise TrafficDataError("series_cols must include 'site_id'")
        return cols
    if "direction" in observations.columns and (
        observations.height == 0 or observations["direction"].null_count() < observations.height
    ):
        return ("site_id", "direction")
    return ("site_id",)


def _validate_tidy(
    observations: pl.DataFrame,
    *,
    series_cols: Sequence[str] | None,
    passthrough_cols: Sequence[str],
    time_col: str,
    value_col: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if not isinstance(observations, pl.DataFrame):
        raise TypeError("observations must be a polars DataFrame")
    required = {"site_id", time_col, value_col}
    missing = [c for c in sorted(required) if c not in observations.columns]
    if missing:
        raise TrafficDataError(f"observations is missing required columns: {missing}")
    resolved = resolve_series_cols(observations, series_cols)
    passthrough = tuple(passthrough_cols)
    missing_pass = [c for c in passthrough if c not in observations.columns]
    if missing_pass:
        raise TrafficDataError(f"missing passthrough columns: {missing_pass}")
    return resolved, passthrough


def _normalize_time_column(frame: pl.DataFrame, time_col: str) -> pl.DataFrame:
    dtype = frame.schema[time_col]
    if dtype == pl.Datetime("us"):
        return frame
    if isinstance(dtype, pl.Datetime):
        target = pl.Datetime("us", time_zone=dtype.time_zone)
        return frame.with_columns(pl.col(time_col).cast(target))
    if dtype == pl.Date:
        return frame.with_columns(pl.col(time_col).cast(pl.Datetime("us")))
    if dtype == pl.String:
        return frame.with_columns(pl.col(time_col).str.to_datetime(time_unit="us"))
    return frame.with_columns(pl.col(time_col).cast(pl.Datetime("us")))


# ---------------------------------------------------------------------------
# Resampling / aggregation helper
# ---------------------------------------------------------------------------


def aggregate_traffic(
    observations: pl.DataFrame,
    *,
    target_minutes: int | None = None,
    source_freq_min: int = 5,
    agg: str = "sum",
    series_cols: Sequence[str] | None = None,
    complete_only: bool = True,
    time_col: str = "observed_at",
    value_col: str = "count",
) -> pl.DataFrame:
    """Aggregate traffic counts to coarser bins or across directions.

    With ``target_minutes`` set, timestamps are truncated to bins of that length
    and counts are summed (``veh/{target_minutes}min`` for 5-minute inputs) or
    averaged. ``source_freq_min`` defines one source interval; when
    ``complete_only`` is True (default), a bin is kept only if it contains all
    ``target_minutes / source_freq_min`` non-null observations (so partial bins
    are not silently under-counted). With ``target_minutes=None`` no time bins
    are created: rows sharing ``(series_cols, timestamp)`` are combined, which is
    useful to sum both directions into a site total by passing
    ``series_cols=("site_id",)`` and ``agg="sum"``.

    Output columns are ``series_cols`` + ``time_col`` + ``value_col`` (Float64)
    + ``n_obs`` (Int64, non-null observations per group).
    """
    if agg not in {"sum", "mean"}:
        raise TrafficDataError("agg must be 'sum' or 'mean'")
    resolved, _ = _validate_tidy(
        observations,
        series_cols=series_cols,
        passthrough_cols=(),
        time_col=time_col,
        value_col=value_col,
    )
    work = observations.select([*resolved, time_col, value_col])
    work = _normalize_time_column(work, time_col)
    work = work.with_columns(pl.col(value_col).cast(pl.Float64, strict=False))

    expected: int | None = None
    if target_minutes is not None:
        if (
            isinstance(target_minutes, bool)
            or not isinstance(target_minutes, int)
            or target_minutes <= 0
        ):
            raise TrafficDataError("target_minutes must be a positive integer or None")
        if source_freq_min < 1 or target_minutes % source_freq_min != 0:
            raise TrafficDataError("target_minutes must be a positive multiple of source_freq_min")
        expected = target_minutes // source_freq_min
        work = work.with_columns(pl.col(time_col).dt.truncate(f"{target_minutes}m").alias(time_col))

    group_cols = [*resolved, time_col]
    if agg == "sum":
        agg_expr = pl.col(value_col).sum().alias(value_col)
    else:
        agg_expr = pl.col(value_col).mean().alias(value_col)
    out = work.group_by(group_cols, maintain_order=True).agg(
        [agg_expr, pl.col(value_col).count().cast(pl.Int64).alias("n_obs")]
    )
    if expected is not None and complete_only:
        out = out.filter(pl.col("n_obs") == expected)
    return out.sort([*resolved, time_col])


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------


def _empty_feature_frame(series_cols: Sequence[str], numeric_cols: Sequence[str]) -> pl.DataFrame:
    schema: dict[str, pl.DataType] = {c: pl.String for c in series_cols}
    schema.update(
        {
            "issue_at": pl.Datetime("us"),
            "target_at": pl.Datetime("us"),
            "horizon_min": pl.Int64,
            "target": pl.Float64,
            "persistence": pl.Float64,
            "recent_window": pl.Float64,
            "seasonal_naive_week": pl.Float64,
            "seasonal_naive_day": pl.Float64,
            "seasonal_naive": pl.Float64,
        }
    )
    schema.update({c: pl.Float64 for c in numeric_cols})
    return pl.DataFrame(schema=schema)


def _prepare_grid(
    observations: pl.DataFrame,
    *,
    series_cols: Sequence[str],
    passthrough_cols: Sequence[str],
    freq_min: int,
    time_col: str,
    value_col: str,
) -> pl.DataFrame | None:
    work = observations.select([*series_cols, time_col, value_col, *passthrough_cols])
    work = _normalize_time_column(work, time_col)
    work = work.with_columns(
        [
            *[pl.col(c).cast(pl.String, strict=False).alias(c) for c in series_cols],
            pl.col(value_col).cast(pl.Float64, strict=False).alias(value_col),
            *[pl.col(c).cast(pl.Float64, strict=False).alias(c) for c in passthrough_cols],
        ]
    )
    work = work.filter(pl.col(time_col).is_not_null() & pl.col("site_id").is_not_null())
    if "direction" in series_cols:
        work = work.with_columns(pl.col("direction").fill_null("unknown"))
    work = work.sort([*series_cols, time_col])
    work = work.unique(subset=[*series_cols, time_col], keep="last", maintain_order=True)
    if work.is_empty():
        return None

    time_dtype = work.schema[time_col]
    interval = f"{freq_min // 60}h" if freq_min % 60 == 0 else f"{freq_min}m"
    frames: list[pl.DataFrame] = []
    for _, part in work.group_by(list(series_cols), maintain_order=True):
        part = part.sort(time_col)
        t_min = part[time_col].min()
        t_max = part[time_col].max()
        if t_min is None or t_max is None:
            continue
        grid_times = pl.datetime_range(
            t_min,
            t_max,
            interval=interval,
            eager=True,
            time_unit=time_dtype.time_unit,
            time_zone=time_dtype.time_zone,
        )
        grid_part = pl.DataFrame({time_col: grid_times}).join(part, on=time_col, how="left")
        frames.append(grid_part)
    if not frames:
        return None
    grid = pl.concat(frames, how="vertical")
    return grid.sort([*series_cols, time_col])


def _build_horizon_frame(
    grid: pl.DataFrame,
    *,
    horizon_min: int,
    freq_min: int,
    series_cols: Sequence[str],
    passthrough_cols: Sequence[str],
    roll_windows_min: Sequence[int],
    time_col: str,
    value_col: str,
) -> pl.DataFrame:
    steps = horizon_min // freq_min
    steps_day = 1440 // freq_min
    steps_week = 10080 // freq_min
    series = list(series_cols)
    val = pl.col(value_col)

    frame = grid.with_columns(
        [
            pl.col(time_col).alias("issue_at"),
            (pl.col(time_col) + pl.duration(minutes=horizon_min)).alias("target_at"),
        ]
    )

    stage1: list[pl.Expr] = [
        val.alias("lag_now"),
        val.shift(1).over(series).alias("lag_prev_step"),
        val.shift(steps_day).over(series).alias("lag_24h"),
        val.shift(steps_week).over(series).alias("lag_168h"),
        val.shift(steps_day - steps).over(series).alias("slot_lag_1d"),
        val.shift(steps_week - steps).over(series).alias("slot_lag_7d"),
        val.shift(-steps).over(series).alias("target"),
        val.forward_fill().over(series).alias("persistence"),
        val.rolling_mean(window_size=max(1, 60 // freq_min), min_samples=1)
        .over(series)
        .alias("recent_window"),
    ]
    for window in roll_windows_min:
        window_steps = max(1, int(window) // freq_min)
        stage1.append(
            val.rolling_mean(window_size=window_steps, min_samples=1)
            .over(series)
            .alias(f"roll_mean_{int(window)}m")
        )
        stage1.append(
            val.rolling_max(window_size=window_steps, min_samples=1)
            .over(series)
            .alias(f"roll_max_{int(window)}m")
        )
    for col in passthrough_cols:
        stage1.append(pl.col(col).forward_fill().over(series).alias(col))
    frame = frame.with_columns(stage1)

    frame = frame.with_columns(
        [
            pl.col("slot_lag_7d").alias("seasonal_naive_week"),
            pl.col("slot_lag_1d").alias("seasonal_naive_day"),
            pl.coalesce(
                [pl.col("slot_lag_7d"), pl.col("slot_lag_1d"), pl.col("persistence")]
            ).alias("seasonal_naive"),
        ]
    )

    target = pl.col("target_at")
    hour_frac = (
        target.dt.hour().cast(pl.Float64)
        + target.dt.minute().cast(pl.Float64) / 60.0
        + target.dt.second().cast(pl.Float64) / 3600.0
    )
    minute_frac = target.dt.minute().cast(pl.Float64) + target.dt.second().cast(pl.Float64) / 60.0
    dow = target.dt.weekday().cast(pl.Float64) - 1.0  # Monday=0 .. Sunday=6
    hour_angle = 2.0 * math.pi * hour_frac / 24.0
    minute_angle = 2.0 * math.pi * minute_frac / 60.0
    dow_angle = 2.0 * math.pi * dow / 7.0
    frame = frame.with_columns(
        [
            hour_angle.sin().alias("hour_sin"),
            hour_angle.cos().alias("hour_cos"),
            minute_angle.sin().alias("minute_sin"),
            minute_angle.cos().alias("minute_cos"),
            dow_angle.sin().alias("dow_sin"),
            dow_angle.cos().alias("dow_cos"),
            (dow >= 5.0).cast(pl.Float64).alias("is_weekend"),
        ]
    )
    frame = frame.with_columns(pl.lit(horizon_min).cast(pl.Int64).alias("horizon_min"))

    numeric_cols, _ = traffic_feature_names(
        series_cols, roll_windows_min=roll_windows_min, passthrough_cols=passthrough_cols
    )
    columns = [*series, *_META_COLUMNS, *numeric_cols]
    return frame.select(columns)


def build_traffic_features(
    observations: pl.DataFrame,
    *,
    horizons_min: Sequence[int] = DEFAULT_HORIZONS_MIN,
    freq_min: int = DEFAULT_FREQ_MIN,
    series_cols: Sequence[str] | None = None,
    passthrough_cols: Sequence[str] = (),
    roll_windows_min: Sequence[int] = DEFAULT_ROLL_WINDOWS_MIN,
    time_col: str = "observed_at",
    value_col: str = "count",
) -> pl.DataFrame:
    """Build long-format per-horizon supervised examples from tidy counts.

    Returns one row per ``(horizon_min, series..., issue_at)`` with features,
    baselines (``persistence``, ``seasonal_naive_week``, ``seasonal_naive_day``,
    ``seasonal_naive``), and ``target`` at ``target_at = issue_at + horizon_min``.
    Rows near the end of the history have null targets. Empty input returns an
    empty typed frame. Timestamps must lie on the ``freq_min`` grid.
    """
    horizons, freq, windows = _validate_freq_and_horizons(horizons_min, freq_min, roll_windows_min)
    resolved, passthrough = _validate_tidy(
        observations,
        series_cols=series_cols,
        passthrough_cols=passthrough_cols,
        time_col=time_col,
        value_col=value_col,
    )
    numeric_cols, _ = traffic_feature_names(
        resolved, roll_windows_min=windows, passthrough_cols=passthrough
    )
    empty = _empty_feature_frame(resolved, numeric_cols)
    if observations.is_empty():
        return empty
    grid = _prepare_grid(
        observations,
        series_cols=resolved,
        passthrough_cols=passthrough,
        freq_min=freq,
        time_col=time_col,
        value_col=value_col,
    )
    if grid is None:
        return empty
    frames = [
        _build_horizon_frame(
            grid,
            horizon_min=horizon,
            freq_min=freq,
            series_cols=resolved,
            passthrough_cols=passthrough,
            roll_windows_min=windows,
            time_col=time_col,
            value_col=value_col,
        )
        for horizon in horizons
    ]
    result = pl.concat(frames, how="vertical")
    return result.sort(["horizon_min", *resolved, "target_at"])


# ---------------------------------------------------------------------------
# LightGBM model helpers
# ---------------------------------------------------------------------------


def _fit_category_maps(
    train: pl.DataFrame, categorical_cols: Sequence[str]
) -> list[dict[str, float]]:
    maps: list[dict[str, float]] = []
    for col in categorical_cols:
        values = sorted({v for v in train[col].cast(pl.String).to_list() if v is not None})
        maps.append({v: float(i + 1) for i, v in enumerate(values)})
    return maps


def _feature_matrix(
    frame: pl.DataFrame,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    cat_maps: Sequence[Mapping[str, float]],
) -> np.ndarray:
    columns: list[np.ndarray] = []
    for col in numeric_cols:
        arr = frame[col].cast(pl.Float64).to_numpy().astype(np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        columns.append(arr)
    for col, mapping in zip(categorical_cols, cat_maps, strict=True):
        values = frame[col].cast(pl.String).to_list()
        arr = np.array(
            [np.nan if v is None else mapping.get(v, np.nan) for v in values],
            dtype=np.float64,
        )
        columns.append(arr)
    if not columns:
        return np.empty((frame.height, 0), dtype=np.float64)
    return np.column_stack(columns)


def _model_params(config: TrafficModelConfig) -> dict[str, Any]:
    params: dict[str, Any] = {
        "objective": config.objective,
        "n_estimators": config.n_estimators,
        "learning_rate": config.learning_rate,
        "num_leaves": config.num_leaves,
        "max_depth": config.max_depth,
        "min_child_samples": config.min_child_samples,
        "subsample": config.subsample,
        "subsample_freq": config.subsample_freq,
        "colsample_bytree": config.colsample_bytree,
        "reg_lambda": config.reg_lambda,
        "random_state": config.random_state,
        "n_jobs": config.n_jobs,
        "verbose": -1,
        "deterministic": True,
        "force_col_wise": True,
    }
    if config.objective == "quantile" and config.alpha is not None:
        params["alpha"] = config.alpha
    return params


def _fit_model(
    train: pl.DataFrame,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    config: TrafficModelConfig,
) -> tuple[lgb.LGBMRegressor, list[dict[str, float]]] | None:
    """Fit one LightGBM model on rows with finite targets; None if unusable."""
    target = train["target"].cast(pl.Float64).to_numpy()
    mask = np.isfinite(target)
    if int(mask.sum()) < max(1, config.min_train_rows):
        return None
    train_clean = train.filter(pl.Series(mask, strict=True))
    cat_maps = _fit_category_maps(train_clean, categorical_cols)
    features = _feature_matrix(train_clean, numeric_cols, categorical_cols, cat_maps)
    if features.size == 0 or not np.isfinite(features).any():
        return None
    y = target[mask].astype(np.float64, copy=False)
    model = lgb.LGBMRegressor(**_model_params(config))
    cat_indices = list(range(len(numeric_cols), len(numeric_cols) + len(categorical_cols)))
    if cat_indices:
        model.fit(features, y, categorical_feature=cat_indices)
    else:
        model.fit(features, y)
    return model, cat_maps


def _predict_model(
    model: lgb.LGBMRegressor,
    frame: pl.DataFrame,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    cat_maps: Sequence[Mapping[str, float]],
    config: TrafficModelConfig,
) -> np.ndarray:
    features = _feature_matrix(frame, numeric_cols, categorical_cols, cat_maps)
    pred = np.asarray(model.predict(features), dtype=np.float64)
    if config.clip_nonnegative:
        pred = np.clip(pred, 0.0, None)
    pred[~np.isfinite(pred)] = np.nan
    return pred


def predict_quantiles(
    train: pl.DataFrame,
    test: pl.DataFrame,
    *,
    series_cols: Sequence[str],
    roll_windows_min: Sequence[int] = DEFAULT_ROLL_WINDOWS_MIN,
    passthrough_cols: Sequence[str] = (),
    alphas: Sequence[float] = (0.1, 0.5, 0.9),
    config: TrafficModelConfig | None = None,
) -> pl.DataFrame:
    """Optional quantile forecasts for an already-built horizon frame.

    Trains one LightGBM quantile model per alpha on ``train`` (must contain
    finite ``target``) and predicts on ``test``. Returns key columns (series +
    ``issue_at``, ``target_at``) plus ``q{round(alpha*100):02d}`` columns.
    """
    base = config or TrafficModelConfig()
    numeric_cols, categorical_cols = traffic_feature_names(
        series_cols, roll_windows_min=roll_windows_min, passthrough_cols=passthrough_cols
    )
    train_clean = train.filter(pl.col("target").is_not_null())
    keys = [*series_cols, "issue_at", "target_at"]
    out = test.select(keys)
    if train_clean.height < base.min_train_rows:
        for alpha in alphas:
            out = out.with_columns(
                pl.lit(None, dtype=pl.Float64).alias(f"q{round(alpha * 100):02d}")
            )
        return out
    cat_maps = _fit_category_maps(train_clean, categorical_cols)
    features = _feature_matrix(train_clean, numeric_cols, categorical_cols, cat_maps)
    y = train_clean["target"].cast(pl.Float64).to_numpy()
    y_mask = np.isfinite(y)
    features = features[y_mask]
    y = y[y_mask]
    for alpha in alphas:
        qconfig = TrafficModelConfig(
            **{
                **base.__dict__,
                "objective": "quantile",
                "alpha": float(alpha),
                "n_estimators": base.n_estimators,
            }
        )
        model = lgb.LGBMRegressor(**_model_params(qconfig))
        cat_indices = list(range(len(numeric_cols), len(numeric_cols) + len(categorical_cols)))
        if cat_indices:
            model.fit(features, y, categorical_feature=cat_indices)
        else:
            model.fit(features, y)
        pred = np.asarray(
            model.predict(_feature_matrix(test, numeric_cols, categorical_cols, cat_maps)),
            dtype=np.float64,
        )
        if base.clip_nonnegative:
            pred = np.clip(pred, 0.0, None)
        out = out.with_columns(pl.Series(f"q{round(alpha * 100):02d}", pred))
    return out


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _fill_baselines(test: pl.DataFrame, median_target: float | None) -> pl.DataFrame:
    out = test
    if median_target is not None and math.isfinite(median_target):
        out = out.with_columns(
            [
                pl.col("seasonal_naive").fill_null(float(median_target)).alias("y_naive"),
                pl.col("persistence").fill_null(float(median_target)).alias("y_persistence"),
                pl.col("recent_window").fill_null(float(median_target)).alias("y_recent_window"),
            ]
        )
    else:
        out = out.with_columns(
            [
                pl.col("seasonal_naive").alias("y_naive"),
                pl.col("persistence").alias("y_persistence"),
                pl.col("recent_window").alias("y_recent_window"),
            ]
        )
    return out


def _improvement(base: float | None, model: float | None) -> float | None:
    if base is None or model is None or not math.isfinite(base) or base == 0.0:
        return None
    if not math.isfinite(model):
        return None
    return (base - model) / base


def _comparison_rows(predictions: pl.DataFrame, group_cols: Sequence[str]) -> list[dict[str, Any]]:
    model = metrics_by_group(
        predictions, group_cols, y_true_col="y_true", y_pred_col="y_pred", y_naive_col="y_naive"
    )
    naive = metrics_by_group(
        predictions,
        group_cols,
        y_true_col="y_true",
        y_pred_col="y_naive",
        y_naive_col="y_naive",
    )
    persistence = metrics_by_group(
        predictions,
        group_cols,
        y_true_col="y_true",
        y_pred_col="y_persistence",
        y_naive_col="y_naive",
    )
    recent = metrics_by_group(
        predictions,
        group_cols,
        y_true_col="y_true",
        y_pred_col="y_recent_window",
        y_naive_col="y_naive",
    )
    naive_by_key = {tuple(row[c] for c in group_cols): row for row in naive}
    persist_by_key = {tuple(row[c] for c in group_cols): row for row in persistence}
    recent_by_key = {tuple(row[c] for c in group_cols): row for row in recent}
    rows: list[dict[str, Any]] = []
    for model_row in model:
        key = tuple(model_row[c] for c in group_cols)
        naive_row = naive_by_key.get(key, {})
        persist_row = persist_by_key.get(key, {})
        recent_row = recent_by_key.get(key, {})
        model_mae = model_row.get("mae")
        naive_mae = naive_row.get("mae")
        persist_mae = persist_row.get("mae")
        recent_mae = recent_row.get("mae")
        row: dict[str, Any] = {c: model_row[c] for c in group_cols}
        row.update(
            {
                "n": model_row.get("n"),
                "model_mae": model_mae,
                "seasonal_naive_mae": naive_mae,
                "persistence_mae": persist_mae,
                "recent_window_mae": recent_mae,
                "model_rmse": model_row.get("rmse"),
                "seasonal_naive_rmse": naive_row.get("rmse"),
                "persistence_rmse": persist_row.get("rmse"),
                "recent_window_rmse": recent_row.get("rmse"),
                "model_wape": model_row.get("wape"),
                "model_smape": model_row.get("smape"),
                "model_mase": model_row.get("mase"),
                "mae_improvement_vs_seasonal_naive": _improvement(naive_mae, model_mae),
                "mae_improvement_vs_persistence": _improvement(persist_mae, model_mae),
                "mae_improvement_vs_recent_window": _improvement(recent_mae, model_mae),
            }
        )
        rows.append(row)
    return rows


_PREDICTION_SCHEMA_BASE: dict[str, pl.DataType] = {
    "fold_id": pl.Int64,
    "horizon_min": pl.Int64,
    "issue_at": pl.Datetime("us"),
    "target_at": pl.Datetime("us"),
    "y_true": pl.Float64,
    "y_pred": pl.Float64,
    "y_naive": pl.Float64,
    "y_persistence": pl.Float64,
    "y_recent_window": pl.Float64,
}


def _empty_predictions(series_cols: Sequence[str]) -> pl.DataFrame:
    schema: dict[str, pl.DataType] = {c: pl.String for c in series_cols}
    schema.update(_PREDICTION_SCHEMA_BASE)
    return pl.DataFrame(schema=schema)


def _empty_folds() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "horizon_min": pl.Int64,
            "fold_id": pl.Int64,
            "train_start": pl.Datetime("us"),
            "train_end": pl.Datetime("us"),
            "test_start": pl.Datetime("us"),
            "test_end": pl.Datetime("us"),
            "n_train": pl.Int64,
            "n_test": pl.Int64,
            "used": pl.Boolean,
            "reason": pl.String,
        }
    )


def _base_model_card(
    *,
    horizons: Sequence[int],
    freq_min: int,
    series_cols: Sequence[str],
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    passthrough_cols: Sequence[str],
    config: TrafficModelConfig,
    n_folds: int,
    test_hours: float,
    step_hours: float,
    min_train_hours: float,
) -> dict[str, Any]:
    return {
        "name": "aichi-traffic-lgbm",
        "model_type": "LightGBM.LGBMRegressor",
        "library_versions": {
            "lightgbm": lgb.__version__,
            "polars": pl.__version__,
            "numpy": np.__version__,
        },
        "target_definition": (
            "count at target_at = issue_at + horizon_min (interval-start timestamp; "
            "features use observations at or before issue_at)"
        ),
        "units": "counts in input units (veh/5min for 5-minute data, veh/hour for hourly)",
        "horizons_min": list(horizons),
        "freq_min": freq_min,
        "series_cols": list(series_cols),
        "feature_columns_numeric": list(numeric_cols),
        "feature_columns_categorical": list(categorical_cols),
        "passthrough_columns": list(passthrough_cols),
        "objective": config.objective,
        "hyperparameters": _model_params(config),
        "baselines": {
            "seasonal_naive": (
                "same target slot previous week (target_at - 7d) -> previous day "
                "(target_at - 1d) -> issue-time LOCF persistence -> training median"
            ),
            "persistence": "count at issue_at or last observed count <= issue_at (LOCF) -> training median",
            "recent_window": "trailing 60-minute mean up to issue_at -> training median",
        },
        "backtest": {
            "method": "rolling_origin_folds on target_at (strictly time-based expanding window)",
            "n_folds": n_folds,
            "test_hours": test_hours,
            "step_hours": step_hours,
            "min_train_hours": min_train_hours,
            "min_train_rows": config.min_train_rows,
        },
        "postprocessing": "predictions clipped at 0" if config.clip_nonnegative else "none",
        "leakage_guard": (
            "features at issue_at T use lags/rolling/forward-fill with observed_at <= T; "
            "training rows have target_at < test_start"
        ),
    }


def evaluate_traffic_forecast(
    observations: pl.DataFrame,
    *,
    horizons_min: Sequence[int] = DEFAULT_HORIZONS_MIN,
    freq_min: int = DEFAULT_FREQ_MIN,
    series_cols: Sequence[str] | None = None,
    passthrough_cols: Sequence[str] = (),
    roll_windows_min: Sequence[int] = DEFAULT_ROLL_WINDOWS_MIN,
    model_config: TrafficModelConfig | None = None,
    n_folds: int = 3,
    test_hours: float = 24.0,
    step_hours: float = 24.0,
    min_train_hours: float = 24.0,
) -> TrafficEvaluationResult:
    """Evaluate per-horizon traffic forecasts with rolling-origin folds.

    Trains one small LightGBM model per horizon per fold (no tuning on test),
    compares against seasonal-naive and persistence baselines, and returns
    per-horizon and per-(site, direction) metrics via the shared
    ``aichi_transit.models.forecast`` contract functions.
    """
    horizons, freq, windows = _validate_freq_and_horizons(horizons_min, freq_min, roll_windows_min)
    config = model_config or TrafficModelConfig()
    if not isinstance(observations, pl.DataFrame):
        raise TypeError("observations must be a polars DataFrame")
    if "site_id" not in observations.columns:
        resolved: tuple[str, ...] = ("site_id",)
    else:
        resolved = resolve_series_cols(observations, series_cols)
    passthrough = tuple(passthrough_cols)
    numeric_cols, categorical_cols = traffic_feature_names(
        resolved, roll_windows_min=windows, passthrough_cols=passthrough
    )
    model_card = _base_model_card(
        horizons=horizons,
        freq_min=freq,
        series_cols=resolved,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        passthrough_cols=passthrough,
        config=config,
        n_folds=n_folds,
        test_hours=test_hours,
        step_hours=step_hours,
        min_train_hours=min_train_hours,
    )

    def _insufficient(reason: str) -> TrafficEvaluationResult:
        model_card["status"] = "insufficient_data"
        model_card["reason"] = reason
        return TrafficEvaluationResult(
            status="insufficient_data",
            reason=reason,
            horizons_min=horizons,
            freq_min=freq,
            series_cols=resolved,
            predictions=_empty_predictions(resolved),
            model_card=model_card,
            folds=_empty_folds(),
        )

    if observations.is_empty():
        return _insufficient("empty observations")
    required = {"site_id", "observed_at", "count"}
    missing = [c for c in sorted(required) if c not in observations.columns]
    if missing:
        raise TrafficDataError(f"observations is missing required columns: {missing}")

    features = build_traffic_features(
        observations,
        horizons_min=horizons,
        freq_min=freq,
        series_cols=resolved,
        passthrough_cols=passthrough,
        roll_windows_min=windows,
    )
    if features.is_empty():
        return _insufficient("no rows after dropping null timestamps/site ids")

    all_predictions: list[pl.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    skip_reasons: list[str] = []
    training_rows: dict[str, int] = {}
    folds_used: dict[str, int] = {}
    for horizon in horizons:
        horizon_df = features.filter(pl.col("horizon_min") == horizon).sort(
            [*resolved, "target_at"]
        )
        folds = rolling_origin_folds(
            horizon_df["target_at"],
            n_folds=n_folds,
            test_hours=test_hours,
            step_hours=step_hours,
            min_train_hours=min_train_hours,
        )
        if not folds:
            skip_reasons.append(f"h={horizon}: no qualifying rolling-origin folds")
        horizon_used = 0
        for fold in folds:
            in_train = (pl.col("target_at") < fold.test_start) & pl.col("target").is_not_null()
            in_test = (
                (pl.col("target_at") >= fold.test_start)
                & (pl.col("target_at") < fold.test_end)
                & pl.col("target").is_not_null()
            )
            train = horizon_df.filter(in_train)
            test = horizon_df.filter(in_test)
            reason = ""
            fitted = None
            if train.height < max(1, config.min_train_rows):
                reason = f"too few training rows ({train.height} < {config.min_train_rows})"
            elif test.is_empty():
                reason = "no test rows in fold window"
            else:
                fitted = _fit_model(train, numeric_cols, categorical_cols, config)
                if fitted is None:
                    reason = "model could not be fitted (insufficient finite features/targets)"
            fold_rows.append(
                {
                    "horizon_min": horizon,
                    "fold_id": fold.fold_id,
                    "train_start": fold.train_start,
                    "train_end": fold.train_end,
                    "test_start": fold.test_start,
                    "test_end": fold.test_end,
                    "n_train": train.height,
                    "n_test": test.height,
                    "used": fitted is not None,
                    "reason": reason,
                }
            )
            if fitted is None:
                if reason:
                    skip_reasons.append(f"h={horizon} fold={fold.fold_id}: {reason}")
                continue
            model, cat_maps = fitted
            pred = _predict_model(model, test, numeric_cols, categorical_cols, cat_maps, config)
            finite_target = train["target"].cast(pl.Float64)
            finite_target = finite_target.filter(finite_target.is_finite())
            median_target = finite_target.median()
            median_float = float(median_target) if median_target is not None else None
            test_eval = _fill_baselines(test, median_float)
            pred_frame = test_eval.select(
                [
                    *resolved,
                    "issue_at",
                    "target_at",
                    "target",
                    "y_naive",
                    "y_persistence",
                    "y_recent_window",
                ]
            ).with_columns(
                [
                    pl.lit(fold.fold_id).cast(pl.Int64).alias("fold_id"),
                    pl.lit(horizon).cast(pl.Int64).alias("horizon_min"),
                    pl.col("target").cast(pl.Float64).alias("y_true"),
                    pl.Series("y_pred", pred, dtype=pl.Float64),
                ]
            )
            pred_frame = pred_frame.select(
                [
                    *resolved,
                    "fold_id",
                    "horizon_min",
                    "issue_at",
                    "target_at",
                    "y_true",
                    "y_pred",
                    "y_naive",
                    "y_persistence",
                    "y_recent_window",
                ]
            ).sort([*resolved, "target_at"])
            all_predictions.append(pred_frame)
            horizon_used += 1
            folds_used[str(horizon)] = horizon_used
            training_rows[str(horizon)] = training_rows.get(str(horizon), 0) + train.height

    if not all_predictions:
        reason = "no model predictions produced"
        if skip_reasons:
            reason = f"{reason}: " + "; ".join(skip_reasons[:4])
        return _insufficient(reason)

    predictions = pl.concat(all_predictions, how="vertical").sort(
        ["horizon_min", *resolved, "target_at"]
    )
    metrics_by_horizon = metrics_by_group(
        predictions,
        ["horizon_min"],
        y_true_col="y_true",
        y_pred_col="y_pred",
        y_naive_col="y_naive",
    )
    metrics_by_site = metrics_by_group(
        predictions,
        ["horizon_min", *resolved],
        y_true_col="y_true",
        y_pred_col="y_pred",
        y_naive_col="y_naive",
    )
    baseline_comparison = _comparison_rows(predictions, ["horizon_min"])
    baseline_comparison_by_site = _comparison_rows(predictions, ["horizon_min", *resolved])
    if fold_rows:
        folds_frame = pl.DataFrame(fold_rows).with_columns(
            [
                pl.col("horizon_min").cast(pl.Int64),
                pl.col("fold_id").cast(pl.Int64),
                pl.col("n_train").cast(pl.Int64),
                pl.col("n_test").cast(pl.Int64),
                pl.col("used").cast(pl.Boolean),
                pl.col("reason").cast(pl.String),
            ]
        )
        folds_frame = folds_frame.select(_empty_folds().columns)
    else:
        folds_frame = _empty_folds()

    model_card.update(
        {
            "status": "ok",
            "reason": "",
            "n_predictions": predictions.height,
            "training_rows_by_horizon": training_rows,
            "folds_used_by_horizon": folds_used,
            "skipped": skip_reasons,
        }
    )
    return TrafficEvaluationResult(
        status="ok",
        reason="",
        horizons_min=horizons,
        freq_min=freq,
        series_cols=resolved,
        predictions=predictions,
        metrics_by_horizon=metrics_by_horizon,
        metrics_by_horizon_site=metrics_by_site,
        baseline_comparison=baseline_comparison,
        baseline_comparison_by_site=baseline_comparison_by_site,
        model_card=model_card,
        folds=folds_frame,
    )


# ---------------------------------------------------------------------------
# Local/live evaluation entry point
# ---------------------------------------------------------------------------


def infer_freq_min(
    observations: pl.DataFrame,
    *,
    series_cols: Sequence[str] | None = None,
    time_col: str = "observed_at",
) -> int:
    """Infer the spacing of a tidy frame in minutes (minimum positive gap)."""
    if observations.is_empty() or time_col not in observations.columns:
        return DEFAULT_FREQ_MIN
    resolved = resolve_series_cols(observations) if "site_id" in observations.columns else ()
    if not resolved:
        return DEFAULT_FREQ_MIN
    work = _normalize_time_column(observations.select([*resolved, time_col]), time_col)
    work = work.drop_nulls(subset=[time_col]).sort([*resolved, time_col])
    if work.height < 2:
        return DEFAULT_FREQ_MIN
    diffs = (
        work.with_columns(
            (pl.col(time_col) - pl.col(time_col).shift(1).over(list(resolved)))
            .dt.total_seconds()
            .alias("_gap")
        )
        .filter(pl.col("_gap").is_not_null() & (pl.col("_gap") > 0))["_gap"]
        .to_list()
    )
    positive = [float(d) / 60.0 for d in diffs if d is not None and d > 0]
    if not positive:
        return DEFAULT_FREQ_MIN
    smallest = min(positive)
    rounded = round(smallest)
    return rounded if rounded >= 1 else DEFAULT_FREQ_MIN


def xroad_data_path(env: Mapping[str, str] | None = None) -> Path:
    source = os.environ if env is None else env
    return Path(source.get(DATA_PATH_ENV, DEFAULT_DATA_PATH))


def load_local_xroad_observations(path: Path | str) -> pl.DataFrame:
    """Read a local tidy xROAD Parquet (or CSV) file; does not fetch network."""
    source = Path(path)
    if source.suffix.lower() == ".csv":
        return pl.read_csv(source, try_parse_dates=True)
    return pl.read_parquet(source)


def _parse_horizons_env(raw: str) -> tuple[int, ...]:
    values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not values:
        raise ValueError("XROAD_HORIZONS_MIN must contain comma-separated integers")
    return tuple(values)


def run_live_evaluation(
    *,
    data_path: Path | str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run evaluation on local xROAD observations if present; never fabricates.

    Reads the local file at ``data_path`` or ``XROAD_DATA_PATH`` (default
    ``data/xroad/traffic_observations.parquet``). If the file does not exist, is
    empty, or has too little history, returns a clear ``blocked`` /
    ``insufficient_data`` status with no metrics. No network requests are made.
    """
    source_env = os.environ if env is None else env
    path = Path(data_path) if data_path is not None else xroad_data_path(source_env)
    ready = xroad_status()
    if not path.exists():
        reason = "blocked: no xROAD data/credentials"
        return {
            "status": "blocked",
            "reason": reason,
            "message": (
                f"{reason}: local xROAD data file not found at {path}. "
                "xROAD access is not configured in this environment "
                f"(missing terms acceptance: {ready['missing'] or 'none'}); "
                "complete terms acceptance and archive xROAD observations before running."
            ),
            "data_path": str(path),
            "xroad": ready,
        }
    try:
        observations = load_local_xroad_observations(path)
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        return {
            "status": "blocked",
            "reason": f"blocked: unreadable xROAD data file: {type(exc).__name__}: {exc}",
            "data_path": str(path),
            "xroad": ready,
        }
    if observations.is_empty():
        return {
            "status": "blocked",
            "reason": "blocked: xROAD data file is empty",
            "data_path": str(path),
            "xroad": ready,
        }
    required = {"site_id", "observed_at", "count"}
    missing = [c for c in sorted(required) if c not in observations.columns]
    if missing:
        return {
            "status": "blocked",
            "reason": f"blocked: xROAD data file missing required columns: {missing}",
            "data_path": str(path),
            "xroad": ready,
        }

    freq_raw = source_env.get(FREQ_ENV)
    try:
        freq = int(freq_raw) if freq_raw else infer_freq_min(observations)
    except ValueError:
        freq = DEFAULT_FREQ_MIN
    horizons_raw = source_env.get(HORIZONS_ENV)
    if horizons_raw:
        horizons = _parse_horizons_env(horizons_raw)
    else:
        aligned = tuple(h for h in DEFAULT_HORIZONS_MIN if h % freq == 0)
        horizons = aligned or (freq,)
    try:
        result = evaluate_traffic_forecast(observations, horizons_min=horizons, freq_min=freq)
    except TrafficDataError as exc:
        return {
            "status": "blocked",
            "reason": f"blocked: {exc}",
            "data_path": str(path),
            "xroad": ready,
        }
    summary = result.to_summary_dict()
    summary["data_path"] = str(path)
    summary["xroad"] = ready
    summary["inferred_or_configured_freq_min"] = freq
    if "is_synthetic" in observations.columns:
        summary["input_synthetic_flag"] = bool(observations["is_synthetic"].all())
    if result.status != "ok":
        summary["reason"] = (
            f"{result.status}: {result.reason} "
            "(not enough local xROAD history for rolling-origin evaluation)"
        )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI-friendly entry point: print JSON status; exit 1 when blocked."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate xROAD traffic forecasting on local observations "
            "(blocked without archived data; never fetches network)."
        )
    )
    parser.add_argument(
        "--data-path",
        default=None,
        help=f"local Parquet/CSV path (default: ${DATA_PATH_ENV} or {DEFAULT_DATA_PATH})",
    )
    args = parser.parse_args(argv)
    result = run_live_evaluation(data_path=args.data_path)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if result.get("status") in {"ok", "insufficient_data"} else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
