"""Offline tests for Layer A traffic volume forecasting.

All frames in this file are SYNTHETIC, generated deterministically in code for
tests only. They are labelled with ``is_synthetic=True`` where they are saved;
none of the numbers are real xROAD observations or model results.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from aichi_transit.models.forecast import forecast_metrics, rolling_origin_folds
from aichi_transit.models.forecast_traffic import (
    DATA_PATH_ENV,
    DEFAULT_DATA_PATH,
    DEFAULT_HORIZONS_MIN,
    TrafficDataError,
    TrafficModelConfig,
    aggregate_traffic,
    build_traffic_features,
    evaluate_traffic_forecast,
    infer_freq_min,
    main,
    predict_quantiles,
    run_live_evaluation,
    traffic_feature_names,
    xroad_data_path,
)

T0 = datetime(2026, 1, 5, 0, 0)  # Monday, synthetic timeline start
SMALL_MODEL = TrafficModelConfig(
    n_estimators=20,
    num_leaves=7,
    min_child_samples=5,
    min_train_rows=20,
)
TINY_MODEL = TrafficModelConfig(
    n_estimators=8,
    num_leaves=5,
    min_child_samples=3,
    min_train_rows=10,
)


def _synthetic_frame(
    *,
    days: float = 4.0,
    freq_min: int = 5,
    sites: tuple[str, ...] = ("S1",),
    directions: tuple[str, ...] = ("up",),
    start: datetime = T0,
    value_fn=None,
    label_synthetic: bool = True,
) -> pl.DataFrame:
    """Deterministic SYNTHETIC tidy traffic counts (not real observations)."""
    steps_per_day = 1440 // freq_min
    n_steps = round(days * steps_per_day)
    rows: list[dict[str, object]] = []
    for site in sites:
        for direction in directions:
            for i in range(n_steps):
                timestamp = start + timedelta(minutes=freq_min * i)
                if value_fn is not None:
                    value = value_fn(site, direction, i, freq_min)
                else:
                    phase = 2.0 * math.pi * (i % steps_per_day) / steps_per_day
                    base = (
                        30.0
                        + 18.0 * math.sin(phase)
                        + (5.0 if site == "S1" else 0.0)
                        + (3.0 if direction == "up" else 0.0)
                    )
                    value = max(0, round(base + 2.0 * math.cos(2.0 * phase)))
                rows.append(
                    {
                        "observed_at": timestamp,
                        "site_id": site,
                        "direction": direction,
                        "count": value,
                    }
                )
    frame = pl.DataFrame(rows).with_columns(
        pl.col("observed_at").cast(pl.Datetime("us")),
        pl.col("site_id").cast(pl.String),
        pl.col("direction").cast(pl.String),
    )
    if label_synthetic:
        frame = frame.with_columns(pl.lit(True).alias("is_synthetic"))
    return frame


def _empty_observations() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "observed_at": pl.Datetime("us"),
            "site_id": pl.String,
            "direction": pl.String,
            "count": pl.Float64,
        }
    )


# ---------------------------------------------------------------------------
# Feature builder: targets, lags, calendar, no leakage
# ---------------------------------------------------------------------------


def test_feature_columns_and_horizon_targets():
    frame = _synthetic_frame(
        days=1, freq_min=5, value_fn=lambda s, d, i, f: float(i), label_synthetic=True
    )
    numeric, categorical = traffic_feature_names(
        ("site_id", "direction"),
        roll_windows_min=(15, 60),
        passthrough_cols=("precip_mm",),
    )
    assert categorical == ["site_id", "direction"]
    for name in (
        "lag_now",
        "lag_prev_step",
        "lag_24h",
        "lag_168h",
        "slot_lag_1d",
        "slot_lag_7d",
        "roll_mean_15m",
        "roll_max_60m",
        "hour_sin",
        "hour_cos",
        "minute_sin",
        "minute_cos",
        "dow_sin",
        "dow_cos",
        "is_weekend",
        "precip_mm",
    ):
        assert name in numeric

    frame = frame.with_columns(pl.lit(0.25).alias("precip_mm"))
    features = build_traffic_features(
        frame,
        horizons_min=(15, 60),
        freq_min=5,
        roll_windows_min=(15, 60),
        passthrough_cols=("precip_mm",),
    )
    assert set(features["horizon_min"].unique().to_list()) == {15, 60}

    h15 = features.filter(pl.col("horizon_min") == 15).sort("issue_at")
    assert h15.height == 288
    row10 = h15.filter(pl.col("issue_at") == T0 + timedelta(minutes=50)).to_dicts()[0]
    assert row10["target_at"] == T0 + timedelta(minutes=65)
    assert row10["target"] == 13.0  # index 10 + 3 steps
    assert row10["lag_now"] == 10.0
    assert row10["lag_prev_step"] == 9.0
    # 15-minute trailing window ending at T=50min: indices 8,9,10.
    assert row10["roll_mean_15m"] == pytest.approx(9.0)
    assert row10["roll_max_15m"] == 10.0
    assert row10["roll_max_60m"] == 10.0  # 60m window truncated at series start
    assert row10["recent_window"] == pytest.approx(sum(range(11)) / 11.0)
    assert row10["lag_24h"] is None
    assert row10["slot_lag_1d"] is None
    assert row10["precip_mm"] == 0.25
    # Last rows have no future target.
    assert h15.tail(1)["target"].to_list() == [None]

    # Calendar features are computed from the target timestamp.
    midnight_target = h15.filter(pl.col("issue_at") == T0).to_dicts()[0]
    assert midnight_target["target_at"] == T0 + timedelta(minutes=15)
    expected_hour = 2.0 * math.pi * (15.0 / 60.0) / 24.0
    assert midnight_target["hour_sin"] == pytest.approx(math.sin(expected_hour))
    assert midnight_target["hour_cos"] == pytest.approx(math.cos(expected_hour))
    assert midnight_target["dow_sin"] == pytest.approx(0.0, abs=1e-12)
    assert midnight_target["dow_cos"] == pytest.approx(1.0)
    assert midnight_target["is_weekend"] == 0.0

    h60 = features.filter(pl.col("horizon_min") == 60).sort("issue_at")
    row10_60 = h60.filter(pl.col("issue_at") == T0 + timedelta(minutes=50)).to_dicts()[0]
    assert row10_60["target"] == 22.0
    assert row10_60["target_at"] == T0 + timedelta(minutes=110)


def test_long_lags_and_slot_lags_after_full_week():
    frame = _synthetic_frame(
        days=8, freq_min=5, value_fn=lambda s, d, i, f: float(i), label_synthetic=True
    )
    features = build_traffic_features(frame, horizons_min=(15,), freq_min=5)
    features = features.sort("issue_at")
    # Index 2016+10 has a full day and full week of history.
    i = 2016 + 10
    row = features.filter(pl.col("issue_at") == T0 + timedelta(minutes=5 * i)).to_dicts()[0]
    assert row["lag_now"] == float(i)
    assert row["lag_24h"] == float(i - 288)
    assert row["lag_168h"] == float(i - 2016)
    assert row["slot_lag_1d"] == float(i + 3 - 288)
    assert row["slot_lag_7d"] == float(i + 3 - 2016)
    assert row["seasonal_naive_week"] == float(i + 3 - 2016)
    assert row["seasonal_naive_day"] == float(i + 3 - 288)
    assert row["seasonal_naive"] == float(i + 3 - 2016)


def test_features_do_not_leak_future_counts_or_covariates():
    frame = _synthetic_frame(days=3, freq_min=5, sites=("S1",), directions=("up",))
    n = frame.height
    frame = frame.with_columns(
        [
            pl.Series("precip_mm", [float((i % 7) * 0.5) for i in range(n)]),
            pl.Series("temperature_c", [10.0 + (i % 24) * 0.25 for i in range(n)]),
            pl.Series("holiday_flag", [1.0 if (i // 288) == 1 else 0.0 for i in range(n)]),
        ]
    )
    passthrough = ("precip_mm", "temperature_c", "holiday_flag")
    cutoff = T0 + timedelta(hours=30)
    base = build_traffic_features(
        frame,
        horizons_min=(15, 60),
        freq_min=5,
        passthrough_cols=passthrough,
    )
    feature_cols = [
        c
        for c in base.columns
        if c not in {"site_id", "direction", "issue_at", "target_at", "horizon_min", "target"}
    ]

    # Mutate every observation strictly after the cutoff.
    mutated = frame.with_columns(
        [
            pl.when(pl.col("observed_at") > cutoff)
            .then(pl.col("count") + 500.0)
            .otherwise(pl.col("count"))
            .alias("count"),
            pl.when(pl.col("observed_at") > cutoff)
            .then(pl.col("precip_mm") + 99.0)
            .otherwise(pl.col("precip_mm"))
            .alias("precip_mm"),
            pl.when(pl.col("observed_at") > cutoff)
            .then(pl.col("holiday_flag") + 1.0)
            .otherwise(pl.col("holiday_flag"))
            .alias("holiday_flag"),
        ]
    )
    changed = build_traffic_features(
        mutated,
        horizons_min=(15, 60),
        freq_min=5,
        passthrough_cols=passthrough,
    )
    past_base = base.filter(pl.col("issue_at") <= cutoff).sort(
        ["horizon_min", "site_id", "direction", "issue_at"]
    )
    past_changed = changed.filter(pl.col("issue_at") <= cutoff).sort(
        ["horizon_min", "site_id", "direction", "issue_at"]
    )
    assert past_base.height == past_changed.height
    assert past_base.select(feature_cols).equals(past_changed.select(feature_cols))

    # Targets at or before the cutoff are unchanged; later targets do change.
    early_base = base.filter(pl.col("target_at") <= cutoff).sort(["horizon_min", "issue_at"])
    early_changed = changed.filter(pl.col("target_at") <= cutoff).sort(["horizon_min", "issue_at"])
    assert early_base["target"].equals(early_changed["target"])
    late = changed.filter(pl.col("target_at") > cutoff)
    late_original = base.filter(pl.col("target_at") > cutoff)
    assert late.height > 0
    assert not late["target"].equals(late_original["target"])

    # Appending future rows also leaves all features before the old end untouched.
    extra = _synthetic_frame(
        days=1,
        freq_min=5,
        start=T0 + timedelta(days=3),
        label_synthetic=True,
    ).with_columns(
        [
            pl.lit(0.0).alias("precip_mm"),
            pl.lit(10.0).alias("temperature_c"),
            pl.lit(0.0).alias("holiday_flag"),
        ]
    )
    appended = pl.concat([frame, extra], how="vertical")
    extended = build_traffic_features(
        appended,
        horizons_min=(15, 60),
        freq_min=5,
        passthrough_cols=passthrough,
    )
    past_extended = extended.filter(pl.col("issue_at") <= cutoff).sort(
        ["horizon_min", "site_id", "direction", "issue_at"]
    )
    assert past_base.select(feature_cols).equals(past_extended.select(feature_cols))


def test_passthrough_covariates_forward_fill_as_of_issue_time():
    frame = _synthetic_frame(
        days=10 / 288, freq_min=5, value_fn=lambda s, d, i, f: 10.0 + i, label_synthetic=True
    )
    assert frame.height == 10
    frame = frame.with_columns(
        pl.Series("precip_mm", [None, None, 1.5, None, None, None, 4.0, None, None, None])
    )
    features = build_traffic_features(
        frame, horizons_min=(15,), freq_min=5, passthrough_cols=("precip_mm",)
    ).sort("issue_at")
    values = features["precip_mm"].to_list()
    # Row 0, 1 unknown; row 2 observes 1.5 and carries forward through row 5;
    # row 6 observes 4.0 and carries forward afterward.
    assert values[:6] == [None, None, 1.5, 1.5, 1.5, 1.5]
    assert values[6:] == [4.0] * 4


# ---------------------------------------------------------------------------
# Baselines and resampling
# ---------------------------------------------------------------------------


def test_baseline_fallbacks_for_short_history_and_missing_counts():
    values = [1.0, 2.0, 3.0, 4.0, 5.0, None, 7.0, 8.0]
    short = pl.DataFrame(
        {
            "observed_at": [T0 + timedelta(minutes=5 * i) for i in range(len(values))],
            "site_id": ["S1"] * len(values),
            "direction": ["up"] * len(values),
            "count": values,
        }
    )
    short = short.with_columns(pl.col("observed_at").cast(pl.Datetime("us")))
    features = build_traffic_features(short, horizons_min=(15,), freq_min=5).sort("issue_at")
    assert features["seasonal_naive_week"].to_list() == [None] * len(values)
    assert features["seasonal_naive_day"].to_list() == [None] * len(values)
    # LOCF persistence carries 5.0 across the missing observation at index 5.
    assert features["persistence"].to_list() == [1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 7.0, 8.0]
    assert features["seasonal_naive"].to_list() == features["persistence"].to_list()
    # Recent-window baseline is the trailing 60-minute mean at issue time.
    assert features["recent_window"].to_list()[3] == pytest.approx((1 + 2 + 3 + 4) / 4)
    # The target at issue index 4 (T+15m = index 7) is 8.0; at index 5 target is missing.
    assert features.filter(pl.col("issue_at") == T0 + timedelta(minutes=20))[
        "target"
    ].to_list() == [8.0]
    assert features.filter(pl.col("issue_at") == T0 + timedelta(minutes=25))[
        "target"
    ].to_list() == [None]

    two_days = _synthetic_frame(
        days=2, freq_min=5, value_fn=lambda s, d, i, f: float(i), label_synthetic=True
    )
    f2 = build_traffic_features(two_days, horizons_min=(15,), freq_min=5).sort("issue_at")
    day2_row = f2.filter(pl.col("issue_at") == T0 + timedelta(days=1) + timedelta(minutes=50))
    row = day2_row.to_dicts()[0]
    assert row["seasonal_naive_week"] is None
    assert row["seasonal_naive_day"] == float(288 + 10 + 3 - 288)
    assert row["seasonal_naive"] == row["seasonal_naive_day"]

    eight_days = _synthetic_frame(
        days=8, freq_min=5, value_fn=lambda s, d, i, f: float(i), label_synthetic=True
    )
    f8 = build_traffic_features(eight_days, horizons_min=(15,), freq_min=5).sort("issue_at")
    day3 = f8.filter(pl.col("issue_at") == T0 + timedelta(days=2, minutes=50)).to_dicts()[0]
    assert day3["seasonal_naive_week"] is None
    assert day3["seasonal_naive"] == day3["seasonal_naive_day"]
    day7 = f8.filter(pl.col("issue_at") == T0 + timedelta(days=7, minutes=50)).to_dicts()[0]
    assert day7["seasonal_naive_week"] is not None
    assert day7["seasonal_naive"] == day7["seasonal_naive_week"]


def test_aggregate_traffic_resampling_and_direction_totals():
    rows = []
    for i in range(12):
        rows.append(
            {
                "observed_at": T0 + timedelta(minutes=5 * i),
                "site_id": "S1",
                "direction": "up",
                "count": float(i + 1),
            }
        )
    frame = pl.DataFrame(rows).with_columns(pl.col("observed_at").cast(pl.Datetime("us")))
    agg = aggregate_traffic(frame, target_minutes=15, source_freq_min=5, agg="sum")
    assert agg.columns == ["site_id", "direction", "observed_at", "count", "n_obs"]
    assert agg["count"].to_list() == [6.0, 15.0, 24.0, 33.0]
    assert agg["n_obs"].to_list() == [3, 3, 3, 3]
    assert agg["observed_at"].to_list() == [
        T0,
        T0 + timedelta(minutes=15),
        T0 + timedelta(minutes=30),
        T0 + timedelta(minutes=45),
    ]

    mean_agg = aggregate_traffic(frame, target_minutes=15, agg="mean")
    assert mean_agg["count"].to_list() == [2.0, 5.0, 8.0, 11.0]

    missing_row = frame.filter(pl.col("observed_at") != T0 + timedelta(minutes=5))
    complete = aggregate_traffic(missing_row, target_minutes=15, complete_only=True)
    assert complete.height == 3
    assert complete.filter(pl.col("observed_at") == T0).is_empty()
    partial = aggregate_traffic(missing_row, target_minutes=15, complete_only=False)
    assert partial.height == 4
    first_bin = partial.filter(pl.col("observed_at") == T0).to_dicts()[0]
    assert first_bin["count"] == 4.0  # 1 + 3
    assert first_bin["n_obs"] == 2

    hourly = aggregate_traffic(frame, target_minutes=60, source_freq_min=5)
    assert hourly.height == 1 and hourly["count"].to_list() == [sum(range(1, 13))]
    assert hourly["n_obs"].to_list() == [12]

    hourly_frame = aggregate_traffic(
        frame,
        target_minutes=5,
        source_freq_min=5,
        agg="sum",
    )
    assert hourly_frame.height == 12  # 1:1 bin keeps all rows

    # Direction totals: no time binning, sum rows sharing (site_id, observed_at).
    two_dir = _synthetic_frame(
        days=0.05, freq_min=5, sites=("S1",), directions=("up", "down"), label_synthetic=True
    )
    totals = aggregate_traffic(two_dir, target_minutes=None, agg="sum", series_cols=("site_id",))
    assert totals.height == two_dir.height // 2
    assert set(totals["n_obs"].to_list()) == {2}
    up = two_dir.filter(pl.col("direction") == "up").sort("observed_at")["count"].to_list()
    down = two_dir.filter(pl.col("direction") == "down").sort("observed_at")["count"].to_list()
    assert totals["count"].to_list() == [float(a + b) for a, b in zip(up, down, strict=True)]

    with pytest.raises(TrafficDataError, match="multiple"):
        aggregate_traffic(frame, target_minutes=7, source_freq_min=5)
    with pytest.raises(TrafficDataError, match="agg"):
        aggregate_traffic(frame, agg="median")


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------


def test_evaluate_rolling_origin_integration_metrics_and_schema():
    frame = _synthetic_frame(
        days=5, freq_min=5, sites=("S1", "S2"), directions=("up", "down"), label_synthetic=True
    )
    result = evaluate_traffic_forecast(
        frame,
        horizons_min=(15, 60),
        freq_min=5,
        model_config=SMALL_MODEL,
        n_folds=2,
        test_hours=24.0,
        step_hours=24.0,
        min_train_hours=48.0,
    )
    assert result.status == "ok"
    assert result.reason == ""
    assert result.horizons_min == (15, 60)
    assert result.series_cols == ("site_id", "direction")

    preds = result.predictions
    assert preds.columns == [
        "site_id",
        "direction",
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
    assert preds.height > 0
    assert set(preds["horizon_min"].unique().to_list()) == {15, 60}
    assert preds["y_pred"].null_count() == 0
    assert preds["y_pred"].min() >= 0.0  # clipped at zero
    assert preds["y_true"].null_count() == 0
    assert preds["issue_at"].dtype == pl.Datetime("us")

    # Shared rolling-origin folds are used on target_at and match the fold table.
    features = build_traffic_features(frame, horizons_min=(15, 60), freq_min=5)
    for horizon in (15, 60):
        expected_folds = rolling_origin_folds(
            features.filter(pl.col("horizon_min") == horizon)["target_at"],
            n_folds=2,
            test_hours=24.0,
            step_hours=24.0,
            min_train_hours=48.0,
        )
        fold_rows = result.folds.filter(pl.col("horizon_min") == horizon).sort("fold_id")
        assert fold_rows.height == len(expected_folds) == 2
        for expected, row in zip(expected_folds, fold_rows.to_dicts(), strict=True):
            assert row["fold_id"] == expected.fold_id
            assert row["test_start"] == expected.test_start
            assert row["test_end"] == expected.test_end
            assert row["used"] is True
            window = preds.filter(
                (pl.col("horizon_min") == horizon) & (pl.col("fold_id") == expected.fold_id)
            )
            assert window.height > 0
            assert (
                window.filter(
                    (pl.col("target_at") < expected.test_start)
                    | (pl.col("target_at") >= expected.test_end)
                ).height
                == 0
            )
            # Every training target is strictly before test_start.
            train_rows = features.filter(
                (pl.col("horizon_min") == horizon)
                & (pl.col("target_at") < expected.test_start)
                & pl.col("target").is_not_null()
            )
            assert train_rows.height == row["n_train"]

    # Metrics match the shared forecast_metrics function per horizon.
    assert len(result.metrics_by_horizon) == 2
    for metrics in result.metrics_by_horizon:
        horizon = metrics["horizon_min"]
        subset = preds.filter(pl.col("horizon_min") == horizon)
        expected = forecast_metrics(subset["y_true"], subset["y_pred"], subset["y_naive"])
        for key in ("n", "mae", "rmse", "wape", "smape", "mase"):
            assert (
                metrics[key] == pytest.approx(expected[key])
                if expected[key] is not None
                else metrics[key] is None
            )
        assert metrics["n"] > 0

    assert len(result.baseline_comparison) == 2
    for row, metrics in zip(result.baseline_comparison, result.metrics_by_horizon, strict=True):
        assert row["horizon_min"] == metrics["horizon_min"]
        assert row["model_mae"] == pytest.approx(metrics["mae"])
        assert row["seasonal_naive_mae"] is not None
        assert row["persistence_mae"] is not None
        assert row["recent_window_mae"] is not None
        assert row["mae_improvement_vs_recent_window"] is not None
        if row["seasonal_naive_mae"]:
            expected_imp = (row["seasonal_naive_mae"] - row["model_mae"]) / row[
                "seasonal_naive_mae"
            ]
            assert row["mae_improvement_vs_seasonal_naive"] == pytest.approx(expected_imp)

    # Per-site metrics include both sites and directions for each horizon.
    assert len(result.metrics_by_horizon_site) == 2 * 2 * 2
    assert {(r["site_id"], r["direction"]) for r in result.metrics_by_horizon_site} == {
        ("S1", "up"),
        ("S1", "down"),
        ("S2", "up"),
        ("S2", "down"),
    }
    assert len(result.baseline_comparison_by_site) == 8
    for row in result.metrics_by_horizon_site:
        assert {"n", "mae", "rmse", "wape", "smape", "mase"} <= set(row)

    card = result.model_card
    assert card["status"] == "ok"
    assert card["model_type"] == "LightGBM.LGBMRegressor"
    assert card["objective"] == SMALL_MODEL.objective
    assert card["freq_min"] == 5
    assert card["horizons_min"] == [15, 60]
    assert card["n_predictions"] == preds.height
    assert "feature_columns_numeric" in card and "feature_columns_categorical" in card
    assert "rolling_origin_folds" in card["backtest"]["method"]
    assert "training_rows_by_horizon" in card
    assert set(card["training_rows_by_horizon"]) == {"15", "60"}


def test_evaluate_handles_unseen_categories_and_nan_passthrough_columns():
    base = _synthetic_frame(days=4, freq_min=5, sites=("S1",), directions=("up",))
    # Site "NEW" only exists on the last day, so the newest fold sees an unseen category.
    new_day = _synthetic_frame(
        days=1,
        freq_min=5,
        sites=("NEW",),
        directions=("up",),
        start=T0 + timedelta(days=3),
        label_synthetic=True,
    )
    frame = pl.concat([base, new_day], how="vertical")
    n = frame.height
    frame = frame.with_columns(
        [
            pl.Series(
                "precip_mm",
                [None if i % 7 == 0 else float(i % 5) * 0.25 for i in range(n)],
            ),
            pl.Series("temperature_c", [None if i % 11 == 0 else 12.0 for i in range(n)]),
            pl.Series("holiday_flag", [1.0 if i % 13 == 0 else 0.0 for i in range(n)]),
        ]
    )
    passthrough = ("precip_mm", "temperature_c", "holiday_flag")
    result = evaluate_traffic_forecast(
        frame,
        horizons_min=(15,),
        freq_min=5,
        series_cols=("site_id",),
        passthrough_cols=passthrough,
        model_config=SMALL_MODEL,
        n_folds=1,
        test_hours=24.0,
        step_hours=24.0,
        min_train_hours=48.0,
    )
    assert result.status == "ok"
    assert "NEW" in result.predictions["site_id"].unique().to_list()
    assert result.predictions["y_pred"].null_count() == 0
    new_rows = result.predictions.filter(pl.col("site_id") == "NEW")
    assert new_rows.height > 0
    assert all(value >= 0.0 for value in new_rows["y_pred"].to_list())
    assert set(passthrough) <= set(result.model_card["feature_columns_numeric"])
    assert result.model_card["passthrough_columns"] == list(passthrough)

    # Timestamped features contain NaN (from null covariates) but evaluate cleanly.
    feature_frame = build_traffic_features(
        frame,
        horizons_min=(15,),
        freq_min=5,
        series_cols=("site_id",),
        passthrough_cols=passthrough,
    )
    assert "precip_mm" in feature_frame.columns
    for row in result.metrics_by_horizon:
        assert row["n"] == result.predictions.height


def test_evaluate_insufficient_and_invalid_data():
    empty = _empty_observations()
    result = evaluate_traffic_forecast(empty)
    assert result.status == "insufficient_data"
    assert "empty" in result.reason
    assert result.predictions.is_empty()
    assert result.predictions.columns == [
        "site_id",
        "direction",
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
    assert result.metrics_by_horizon == []
    assert result.metrics_by_horizon_site == []
    assert result.baseline_comparison == []
    assert result.folds.is_empty()
    assert result.model_card["status"] == "insufficient_data"
    assert result.to_summary_dict()["n_predictions"] == 0

    tiny = _synthetic_frame(days=0.1, freq_min=5, label_synthetic=True)
    tiny_result = evaluate_traffic_forecast(tiny, model_config=SMALL_MODEL, min_train_hours=6.0)
    assert tiny_result.status in {"ok", "insufficient_data"}
    if tiny_result.status == "insufficient_data":
        assert tiny_result.predictions.is_empty()
        assert tiny_result.metrics_by_horizon == []
        assert tiny_result.model_card["status"] == "insufficient_data"

    # Not enough history for any fold -> insufficient_data, never fabricated metrics.
    one_day = _synthetic_frame(days=0.5, freq_min=5, label_synthetic=True)
    short_result = evaluate_traffic_forecast(
        one_day, model_config=TINY_MODEL, n_folds=2, test_hours=24.0, min_train_hours=24.0
    )
    assert short_result.status == "insufficient_data"
    assert short_result.metrics_by_horizon == []
    assert short_result.model_card["status"] == "insufficient_data"

    missing_col = pl.DataFrame({"site_id": ["S1"], "observed_at": [T0]})
    with pytest.raises(TrafficDataError, match="missing required columns"):
        evaluate_traffic_forecast(missing_col)

    frame = _synthetic_frame(days=2, freq_min=5, label_synthetic=True)
    with pytest.raises(TrafficDataError, match="multiple of freq_min"):
        evaluate_traffic_forecast(frame, horizons_min=(15,), freq_min=60)
    with pytest.raises(TrafficDataError, match="<= 1440"):
        evaluate_traffic_forecast(frame, horizons_min=(1500,), freq_min=60)
    with pytest.raises(TrafficDataError, match="freq_min"):
        evaluate_traffic_forecast(frame, freq_min=7)


def test_hourly_grid_and_feature_frequency_inference():
    hourly = _synthetic_frame(days=10, freq_min=60, label_synthetic=True)
    assert infer_freq_min(hourly) == 60
    assert infer_freq_min(_synthetic_frame(days=1, freq_min=5)) == 5
    assert infer_freq_min(_empty_observations()) == 5

    features = build_traffic_features(hourly, horizons_min=(60,), freq_min=60).sort("issue_at")
    row = features.filter(pl.col("issue_at") == T0 + timedelta(hours=5)).to_dicts()[0]
    assert row["target_at"] == T0 + timedelta(hours=6)
    assert row["horizon_min"] == 60
    assert row["lag_24h"] is not None or features.height > 24
    # At hour 5 there is no previous day yet; at hour 30 there is.
    assert row["lag_24h"] is None
    day2 = features.filter(pl.col("issue_at") == T0 + timedelta(hours=30)).to_dicts()[0]
    assert day2["lag_24h"] is not None

    result = evaluate_traffic_forecast(
        hourly,
        horizons_min=(60,),
        freq_min=60,
        model_config=TINY_MODEL,
        n_folds=1,
        test_hours=24.0,
        step_hours=24.0,
        min_train_hours=48.0,
    )
    assert result.status == "ok"
    assert result.metrics_by_horizon[0]["horizon_min"] == 60
    assert result.model_card["freq_min"] == 60

    # 5-minute data resampled to 15-minute sums can be evaluated on 15/30/60 horizons.
    five_min = _synthetic_frame(days=4, freq_min=5, label_synthetic=True)
    resampled = aggregate_traffic(five_min, target_minutes=15, source_freq_min=5, agg="sum")
    assert infer_freq_min(resampled) == 15
    res_result = evaluate_traffic_forecast(
        resampled,
        horizons_min=(15, 30),
        freq_min=15,
        model_config=TINY_MODEL,
        n_folds=1,
        test_hours=24.0,
        step_hours=24.0,
        min_train_hours=48.0,
    )
    assert res_result.status == "ok"
    assert set(res_result.predictions["horizon_min"].unique().to_list()) == {15, 30}


def test_predict_quantiles_optional():
    frame = _synthetic_frame(days=3, freq_min=5, label_synthetic=True)
    features = build_traffic_features(frame, horizons_min=(15,), freq_min=5).sort("target_at")
    cutoff = T0 + timedelta(days=2)
    train = features.filter((pl.col("target_at") < cutoff) & pl.col("target").is_not_null())
    test = features.filter(pl.col("target_at") >= cutoff)
    out = predict_quantiles(
        train,
        test,
        series_cols=("site_id", "direction"),
        config=TINY_MODEL,
    )
    assert out.columns == ["site_id", "direction", "issue_at", "target_at", "q10", "q50", "q90"]
    assert out.height == test.height
    for col in ("q10", "q50", "q90"):
        assert out[col].null_count() == 0
        assert out[col].is_finite().all()

    empty_train = train.clear()
    no_data = predict_quantiles(
        empty_train, test, series_cols=("site_id", "direction"), config=TINY_MODEL
    )
    assert no_data["q50"].null_count() == test.height


# ---------------------------------------------------------------------------
# Live/local entry point
# ---------------------------------------------------------------------------


def test_run_live_evaluation_blocked_without_data_or_credentials(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("XROAD_TERMS_ACCEPTED", raising=False)
    monkeypatch.delenv(DATA_PATH_ENV, raising=False)
    monkeypatch.delenv("XROAD_HORIZONS_MIN", raising=False)
    monkeypatch.delenv("XROAD_FREQ_MIN", raising=False)
    missing = tmp_path / "missing_xroad.parquet"
    result = run_live_evaluation(data_path=missing)
    assert result["status"] == "blocked"
    assert "blocked: no xROAD data/credentials" in result["reason"]
    assert "blocked: no xROAD data/credentials" in result["message"]
    assert "metrics_by_horizon" not in result
    assert result["xroad"]["ready"] is False
    assert result["xroad"]["missing"] == ["XROAD_TERMS_ACCEPTED"]
    assert result["data_path"] == str(missing)

    # Even with terms accepted locally, a missing data file is still blocked.
    monkeypatch.setenv("XROAD_TERMS_ACCEPTED", "true")
    result2 = run_live_evaluation(data_path=missing)
    assert result2["status"] == "blocked"
    assert result2["xroad"]["ready"] is True
    assert "metrics_by_horizon" not in result2

    monkeypatch.delenv("XROAD_TERMS_ACCEPTED", raising=False)
    assert xroad_data_path(env={}) == Path(DEFAULT_DATA_PATH)
    assert xroad_data_path(env={DATA_PATH_ENV: "/tmp/custom.parquet"}) == Path(
        "/tmp/custom.parquet"
    )
    assert DEFAULT_HORIZONS_MIN == (15, 30, 60)

    exit_code = main(["--data-path", str(missing)])
    captured = capsys.readouterr().out
    printed = json.loads(captured)
    assert exit_code == 1
    assert printed["status"] == "blocked"
    assert "blocked: no xROAD data/credentials" in captured
    assert "metrics_by_horizon" not in printed


def test_run_live_evaluation_reads_local_synthetic_file_only(tmp_path, monkeypatch, capsys):
    frame = _synthetic_frame(days=5, freq_min=5, label_synthetic=True)
    path = tmp_path / "xroad_synthetic.parquet"
    frame.write_parquet(path)
    monkeypatch.delenv("XROAD_TERMS_ACCEPTED", raising=False)
    monkeypatch.setenv(DATA_PATH_ENV, str(path))
    monkeypatch.setenv("XROAD_HORIZONS_MIN", "60")
    monkeypatch.setenv("XROAD_FREQ_MIN", "5")

    summary = run_live_evaluation()
    assert summary["status"] == "ok"
    assert summary["data_path"] == str(path)
    assert summary["input_synthetic_flag"] is True
    assert summary["xroad"]["ready"] is False  # local archive read without live access
    assert summary["inferred_or_configured_freq_min"] == 5
    assert summary["horizons_min"] == [60]
    assert len(summary["metrics_by_horizon"]) == 1
    assert summary["metrics_by_horizon"][0]["horizon_min"] == 60
    assert summary["metrics_by_horizon"][0]["n"] > 0
    assert len(summary["baseline_comparison"]) == 1
    assert summary["n_predictions"] > 0
    assert "predictions" not in summary  # summary only exposes metrics/card

    exit_code = main(["--data-path", str(path)])
    printed = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert printed["status"] == "ok"
    assert printed["input_synthetic_flag"] is True

    # Corrupt file is reported as blocked, never as fabricated metrics.
    corrupt = tmp_path / "corrupt.parquet"
    corrupt.write_bytes(b"not a parquet file")
    bad = run_live_evaluation(data_path=corrupt)
    assert bad["status"] == "blocked"
    assert "unreadable xROAD data file" in bad["reason"]
    assert "metrics_by_horizon" not in bad

    # Empty parquet is blocked.
    empty_path = tmp_path / "empty.parquet"
    _empty_observations().write_parquet(empty_path)
    empty = run_live_evaluation(data_path=empty_path)
    assert empty["status"] == "blocked"
    assert "empty" in empty["reason"]
