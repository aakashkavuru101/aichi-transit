"""Offline tests for the shared forecasting framework core (folds + metrics)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from aichi_transit.models.forecast import (
    Fold,
    forecast_metrics,
    metrics_by_group,
    rolling_origin_folds,
)

METRIC_KEYS = {"n", "mae", "rmse", "wape", "smape", "mase"}


def _hourly_times(start: datetime, count: int) -> list[datetime]:
    return [start + timedelta(hours=i) for i in range(count)]


def test_rolling_origin_folds_hourly_boundaries_and_order():
    start = datetime(2026, 1, 1, 0)
    times = _hourly_times(start, 24 * 7)  # last timestamp: 2026-01-07 23:00
    folds = rolling_origin_folds(times, n_folds=3, test_hours=24, step_hours=24, min_train_hours=24)
    expected_windows = [
        (datetime(2026, 1, 4, 23), datetime(2026, 1, 5, 23)),
        (datetime(2026, 1, 5, 23), datetime(2026, 1, 6, 23)),
        (datetime(2026, 1, 6, 23), datetime(2026, 1, 7, 23)),
    ]
    assert len(folds) == 3
    assert [fold.fold_id for fold in folds] == [0, 1, 2]
    t_max = times[-1]
    for fold, (test_start, test_end) in zip(folds, expected_windows, strict=True):
        assert fold == Fold(
            fold_id=fold.fold_id,
            train_start=start,
            train_end=test_start,
            test_start=test_start,
            test_end=test_end,
        )
        assert fold.train_end == fold.test_start
        assert fold.train_start == start
    # Adjacent daily windows: oldest -> newest, no overlap, no gap.
    assert folds[0].test_end == folds[1].test_start
    assert folds[1].test_end == folds[2].test_start
    assert folds[-1].test_end == t_max

    for fold in folds:
        train = [t for t in times if t < fold.test_start]
        test = [t for t in times if fold.test_start <= t < fold.test_end]
        assert len(train) == int((fold.test_start - start).total_seconds() // 3600)
        assert len(test) == 24
        assert fold.train_start not in test
        # The right boundary is excluded from this fold's test rows.
        assert fold.test_end not in test
        # All test timestamps precede or equal t_max; train strictly precedes test.
        assert max(train) < min(test)
        assert max(test) < fold.test_end


def test_rolling_origin_folds_deduplicates_and_sorts_times():
    start = datetime(2026, 1, 1, 0)
    times = _hourly_times(start, 24 * 5)
    expected = rolling_origin_folds(
        times, n_folds=2, test_hours=24, step_hours=24, min_train_hours=24
    )
    shuffled_with_duplicates = list(reversed(times)) + times[:10] + [times[-1]]
    got = rolling_origin_folds(
        shuffled_with_duplicates, n_folds=2, test_hours=24, step_hours=24, min_train_hours=24
    )
    assert got == expected
    assert got[-1].test_end == max(times)


def test_rolling_origin_folds_step_semantics_overlap_and_gap():
    start = datetime(2026, 1, 1, 0)
    times = _hourly_times(start, 24 * 6)
    t_max = times[-1]

    # step < test_hours: consecutive test windows overlap by 12 hours.
    overlapping = rolling_origin_folds(
        times, n_folds=3, test_hours=24, step_hours=12, min_train_hours=24
    )
    assert len(overlapping) == 3
    for fold in overlapping:
        lag = 2 - fold.fold_id
        assert fold.test_end == t_max - timedelta(hours=12 * lag)
        assert fold.test_start == fold.test_end - timedelta(hours=24)
        assert fold.train_end == fold.test_start
    overlap = overlapping[0].test_end - overlapping[1].test_start
    assert overlap == timedelta(hours=12)

    # step > test_hours: consecutive test windows leave a 12-hour gap.
    gapped = rolling_origin_folds(
        times, n_folds=2, test_hours=12, step_hours=24, min_train_hours=24
    )
    assert len(gapped) == 2
    assert gapped[1].test_start - gapped[0].test_end == timedelta(hours=12)


def test_rolling_origin_folds_enforces_min_train_hours():
    start = datetime(2026, 1, 1, 0)
    # Span is 72h: first timestamp 2026-01-01 00:00, last 2026-01-04 00:00.
    times = _hourly_times(start, 73)
    folds = rolling_origin_folds(times, n_folds=5, test_hours=24, step_hours=24, min_train_hours=24)
    # Candidate windows (newest first): [Jan3, Jan4) has a 48h train span and
    # [Jan2, Jan3) has exactly 24h (>= min); [Jan1, Jan2) has 0h and is dropped.
    # No folds are invented before the earliest timestamp.
    assert len(folds) == 2
    assert [fold.fold_id for fold in folds] == [0, 1]
    assert folds[0].test_start == datetime(2026, 1, 2, 0)
    assert folds[0].test_end == datetime(2026, 1, 3, 0)
    assert folds[1].test_start == datetime(2026, 1, 3, 0)
    assert folds[1].test_end == datetime(2026, 1, 4, 0)
    assert folds[0].train_start == start
    assert folds[0].train_end == folds[0].test_start

    stricter = rolling_origin_folds(
        times, n_folds=3, test_hours=24, step_hours=24, min_train_hours=25
    )
    assert len(stricter) == 1
    assert stricter[0].fold_id == 0
    assert stricter[0].test_start == datetime(2026, 1, 3, 0)
    assert stricter[0].test_end == datetime(2026, 1, 4, 0)

    # Span 30h: newest test starts 6h after min_time, below the 24h minimum.
    short = _hourly_times(start, 31)
    assert (
        rolling_origin_folds(short, n_folds=3, test_hours=24, step_hours=24, min_train_hours=24)
        == []
    )
    # Single timestamp has no training history.
    assert rolling_origin_folds([start]) == []


def test_rolling_origin_folds_n_folds_one_returns_newest():
    start = datetime(2026, 1, 1, 0)
    times = _hourly_times(start, 24 * 4)
    folds = rolling_origin_folds(times, n_folds=1)
    assert len(folds) == 1
    assert folds[0].fold_id == 0
    assert folds[0].train_start == start
    assert folds[0].test_start == times[-1] - timedelta(hours=24)
    assert folds[0].test_end == times[-1]


def test_rolling_origin_folds_timezone_aware_and_polars_series():
    tz = timezone(timedelta(hours=9))
    start_naive = datetime(2026, 1, 1, 0)
    start_aware = datetime(2026, 1, 1, 0, tzinfo=tz)
    naive_times = _hourly_times(start_naive, 24 * 5)
    aware_times = _hourly_times(start_aware, 24 * 5)

    naive_folds = rolling_origin_folds(naive_times, n_folds=2)
    aware_folds = rolling_origin_folds(aware_times, n_folds=2)
    assert len(naive_folds) == len(aware_folds) == 2
    for naive_fold, aware_fold in zip(naive_folds, aware_folds, strict=True):
        assert aware_fold.fold_id == naive_fold.fold_id
        for field in ("train_start", "train_end", "test_start", "test_end"):
            naive_val = getattr(naive_fold, field)
            aware_val = getattr(aware_fold, field)
            assert aware_val.tzinfo == tz
            assert aware_val.replace(tzinfo=None) == naive_val

    series = pl.Series("ts", naive_times)
    assert rolling_origin_folds(series, n_folds=2) == naive_folds
    assert rolling_origin_folds((t for t in naive_times), n_folds=2) == naive_folds
    series_with_nulls = pl.Series("ts", naive_times + [None])
    assert rolling_origin_folds(series_with_nulls, n_folds=2) == naive_folds
    assert rolling_origin_folds(pl.Series("ts", aware_times), n_folds=2) == aware_folds

    with pytest.raises(ValueError, match="mix"):
        rolling_origin_folds([start_naive, start_aware])


def test_rolling_origin_folds_validation_and_empty():
    start = datetime(2026, 1, 1, 0)
    times = _hourly_times(start, 24 * 5)

    assert rolling_origin_folds([]) == []
    assert rolling_origin_folds(pl.Series("ts", [], dtype=pl.Datetime)) == []

    for bad_n in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            rolling_origin_folds(times, n_folds=bad_n)
    for bad_hours in (0, -24, float("nan"), float("inf"), -0.5):
        with pytest.raises(ValueError):
            rolling_origin_folds(times, test_hours=bad_hours)
        with pytest.raises(ValueError):
            rolling_origin_folds(times, step_hours=bad_hours)
        with pytest.raises(ValueError):
            rolling_origin_folds(times, min_train_hours=bad_hours)

    with pytest.raises(TypeError):
        rolling_origin_folds([start, "2026-01-01"])
    with pytest.raises(TypeError):
        rolling_origin_folds([start, start.date()])
    with pytest.raises(TypeError):
        rolling_origin_folds(times, test_hours="24")


def test_forecast_metrics_known_numeric_example():
    y_true = [10.0, 20.0, 30.0, 40.0]
    y_pred = [12.0, 18.0, 33.0, 36.0]
    y_naive = [8.0, 22.0, 31.0, 45.0]

    result = forecast_metrics(y_true, y_pred, y_naive)
    assert set(result) == METRIC_KEYS
    assert result["n"] == 4
    assert result["mae"] == pytest.approx(11 / 4)
    assert result["rmse"] == pytest.approx((33 / 4) ** 0.5)
    assert result["wape"] == pytest.approx(11 / 100)
    assert result["smape"] == pytest.approx(100 * (4 / 22 + 4 / 38 + 6 / 63 + 8 / 76) / 4)
    assert result["mase"] == pytest.approx((11 / 4) / (10 / 4))


def test_forecast_metrics_polars_series_and_percent_scale():
    expected = forecast_metrics([10.0, 20.0], [12.0, 18.0])
    got = forecast_metrics(
        pl.Series("y_true", [10.0, 20.0]),
        pl.Series("y_pred", [12.0, 18.0]),
    )
    assert got == expected
    assert got["n"] == 2
    assert got["mae"] == pytest.approx(2.0)
    assert got["rmse"] == pytest.approx(2.0)
    assert got["wape"] == pytest.approx(2 / 15)
    assert got["smape"] == pytest.approx(100 * (4 / 22 + 4 / 38) / 2)
    assert got["smape"] == pytest.approx(14.354066985645933)
    assert got["mase"] is None

    from_int_series = forecast_metrics(pl.Series([10, 20]), pl.Series([12, 18]))
    assert from_int_series == expected


def test_forecast_metrics_filters_null_and_non_finite_rows():
    y_true = [10.0, None, 20.0, 30.0, float("nan"), 40.0, 50.0, 60.0]
    y_pred = [12.0, 5.0, 18.0, None, 5.0, float("inf"), 52.0, 61.0]
    y_naive = [8.0, 1.0, 22.0, 31.0, 3.0, 45.0, float("nan"), 45.0]

    result = forecast_metrics(y_true, y_pred, y_naive)
    assert result["n"] == 3
    assert result["mae"] == pytest.approx(5 / 3)
    assert result["rmse"] == pytest.approx((9 / 3) ** 0.5)
    assert result["wape"] == pytest.approx(5 / 90)
    assert result["smape"] == pytest.approx(100 * (4 / 22 + 4 / 38 + 2 / 121) / 3)
    assert result["mase"] == pytest.approx((5 / 3) / (19 / 3))

    # Without y_naive, the row with invalid y_naive becomes eligible.
    without_naive = forecast_metrics(y_true, y_pred)
    assert without_naive["n"] == 4
    assert without_naive["mae"] == pytest.approx(7 / 4)
    assert without_naive["mase"] is None

    polars_result = forecast_metrics(
        pl.Series("y_true", y_true, dtype=pl.Float64),
        pl.Series("y_pred", y_pred, dtype=pl.Float64),
        pl.Series("y_naive", y_naive, dtype=pl.Float64),
    )
    assert polars_result == result


def test_forecast_metrics_zero_and_negative_actuals():
    # Both-zero pair contributes 0 to sMAPE; other pairs use absolute values.
    result = forecast_metrics(
        y_true=[-10.0, 0.0, 10.0],
        y_pred=[-8.0, 0.0, 12.0],
        y_naive=[-12.0, 0.0, 8.0],
    )
    assert result["n"] == 3
    assert result["mae"] == pytest.approx(4 / 3)
    assert result["rmse"] == pytest.approx((8 / 3) ** 0.5)
    assert result["wape"] == pytest.approx(4 / 20)
    assert result["smape"] == pytest.approx(100 * (2 / 9 + 0.0 + 2 / 11) / 3)
    assert result["mase"] == pytest.approx(1.0)

    # Zero actual sum => WAPE undefined; zero naive scale => MASE undefined.
    zero_actual = forecast_metrics([0.0, 0.0], [1.0, -1.0], [0.0, 0.0])
    assert zero_actual["n"] == 2
    assert zero_actual["mae"] == pytest.approx(1.0)
    assert zero_actual["rmse"] == pytest.approx(1.0)
    assert zero_actual["wape"] is None
    assert zero_actual["mase"] is None
    # The explicit contract formula gives 200% when actual is 0 and forecast is nonzero.
    assert zero_actual["smape"] == pytest.approx(200.0)


def test_forecast_metrics_all_zero_and_empty_denominators():
    zeros = forecast_metrics([0.0, 0.0], [0.0, 0.0], [0.0, 0.0])
    assert zeros == {
        "n": 2,
        "mae": 0.0,
        "rmse": 0.0,
        "wape": None,
        "smape": 0.0,
        "mase": None,
    }


def test_forecast_metrics_empty_and_length_mismatch():
    empty_expected = {
        "n": 0,
        "mae": None,
        "rmse": None,
        "wape": None,
        "smape": None,
        "mase": None,
    }
    assert forecast_metrics([], []) == empty_expected
    assert forecast_metrics([None, float("nan")], [1.0, float("inf")]) == empty_expected
    assert forecast_metrics(pl.Series([], dtype=pl.Float64), pl.Series([], dtype=pl.Float64)) == (
        empty_expected
    )

    with pytest.raises(ValueError):
        forecast_metrics([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        forecast_metrics([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        forecast_metrics([1.0, 2.0], [1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        forecast_metrics([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        forecast_metrics(["bad"], [1.0])


def test_metrics_by_group_multiple_groups_and_first_appearance_order():
    records = pl.DataFrame(
        {
            "site": ["b", "a", "b", "a", "c"],
            "feed": ["x", "x", "x", "x", "y"],
            "y_true": [10.0, 20.0, 30.0, 40.0, 5.0],
            "y_pred": [12.0, 18.0, 33.0, 36.0, 5.0],
            "y_naive": [8.0, 22.0, 31.0, 45.0, 5.0],
        }
    )
    grouped = metrics_by_group(records, ["site", "feed"])
    assert [row["site"] for row in grouped] == ["b", "a", "c"]
    assert [row["feed"] for row in grouped] == ["x", "x", "y"]
    for row in grouped:
        assert set(row) == {"site", "feed"} | METRIC_KEYS

    b_row, a_row, c_row = grouped
    b_expected = forecast_metrics([10.0, 30.0], [12.0, 33.0], [8.0, 31.0])
    assert {key: b_row[key] for key in METRIC_KEYS} == pytest.approx(b_expected)
    a_expected = forecast_metrics([20.0, 40.0], [18.0, 36.0], [22.0, 45.0])
    assert {key: a_row[key] for key in METRIC_KEYS} == pytest.approx(a_expected)

    assert c_row["n"] == 1
    assert c_row["mae"] == pytest.approx(0.0)
    assert c_row["rmse"] == pytest.approx(0.0)
    assert c_row["wape"] == pytest.approx(0.0)
    assert c_row["smape"] == pytest.approx(0.0)
    assert c_row["mase"] is None


def test_metrics_by_group_optional_naive_column():
    records = pl.DataFrame(
        {
            "site": ["s1", "s1", "s2"],
            "y_true": [10.0, 20.0, 5.0],
            "y_pred": [12.0, 18.0, 6.0],
            "custom_naive": [8.0, 22.0, 5.5],
            "bad_naive": [8.0, None, float("nan")],
        }
    )
    missing_default = metrics_by_group(records, ["site"])
    assert [row["site"] for row in missing_default] == ["s1", "s2"]
    assert [row["n"] for row in missing_default] == [2, 1]
    assert all(row["mase"] is None for row in missing_default)
    assert missing_default[0]["mae"] == pytest.approx(2.0)

    explicit_none = metrics_by_group(records, ["site"], y_naive_col=None)
    assert explicit_none == missing_default

    custom = metrics_by_group(records, ["site"], y_naive_col="custom_naive")
    assert [row["n"] for row in custom] == [2, 1]
    assert custom[0]["mase"] is not None
    assert custom[1]["mase"] == pytest.approx(2.0)

    bad = metrics_by_group(records, ["site"], y_naive_col="bad_naive")
    assert [row["n"] for row in bad] == [1, 0]
    assert bad[0]["mase"] == pytest.approx(1.0)
    assert bad[1]["mae"] is None and bad[1]["mase"] is None


def test_metrics_by_group_empty_missing_columns_and_empty_group_cols():
    empty = pl.DataFrame(
        schema={
            "site": pl.String,
            "y_true": pl.Float64,
            "y_pred": pl.Float64,
            "y_naive": pl.Float64,
        }
    )
    assert metrics_by_group(empty, ["site"]) == []
    assert metrics_by_group(pl.DataFrame(), ["site"]) == []

    with pytest.raises(ValueError):
        metrics_by_group(pl.DataFrame({"y_true": [1.0]}), ["site"])
    with pytest.raises(ValueError):
        metrics_by_group(pl.DataFrame({"site": ["a"], "y_pred": [1.0]}), ["site"])
    with pytest.raises(ValueError):
        metrics_by_group(
            pl.DataFrame({"site": ["a"], "y_true": [1.0], "y_pred": [1.0]}), ["site", "nope"]
        )
    with pytest.raises(TypeError):
        metrics_by_group(pl.DataFrame({"site": ["a"], "y_true": [1.0], "y_pred": [1.0]}), "site")
    with pytest.raises(TypeError):
        metrics_by_group([{"y_true": 1.0}], ["site"])

    records = pl.DataFrame({"y_true": [1.0, 2.0], "y_pred": [2.0, 2.0]})
    overall = metrics_by_group(records, [])
    assert len(overall) == 1
    assert overall[0]["n"] == 2
    assert overall[0]["mae"] == pytest.approx(0.5)
    assert overall[0]["mase"] is None
