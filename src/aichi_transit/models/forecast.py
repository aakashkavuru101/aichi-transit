"""Shared forecasting framework core: rolling-origin folds and metrics.

Implements the public contract in ``docs/forecast_contract.md``. Only the
standard library and polars are used; no model training lives here.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import polars as pl

__all__ = [
    "Fold",
    "forecast_metrics",
    "metrics_by_group",
    "rolling_origin_folds",
]


@dataclass(frozen=True)
class Fold:
    """One expanding-window rolling-origin split with a half-open test window.

    Training rows satisfy ``time < train_end`` (``train_end == test_start``);
    test rows satisfy ``test_start <= time < test_end``.
    """

    fold_id: int  # 0 = oldest test window, ascending
    train_start: datetime | None
    train_end: datetime
    test_start: datetime
    test_end: datetime


def _is_aware(value: datetime) -> bool:
    return value.tzinfo is not None and value.utcoffset() is not None


def _hours_to_delta(name: str, hours: float) -> timedelta:
    if isinstance(hours, bool) or not isinstance(hours, (int, float)):
        raise TypeError(f"{name} must be a number of hours")
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError(f"{name} must be a positive finite number of hours")
    try:
        return timedelta(hours=hours)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large") from exc


def _extract_unique_times(times: Iterable[datetime] | pl.Series) -> list[datetime]:
    if isinstance(times, pl.Series):
        raw = times.drop_nulls().to_list()
    else:
        try:
            raw = list(times)
        except TypeError as exc:
            raise ValueError("times must be an iterable of datetimes") from exc

    values: list[datetime] = []
    for item in raw:
        if item is None:
            continue
        if not isinstance(item, datetime):
            raise TypeError("times must contain only datetime values")
        values.append(item)
    if not values:
        return []
    if len({_is_aware(item) for item in values}) > 1:
        raise ValueError("times must not mix naive and timezone-aware datetimes")
    return sorted(set(values))


def rolling_origin_folds(
    times: Iterable[datetime] | pl.Series,
    *,
    n_folds: int = 3,
    test_hours: float = 24.0,
    step_hours: float = 24.0,
    min_train_hours: float = 24.0,
) -> list[Fold]:
    """Build strictly time-based expanding-window rolling-origin folds.

    Timestamps are de-duplicated and sorted (nulls are ignored); naive and
    timezone-aware datetimes are supported but must not be mixed, and no
    timezone conversion is applied. The newest test window is
    ``[t_max - test_hours, t_max)`` where ``t_max`` is the latest timestamp, so
    ``t_max`` is the exclusive end of that window. Each older candidate steps
    back by ``step_hours``: ``test_end = t_max - lag * step_hours`` and
    ``test_start = test_end - test_hours`` for ``lag = 0..n_folds - 1``.
    Consequently test windows are adjacent when ``step_hours == test_hours``,
    overlap when ``step_hours < test_hours``, and leave gaps when
    ``step_hours > test_hours``.

    A candidate is kept only if its training span
    (``test_start - min(times)``) is at least ``min_train_hours``. Fewer than
    ``n_folds`` qualifying folds (possibly none) are returned; folds are never
    placed before the earliest timestamp. Kept folds are returned oldest first
    with consecutive ``fold_id`` values starting at 0. Training rows are all
    rows with ``time < test_start`` (``train_start = min(times)``,
    ``train_end = test_start``); test rows are ``test_start <= time < test_end``.
    Fold membership is defined purely by time bounds, so a window may contain
    no rows if the input is sparse.

    Raises ``ValueError`` for invalid argument values (``n_folds < 1``,
    non-positive or non-finite durations, mixed naive/aware timestamps) and
    ``TypeError`` for wrong argument types. Empty input returns ``[]``.
    """
    if isinstance(n_folds, bool) or not isinstance(n_folds, int) or n_folds < 1:
        raise ValueError("n_folds must be an integer >= 1")
    test_delta = _hours_to_delta("test_hours", test_hours)
    step_delta = _hours_to_delta("step_hours", step_hours)
    min_train_delta = _hours_to_delta("min_train_hours", min_train_hours)

    unique_times = _extract_unique_times(times)
    if not unique_times:
        return []

    min_time = unique_times[0]
    t_max = unique_times[-1]

    newest_first: list[tuple[datetime, datetime]] = []
    for lag in range(n_folds):
        test_end = t_max - lag * step_delta
        test_start = test_end - test_delta
        if test_start - min_time < min_train_delta:
            # Older candidates start even earlier, so none can qualify either.
            break
        newest_first.append((test_start, test_end))

    folds: list[Fold] = []
    for fold_id, (test_start, test_end) in enumerate(reversed(newest_first)):
        folds.append(
            Fold(
                fold_id=fold_id,
                train_start=min_time,
                train_end=test_start,
                test_start=test_start,
                test_end=test_end,
            )
        )
    return folds


def _to_float_list(values: Sequence[float] | pl.Series, name: str) -> list[float | None]:
    if isinstance(values, pl.Series):
        raw = values.to_list()
    else:
        try:
            raw = list(values)
        except TypeError as exc:
            raise ValueError(f"{name} must be a sequence or polars Series") from exc

    out: list[float | None] = []
    for item in raw:
        if item is None:
            out.append(None)
            continue
        try:
            out.append(float(item))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain numeric values") from exc
    return out


def _is_finite_number(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def forecast_metrics(
    y_true: Sequence[float] | pl.Series,
    y_pred: Sequence[float] | pl.Series,
    y_naive: Sequence[float] | pl.Series | None = None,
) -> dict[str, float | int | None]:
    """Compute forecast error metrics over position-paired rows.

    Rows are dropped when ``y_true`` or ``y_pred`` is null/non-finite, and also
    when ``y_naive`` is supplied and null/non-finite for that row. Length
    mismatches raise ``ValueError``.

    Returns keys ``n``, ``mae``, ``rmse``, ``wape``, ``smape`` and ``mase``:
    ``wape = sum(|err|) / sum(|y_true|)`` (``None`` if the denominator is 0);
    ``smape = 100 * mean(2 * |err| / (|y_pred| + |y_true|))`` as a percent,
    where a pair with a zero denominator contributes 0; and
    ``mase = mean(|err|) / mean(|y_true - y_naive|)`` (``None`` if ``y_naive``
    is absent or the scale is 0). With no valid rows, ``n`` is 0 and all other
    metrics are ``None``.
    """
    true_values = _to_float_list(y_true, "y_true")
    pred_values = _to_float_list(y_pred, "y_pred")
    if len(true_values) != len(pred_values):
        raise ValueError("y_true and y_pred must have the same length")

    naive_values: list[float | None] | None = None
    if y_naive is not None:
        naive_values = _to_float_list(y_naive, "y_naive")
        if len(naive_values) != len(true_values):
            raise ValueError("y_naive must have the same length as y_true")

    ts: list[float] = []
    ps: list[float] = []
    ns: list[float] = []
    for idx in range(len(true_values)):
        true_val = true_values[idx]
        pred_val = pred_values[idx]
        if not _is_finite_number(true_val) or not _is_finite_number(pred_val):
            continue
        if naive_values is not None:
            naive_val = naive_values[idx]
            if not _is_finite_number(naive_val):
                continue
            assert naive_val is not None
            ns.append(naive_val)
        assert true_val is not None and pred_val is not None
        ts.append(true_val)
        ps.append(pred_val)

    n = len(ts)
    if n == 0:
        return {"n": 0, "mae": None, "rmse": None, "wape": None, "smape": None, "mase": None}

    abs_errors = [abs(p - t) for t, p in zip(ts, ps, strict=True)]
    squared_errors = [(p - t) ** 2 for t, p in zip(ts, ps, strict=True)]
    sum_abs_error = math.fsum(abs_errors)
    mae = sum_abs_error / n
    rmse = math.sqrt(math.fsum(squared_errors) / n)

    sum_abs_true = math.fsum(abs(t) for t in ts)
    wape = None if sum_abs_true == 0.0 else sum_abs_error / sum_abs_true

    smape_terms: list[float] = []
    for true_val, pred_val in zip(ts, ps, strict=True):
        denom = abs(true_val) + abs(pred_val)
        if denom == 0.0:
            smape_terms.append(0.0)
        else:
            smape_terms.append(2.0 * abs(pred_val - true_val) / denom)
    smape = 100.0 * math.fsum(smape_terms) / n

    mase: float | None = None
    if naive_values is not None:
        naive_scale = math.fsum(abs(t - nv) for t, nv in zip(ts, ns, strict=True)) / n
        if naive_scale != 0.0:
            mase = mae / naive_scale

    return {
        "n": n,
        "mae": mae,
        "rmse": rmse,
        "wape": wape,
        "smape": smape,
        "mase": mase,
    }


def metrics_by_group(
    records: pl.DataFrame,
    group_cols: Sequence[str],
    *,
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    y_naive_col: str | None = "y_naive",
) -> list[dict[str, object]]:
    """Compute ``forecast_metrics`` per distinct group in a polars DataFrame.

    Groups are returned in order of first appearance in ``records``. Each dict
    contains the original group column values followed by all metric keys.
    ``y_naive_col=None`` or a missing column computes metrics without a naive
    baseline (``mase`` is ``None``). An empty frame returns ``[]``. If
    ``group_cols`` is empty, a single overall metrics dict is returned. Missing
    required columns raise ``ValueError``.
    """
    if not isinstance(records, pl.DataFrame):
        raise TypeError("records must be a polars DataFrame")
    if isinstance(group_cols, str):
        raise TypeError("group_cols must be a sequence of column names, not a string")
    group_list = list(group_cols)
    if records.height == 0:
        return []

    missing = [col for col in [*group_list, y_true_col, y_pred_col] if col not in records.columns]
    if missing:
        raise ValueError(f"records is missing required columns: {missing}")

    naive_name = y_naive_col if y_naive_col is not None and y_naive_col in records.columns else None

    if not group_list:
        return [
            forecast_metrics(
                records[y_true_col],
                records[y_pred_col],
                records[naive_name] if naive_name is not None else None,
            )
        ]

    results: list[dict[str, object]] = []
    for group in records.partition_by(group_list, maintain_order=True):
        first_row = group.row(0, named=True)
        record: dict[str, object] = {col: first_row[col] for col in group_list}
        record.update(
            forecast_metrics(
                group[y_true_col],
                group[y_pred_col],
                group[naive_name] if naive_name is not None else None,
            )
        )
        results.append(record)
    return results
