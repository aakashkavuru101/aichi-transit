# Shared Forecasting Framework Contract

Implemented in `src/aichi_transit/models/forecast.py`.
Consumers: `src/aichi_transit/models/forecast_bus.py` (Layer B GTFS-RT bus delay) and
`src/aichi_transit/models/forecast_traffic.py` (Layer A xROAD traffic).

All functions operate on Polars DataFrames or Python sequences; timestamps are timezone-aware
or consistently naive datetimes (caller keeps one convention; no implicit timezone conversion).
Keep the module dependency-light (stdlib + polars; no model training in this module).

## Required public API

```python
@dataclass(frozen=True)
class Fold:
    fold_id: int  # 0 = oldest test window, ascending
    train_start: datetime | None
    train_end: datetime  # exclusive upper bound for training rows: time < test_start
    test_start: datetime
    test_end: datetime  # exclusive upper bound for test rows: test_start <= time < test_end


def rolling_origin_folds(
    times: Iterable[datetime] | pl.Series,
    *,
    n_folds: int = 3,
    test_hours: float = 24.0,
    step_hours: float = 24.0,
    min_train_hours: float = 24.0,
) -> list[Fold]: ...
```

Semantics:
- Strictly time-based expanding window; never random split. Sort unique timestamps; use
  `t_max = max(times)` as the anchor.
- Test windows have duration `test_hours` and step back by `step_hours` from the anchor
  (default equal, giving contiguous non-overlapping folds; `step_hours < test_hours` overlaps,
  `step_hours > test_hours` leaves gaps). Returned oldest → newest.
- Training rows for a fold are all rows with time < `test_start`; test rows are
  `test_start <= time < test_end`. A fold is kept only if the training span
  (`test_start - min_time`) is at least `min_train_hours`.
- If fewer qualifying folds exist than `n_folds`, return the qualifying ones (possibly empty);
  never invent folds past the earliest timestamp.
- Handle naive and tz-aware datetimes consistently; raise `ValueError` for invalid args
  (`n_folds < 1`, non-positive durations) or empty input → `[]`.
- `train_start` may be `min(times)` or `None`; `train_end == test_start`.

```python
def forecast_metrics(
    y_true: Sequence[float] | pl.Series,
    y_pred: Sequence[float] | pl.Series,
    y_naive: Sequence[float] | pl.Series | None = None,
) -> dict[str, float | int | None]: ...
```

Semantics:
- Pair rows by position; drop rows where either `y_true` or `y_pred` is null/non-finite
  (and corresponding `y_naive` if supplied). Raise `ValueError` if input lengths differ.
- Return keys:
  - `n`: int
  - `mae`: mean absolute error
  - `rmse`: root mean squared error
  - `wape`: `sum(|err|) / sum(|y_true|)`; `None` if denominator is 0
  - `smape`: percent in `0..100` using `100 * mean(2*|y_pred-y_true| / (|y_pred|+|y_true|))`
    with zero-denominator pair contributing 0
  - `mase`: `mean(|err|) / mean(|y_true - y_naive|)`; `None` if `y_naive` is None or denominator 0
- Empty after filtering: all numeric metrics `None` except `n=0`.
- Keep the six keys above; extra keys are allowed only if clearly documented and non-breaking.

```python
def metrics_by_group(
    records: pl.DataFrame,
    group_cols: Sequence[str],
    *,
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    y_naive_col: str | None = "y_naive",
) -> list[dict[str, object]]: ...
```

Semantics:
- For each distinct group tuple (stable order), compute `forecast_metrics` over that group's
  rows; return list of dicts: group columns (original values) + all metric keys.
- `y_naive_col=None` or missing column → pass `y_naive=None`.
- Empty frame → `[]`.

Consumers import these functions and do not reimplement fold or metric logic. Additional
helpers may be added without changing the public API above.
