# DRAFT, not filed. For mmcdermott/MEDS_Tabular_AutoML.

**Title:** 0.2.0: `value/*` aggregations are empty (name mismatch in `get_long_value_df`), and `value/min` / `value/max` collapse onto row 0 with recent scipy

**Version:** meds-tab 0.2.0 (tag `0.2.0`, commit f506448). Python 3.12, polars 1.42.1, scipy 1.18.0, numpy 2.5.0.
`origin/main` had no later change to either file when checked on 2026-10-07.

## 1. `get_long_value_df` filters raw codes against feature names

`src/MEDS_tabular_automl/generate_ts_features.py`:

```python
column_to_int = {feature_name_to_code(col): i for i, col in enumerate(ts_columns)}
value_df = df.with_row_index("index").drop_nulls("numeric_value").filter(pl.col("code").is_in(ts_columns))
```

`ts_columns` comes from `get_feature_names(agg, feature_columns)` and holds feature names such as
`LAB//creatinine/value`; the `code` column holds raw codes (`LAB//creatinine`). `column_to_int` strips the suffix,
the filter does not, so no row passes and every `value/{count,sum,sum_sqd,min,max}` matrix is written with zero
stored values. `code/count` and static features are unaffected, so nothing fails.

```python
import polars as pl
from MEDS_tabular_automl.generate_ts_features import get_long_value_df

df = pl.DataFrame({"code": ["A", "B", "A"], "numeric_value": [1.0, 2.0, None]}).lazy()
data, (rows, cols) = get_long_value_df(df, ["A/value", "B/value"])
print(data)   # 0.2.0: []      expected: [1. 2.]
```

Suggested fix: `.filter(pl.col("code").is_in(list(column_to_int)))`.

## 2. `aggregate_matrix` writes sparse min/max results to row 0

`src/MEDS_tabular_automl/generate_summarized_reps.py`: `sparse_aggregate` returns a NumPy array for
sum / sum_sqd / count but a sparse result for min / max (`sparse_matrix.max(axis=0)`). `aggregate_matrix` then takes
`agg_matrix.row` as the output row. For a per-window result that index is 0 (and with scipy 1.18 the result is a
1-D `coo_array`), so every window's min/max lands in matrix row 0.

```python
import numpy as np, polars as pl
from scipy.sparse import csr_array
from MEDS_tabular_automl.generate_summarized_reps import aggregate_matrix

m = csr_array(np.array([[1.0, 0, 3], [2, 0, 0], [0, 5, 1]]))
w = pl.DataFrame({"min_index": [0, 0, 1], "max_index": [1, 2, 3]})
print(aggregate_matrix(w, m, "value/max", 3).toarray())
# 0.2.0 + scipy 1.18.0: [[5. 5. 7.] [0. 0. 0.] [0. 0. 0.]]     expected: [[1. 0. 3.] [2. 0. 3.] [2. 5. 1.]]
```

Suggested fix: densify the sparse result before the existing ndarray branch
(`agg_matrix = np.asarray(agg_matrix.todense()).ravel()`), so the window index is used as the row.

Separately, and not changed by the above: `value/min` over a sparse window counts an absent measurement as 0, so
the minimum is 0 for any code not present in every row of the window. Is that intended?


## 3-5. Found afterwards by comparing the matrices with the raw events (same file, `generate_summarized_reps.py`)

3. `compute_agg` merges rows that share `(subject_id, time)` with `windows = group_df.select("min_index", "max_index")`
   and `aggregate_matrix` slices `matrix[min_index:max_index]` (exclusive) and skips `min_index == max_index`: the
   last event row of every timestamp is dropped and a timestamp with a single row is dropped entirely.
   Fix: `max_index + 1`.
4. With `label_df`, `get_rolling_window_indicies` as-of joins each label to the subject's last event `e <= T` and
   reuses that event's rolling window, `(e - w, e]`, instead of `(T - w, T]`.
5. The second `aggregate_matrix` pass applies the same aggregation to the per-timestamp results: `count` counts
   timestamps instead of adding counts, `sum_sqd` squares sums of squares again.
Also: sparse `min` / `max` treat an absent measurement as 0.

All five are fixed in `meds_tab_0.2.0_window_aggregation.patch` / `meds_tab_0.2.0_value_filter.patch`, with tests in
`test_value_patch.py` (each fails on 0.2.0). With them, count / sum / min / max of 10 codes agree with a direct
recomputation from the events in 4,080 of 4,080 sampled comparisons (`check_features.py`).
