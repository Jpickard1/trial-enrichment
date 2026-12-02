#!/usr/bin/env python
"""Regression tests for the numeric-value bugs in meds-tab 0.2.0 (see UPSTREAM_ISSUE.md).

`generate_ts_features.get_long_value_df` receives the value feature names ("A/value") and a frame whose `code`
column holds raw codes ("A").  Stock 0.2.0 filters `code.is_in(feature names)`, which never matches, so every
value/* matrix is empty.  FAILS on stock meds-tab 0.2.0, PASSES with meds_tab_0.2.0_value_filter.patch.

Run: python test_value_patch.py     or     pytest test_value_patch.py
"""
import numpy as np
import polars as pl
from MEDS_tabular_automl.generate_ts_features import get_long_value_df


def test_values_survive():
    df = pl.DataFrame({"code": ["A", "B", "A"], "numeric_value": [1.0, 2.0, None]}).lazy()
    data, (rows, cols) = get_long_value_df(df, ["A/value", "B/value"])
    assert data.tolist() == [1.0, 2.0], f"expected the two non-null values, got {data.tolist()}"
    assert np.asarray(rows).tolist() == [0, 1] and np.asarray(cols).tolist() == [0, 1]


def test_codes_outside_the_vocabulary_are_dropped():
    df = pl.DataFrame({"code": ["A", "Z"], "numeric_value": [1.0, 9.0]}).lazy()
    data, (rows, cols) = get_long_value_df(df, ["A/value"])
    assert data.tolist() == [1.0] and np.asarray(cols).tolist() == [0]


def test_min_max_per_window_over_present_values():
    """meds_tab_0.2.0_window_aggregation.patch, part 1.  Stock 0.2.0 takes scipy's sparse min / max, which (a) with
    scipy 1.18.0 returns a 1-D sparse array whose result is then written to matrix row 0 for every window, and
    (b) counts an absent measurement as a zero, so a minimum is 0 unless the code is present in every row."""
    from scipy.sparse import csr_array
    from MEDS_tabular_automl.generate_summarized_reps import aggregate_matrix
    m = csr_array(np.array([[1.0, 0, 3], [2, 0, 0], [0, 5, 1]]))
    w = pl.DataFrame({"min_index": [0, 0, 1], "max_index": [1, 2, 3]})      # rows [0], [0, 1], [1, 2]
    assert aggregate_matrix(w, m, "value/max", 3).toarray().tolist() == [[1, 0, 3], [2, 0, 3], [2, 5, 1]]
    assert aggregate_matrix(w, m, "value/min", 3).toarray().tolist() == [[1, 0, 3], [1, 0, 3], [2, 5, 1]]
    assert aggregate_matrix(w, m, "value/sum", 3).toarray().tolist() == [[1, 0, 3], [3, 0, 3], [2, 5, 1]]


def test_rows_sharing_a_timestamp_are_all_kept():
    """meds_tab_0.2.0_window_aggregation.patch, part 2.  Before the rolling windows, rows with the same
    (subject_id, time) are merged with the slice [min_index:max_index], which leaves out the last row of every
    timestamp and all of a timestamp that has a single row."""
    from datetime import datetime
    from scipy.sparse import csr_array
    from MEDS_tabular_automl.generate_summarized_reps import compute_agg
    idx = pl.DataFrame({"subject_id": [1, 1, 1], "time": [datetime(2020, 1, 1), datetime(2020, 1, 1), datetime(2020, 1, 2, 12)]}).lazy()
    m = csr_array(np.array([[1.0], [2.0], [4.0]]))
    out = compute_agg(idx, m, "1d", "value/sum", 1)
    assert out.toarray().tolist() == [[3.0], [4.0]], out.toarray().tolist()     # stock 0.2.0: [[1.0], [0.0]]


def test_label_window_is_anchored_on_the_label_time_and_counts_values():
    """meds_tab_0.2.0_window_aggregation.patch, parts 3 and 4.  With labels, stock 0.2.0 (a) uses the window of the
    last event before the label, (e - w, e], not (T - w, T]; (b) in the second pass counts timestamps again instead
    of adding the per-timestamp counts, and squares the sums of squares again."""
    from datetime import datetime
    from scipy.sparse import csr_array
    from MEDS_tabular_automl.generate_summarized_reps import compute_agg
    t = [datetime(2020, 1, 1, 0), datetime(2020, 1, 1, 0), datetime(2020, 1, 1, 6), datetime(2020, 1, 1, 9)]
    idx = pl.DataFrame({"subject_id": [1] * 4, "time": t}).lazy()
    m = csr_array(np.array([[1.0], [2.0], [4.0], [8.0]]))
    lab = pl.DataFrame({"subject_id": [1, 1, 1], "prediction_time": [datetime(2020, 1, 1, 0, 30), datetime(2020, 1, 1, 10), datetime(2020, 1, 2, 12)]}).lazy()
    # 6 h windows: (18:30, 00:30] -> {1, 2};  (04:00, 10:00] -> {4, 8};  (06:00 next day, 12:00] -> nothing
    assert compute_agg(idx, m, "6h", "value/sum", 1, lab).toarray().tolist() == [[3.0], [12.0], [0.0]]
    assert compute_agg(idx, m, "6h", "value/count", 1, lab).toarray().tolist() == [[2], [2], [0]]
    assert compute_agg(idx, m, "6h", "value/sum_sqd", 1, lab).toarray().tolist() == [[5.0], [80.0], [0.0]]
    assert compute_agg(idx, m, "6h", "value/min", 1, lab).toarray().tolist() == [[1.0], [4.0], [0.0]]
    assert compute_agg(idx, m, "full", "value/max", 1, lab).toarray().tolist() == [[2.0], [8.0], [8.0]]


if __name__ == "__main__":
    test_values_survive(); test_codes_outside_the_vocabulary_are_dropped()
    test_min_max_per_window_over_present_values(); test_rows_sharing_a_timestamp_are_all_kept()
    test_label_window_is_anchored_on_the_label_time_and_counts_values()
    print("test_value_patch: OK")
