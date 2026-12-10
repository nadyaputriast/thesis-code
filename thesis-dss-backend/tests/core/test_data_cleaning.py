"""
Validation checkpoint — preprocessing/data_cleaning.py

Mirrors the style of tests/core/test_slsqp_linarg.py etc.: hand-verified
small cases first, then a check against the specific failure mode the
proposal calls out (skewed Monetary distribution with extreme outliers,
p.7 of Proposal_TA).
"""

import sys
import os
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.core.preprocessing.data_cleaning import (
    remove_duplicates,
    removed_invalid_records,
    filter_transaction_types,
    iqr_bounds,
    cap_outliers_iqr,
    cap_outlier_iqr_matrix,
)


def assert_true(cond, label):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {label}")
    return cond


def assert_close(actual, expected, tol, label):
    diff = abs(float(actual) - float(expected))
    status = "PASS" if diff < tol else "FAIL"
    print(f"  [{status}] {label}: |actual-expected| = {diff:.3e} (tol={tol:.1e})")
    return diff < tol


def test_remove_duplicates_exact_key():
    print("\n--- Test 1: remove_duplicates on a composite key ---")
    records = [
        {"txn_id": "A1", "cust": "C1", "amount": 100},
        {"txn_id": "A1", "cust": "C1", "amount": 100},   # exact duplicate row
        {"txn_id": "A2", "cust": "C1", "amount": 50},
        {"txn_id": "A3", "cust": "C2", "amount": 200},
    ]
    deduped, n_removed = remove_duplicates(records, key_fields=["txn_id"])
    ok1 = assert_true(len(deduped) == 3, f"3 unique rows kept (got {len(deduped)})")
    ok2 = assert_true(n_removed == 1, f"1 duplicate removed (got {n_removed})")
    ok3 = assert_true(deduped[0] is records[0], "first occurrence kept, not the duplicate")
    assert ok1 and ok2 and ok3


def test_remove_duplicates_no_dupes():
    print("\n--- Test 2: remove_duplicates is a no-op when nothing repeats ---")
    records = [{"txn_id": str(i)} for i in range(10)]
    deduped, n_removed = remove_duplicates(records, key_fields=["txn_id"])
    ok = assert_true(n_removed == 0 and len(deduped) == 10, "no rows dropped")
    assert ok


def test_remove_invalid_records_missing_required():
    print("\n--- Test 3: rows with missing customer_id / date are dropped ---")
    records = [
        {"cust": "C1", "date": "2024-01-01", "amount": "100"},
        {"cust": None, "date": "2024-01-02", "amount": "50"},     # missing cust
        {"cust": "C3", "date": "", "amount": "20"},               # missing date
        {"cust": "C4", "date": "2024-01-03", "amount": "30"},
    ]
    cleaned, report = removed_invalid_records(
        records, required_fields=["cust", "date"], numeric_fields=["amount"]
    )
    ok1 = assert_true(len(cleaned) == 2, f"2 valid rows kept (got {len(cleaned)})")
    ok2 = assert_true(report["missing_required"] == 2,
                       f"2 rows flagged missing_required (got {report['missing_required']})")
    assert ok1 and ok2


def test_remove_invalid_records_non_numeric_and_non_positive():
    print("\n--- Test 4: non-numeric and non-positive amounts are dropped ---")
    records = [
        {"cust": "C1", "date": "2024-01-01", "amount": "100"},
        {"cust": "C2", "date": "2024-01-01", "amount": "not_a_number"},
        {"cust": "C3", "date": "2024-01-01", "amount": "-50"},
        {"cust": "C4", "date": "2024-01-01", "amount": "0"},
    ]
    cleaned, report = removed_invalid_records(
        records, required_fields=["cust", "date"],
        numeric_fields=["amount"], positive_fields=["amount"]
    )
    ok1 = assert_true(len(cleaned) == 1, f"only C1 survives (got {len(cleaned)})")
    ok2 = assert_true(report["non_numeric"] == 1, "1 row flagged non_numeric")
    ok3 = assert_true(report["non_positive"] == 2, "2 rows flagged non_positive (amount<=0)")
    assert ok1 and ok2 and ok3


def test_iqr_bounds_hand_verified():
    print("\n--- Test 5: iqr_bounds on a hand-computable dataset ---")
    # 0..10 (n=11) -> numpy's default linear interpolation percentile:
    # Q1 at position (n-1)*0.25=2.5 -> between index 2,3 -> 2.5
    # Q3 at position (n-1)*0.75=7.5 -> between index 7,8 -> 7.5
    # IQR = 5.0 ; lower = 2.5-1.5*5=-5.0 ; upper = 7.5+1.5*5=15.0
    values = np.arange(0, 11, dtype=float)
    lower, upper = iqr_bounds(values, k=1.5)
    ok1 = assert_close(lower, -5.0, 1e-6, "lower fence == -5.0")
    ok2 = assert_close(upper, 15.0, 1e-6, "upper fence == 15.0")
    assert ok1 and ok2


def test_cap_outliers_iqr_skewed_monetary():
    print("\n--- Test 6: cap_outliers_iqr on a skewed 'Monetary' distribution ---")
    print("    (mirrors proposal p.7: Monetary is highly skewed with extreme outliers)")
    # Mostly normal-range transactions, plus one absurd outlier.
    normal = np.array([100.0, 120.0, 90.0, 110.0, 105.0, 95.0, 115.0, 100.0])
    outlier = np.array([1_000_000.0])
    values = np.concatenate([normal, outlier])

    capped, lower, upper = cap_outliers_iqr(values, k=1.5)

    ok1 = assert_true(capped[-1] == upper,
                       f"outlier clipped to upper fence ({capped[-1]:.2f} == {upper:.2f})")
    ok2 = assert_true(capped[-1] < 1000.0,
                       f"outlier no longer anywhere near 1,000,000 (capped to {capped[-1]:.2f})")
    ok3 = assert_true(np.array_equal(capped[:-1], normal),
                       "in-range values untouched by capping")
    ok4 = assert_true(len(capped) == len(values),
                       "capping preserves row count (winsorize, not delete)")
    assert ok1 and ok2 and ok3 and ok4


def test_cap_outliers_iqr_no_outliers_is_noop():
    print("\n--- Test 7: cap_outliers_iqr on already-clean data changes nothing ---")
    values = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    capped, lower, upper = cap_outliers_iqr(values, k=1.5)
    ok = assert_true(np.allclose(capped, values), "no clipping applied when no outliers exist")
    assert ok


def test_cap_outliers_iqr_matrix_all_columns_independent_fences():
    print("\n--- Test 8: cap_outliers_iqr_matrix caps each column with ITS OWN fence ---")
    print("    LRFM-shaped matrix: col0=Length(small scale), col3=Monetary(large scale,")
    print("    one huge outlier). Each column's fence must be computed independently.")
    # 6 customers, 4 columns [L, R, F, M]
    X = np.array([
        [10.0,  5.0, 2.0,   100.0],
        [12.0,  6.0, 3.0,   120.0],
        [11.0,  4.0, 2.0,    90.0],
        [13.0,  7.0, 4.0,   110.0],
        [9.0,   5.0, 3.0,   105.0],
        [50.0, 60.0, 30.0, 999999.0],  # outlier row across every column
    ])
    X_capped, lower, upper = cap_outlier_iqr_matrix(X, k=1.5)

    ok1 = assert_true(X_capped[-1, 3] == upper[3],
                       f"Monetary outlier (999999) clipped to its own upper fence ({upper[3]:.2f})")
    ok2 = assert_true(X_capped[-1, 0] == upper[0],
                       f"Length outlier (50) clipped to ITS OWN fence ({upper[0]:.2f}), "
                       f"not Monetary's fence")
    ok3 = assert_true(upper[0] != upper[3],
                       f"Length fence ({upper[0]:.2f}) and Monetary fence ({upper[3]:.2f}) "
                       f"are different (independent per-column computation, not shared)")
    ok4 = assert_true(X_capped.shape == X.shape, "shape preserved")
    assert ok1 and ok2 and ok3 and ok4


def test_cap_outliers_iqr_matrix_subset_of_columns():
    print("\n--- Test 9: cap_outliers_iqr_matrix with columns=[3] caps ONLY Monetary ---")
    X = np.array([
        [10.0, 100.0],
        [11.0, 110.0],
        [12.0, 105.0],
        [500.0, 999999.0],  # outlier in BOTH columns
    ])
    X_capped, lower, upper = cap_outlier_iqr_matrix(X, k=1.5, columns=[1])

    ok1 = assert_true(X_capped[-1, 1] == upper[1],
                       "column 1 (selected) is capped")
    ok2 = assert_true(X_capped[-1, 0] == 500.0,
                       f"column 0 (NOT selected) is left untouched (got {X_capped[-1,0]})")
    ok3 = assert_true(lower[0] == -np.inf and upper[0] == np.inf,
                       "unselected column reports -inf/+inf bounds (no capping applied)")
    assert ok1 and ok2 and ok3



def test_filter_transaction_types_matches_case_and_whitespace():
    print("\n--- Test 10: filter_transaction_types keeps only the requested type ---")
    records = [
        {"txn_id": "A1", "type": "Purchase", "amount": 100},
        {"txn_id": "A2", "type": "Refund", "amount": 100},
        {"txn_id": "A3", "type": "purchase", "amount": 50},
        {"txn_id": "A4", "type": " Purchase ", "amount": 50},
        {"txn_id": "A5", "type": "Withdrawal", "amount": 200},
        {"txn_id": "A6", "type": None, "amount": 200},
        {"txn_id": "A7", "amount": 200},  # column missing entirely
    ]
    kept, report = filter_transaction_types(records, "type", ["Purchase"])

    ok1 = assert_true([row["txn_id"] for row in kept] == ["A1", "A3", "A4"],
                      f"3 purchases kept, case/whitespace normalized (got {[r['txn_id'] for r in kept]})")
    ok2 = assert_true(report["rows_before"] == 7 and report["rows_after"] == 3,
                      "row counts reported")
    ok3 = assert_true(report["excluded_rows"] == 4, "4 rows excluded")
    ok4 = assert_true(report["value_counts"].get("(kosong)") == 2,
                      f"blank/missing type counted separately (got {report['value_counts']})")
    ok5 = assert_true(report["field"] == "type" and report["allowed_values"] == ["Purchase"],
                      "field and allowed values echoed back")

    try:
        filter_transaction_types(records, "", ["Purchase"])
        ok6 = False
    except ValueError:
        ok6 = True
    try:
        filter_transaction_types(records, "type", [])
        ok7 = False
    except ValueError:
        ok7 = True
    ok8 = assert_true(ok6 and ok7, "blank field / empty allowed values are rejected")

    assert ok1 and ok2 and ok3 and ok4 and ok5 and ok8


if __name__ == "__main__":
    test_remove_duplicates_exact_key()
    test_remove_duplicates_no_dupes()
    test_remove_invalid_records_missing_required()
    test_remove_invalid_records_non_numeric_and_non_positive()
    test_iqr_bounds_hand_verified()
    test_cap_outliers_iqr_skewed_monetary()
    test_cap_outliers_iqr_no_outliers_is_noop()
    test_cap_outliers_iqr_matrix_all_columns_independent_fences()
    test_cap_outliers_iqr_matrix_subset_of_columns()
    test_filter_transaction_types_matches_case_and_whitespace()
    print("\nAll data_cleaning tests completed.")