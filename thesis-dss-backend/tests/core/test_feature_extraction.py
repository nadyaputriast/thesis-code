"""
Validation checkpoint — preprocessing/feature_extraction.py

Uses a small, fully hand-traceable transaction log (3 customers) so
every L/R/F/M value can be verified by counting on your fingers, per
the definitions in Proposal_TA p.6-7 (Section 6.1.1).
"""

import sys
import os
from datetime import datetime
import numpy as np
import warnings

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.core.preprocessing.feature_extraction import extract_rfm, extract_lrfm


def assert_true(cond, label):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {label}")
    return cond


def assert_close(actual, expected, tol, label):
    diff = abs(float(actual) - float(expected))
    status = "PASS" if diff < tol else "FAIL"
    print(f"  [{status}] {label}: |actual-expected| = {diff:.3e} (tol={tol:.1e})")
    return diff < tol


# ---------------------------------------------------------------------------
# Hand-traceable dataset
# ---------------------------------------------------------------------------
#
# Customer A: 3 transactions, 2024-01-01 / 2024-01-11 / 2024-01-21
#   Length   = (01-21 - 01-01).days = 20
#   Frequency = 3
#   Monetary  = 100 + 200 + 300 = 600
#
# Customer B: 1 transaction, 2024-01-15
#   Length    = 0 (single transaction -> no observed span)
#   Frequency = 1
#   Monetary  = 50
#
# Customer C: 2 transactions, 2024-01-05 / 2024-01-10
#   Length    = 5
#   Frequency = 2
#   Monetary  = 400 + 100 = 500
#
# Global max last_date across all customers = 2024-01-21 (Customer A) ->
# used as the default reference_date when none is supplied.
#
# Recency (using default reference_date = 2024-01-21):
#   A: (01-21 - 01-21).days = 0
#   B: (01-21 - 01-15).days = 6
#   C: (01-21 - 01-10).days = 11

RECORDS = [
    {"cust": "A", "date": "2024-01-01", "amt": "100"},
    {"cust": "A", "date": "2024-01-11", "amt": "200"},
    {"cust": "A", "date": "2024-01-21", "amt": "300"},
    {"cust": "B", "date": "2024-01-15", "amt": "50"},
    {"cust": "C", "date": "2024-01-05", "amt": "400"},
    {"cust": "C", "date": "2024-01-10", "amt": "100"},
]

EXPECTED = {
    "A": {"L": 20, "R": 0, "F": 3, "M": 600.0},
    "B": {"L": 0, "R": 6, "F": 1, "M": 50.0},
    "C": {"L": 5, "R": 11, "F": 2, "M": 500.0},
}


def _row_for(customer_ids, X, cust):
    idx = customer_ids.index(cust)
    return X[idx]


def test_rfm_hand_verified():
    print("\n--- Test 1: extract_rfm against hand-computed R/F/M ---")
    X, customer_ids = extract_rfm(RECORDS, customer_id_field="cust",
                                   date_field="date", amount_field="amt")

    ok_shape = assert_true(X.shape == (3, 3), f"shape == (3,3) (got {X.shape})")
    ok_ids = assert_true(set(customer_ids) == {"A", "B", "C"},
                          "all 3 customers present")

    all_ok = ok_shape and ok_ids
    for cust, exp in EXPECTED.items():
        row = _row_for(customer_ids, X, cust)
        r, f, m = row[0], row[1], row[2]
        ok_r = assert_close(r, exp["R"], 1e-9, f"customer {cust}: R == {exp['R']}")
        ok_f = assert_close(f, exp["F"], 1e-9, f"customer {cust}: F == {exp['F']}")
        ok_m = assert_close(m, exp["M"], 1e-9, f"customer {cust}: M == {exp['M']}")
        all_ok = all_ok and ok_r and ok_f and ok_m

    assert all_ok


def test_lrfm_hand_verified():
    print("\n--- Test 2: extract_lrfm against hand-computed L/R/F/M ---")
    X, customer_ids = extract_lrfm(RECORDS, customer_id_field="cust",
                                    date_field="date", amount_field="amt")

    ok_shape = assert_true(X.shape == (3, 4), f"shape == (3,4) (got {X.shape})")

    all_ok = ok_shape
    for cust, exp in EXPECTED.items():
        row = _row_for(customer_ids, X, cust)
        l, r, f, m = row[0], row[1], row[2], row[3]
        ok_l = assert_close(l, exp["L"], 1e-9, f"customer {cust}: L == {exp['L']}")
        ok_r = assert_close(r, exp["R"], 1e-9, f"customer {cust}: R == {exp['R']}")
        ok_f = assert_close(f, exp["F"], 1e-9, f"customer {cust}: F == {exp['F']}")
        ok_m = assert_close(m, exp["M"], 1e-9, f"customer {cust}: M == {exp['M']}")
        all_ok = all_ok and ok_l and ok_r and ok_f and ok_m

    assert all_ok


def test_single_transaction_customer_has_zero_length():
    print("\n--- Test 3: a customer with exactly 1 transaction has Length == 0 ---")
    print("    (not an error case -- L=0 correctly means 'no observed span yet')")
    X, customer_ids = extract_lrfm(RECORDS, customer_id_field="cust",
                                    date_field="date", amount_field="amt")
    row_b = _row_for(customer_ids, X, "B")
    ok = assert_close(row_b[0], 0.0, 1e-9, "customer B (1 txn): L == 0")
    assert ok


def test_explicit_reference_date_overrides_default():
    print("\n--- Test 4: explicit reference_date changes Recency, not L/F/M ---")
    ref = "2024-02-01"  # 11 days after A's last txn (01-21)
    X, customer_ids = extract_rfm(RECORDS, customer_id_field="cust",
                                   date_field="date", amount_field="amt",
                                   reference_date=ref)
    row_a = _row_for(customer_ids, X, "A")
    expected_recency_a = (datetime(2024, 2, 1) - datetime(2024, 1, 21)).days
    ok = assert_close(row_a[0], expected_recency_a, 1e-9,
                       f"customer A: Recency vs explicit reference_date == {expected_recency_a}")
    assert ok


def test_empty_records_returns_empty_arrays():
    print("\n--- Test 5: empty input returns well-formed empty arrays ---")
    X, customer_ids = extract_rfm([], customer_id_field="cust",
                                   date_field="date", amount_field="amt")
    ok1 = assert_true(X.shape == (0, 3), f"RFM: shape (0,3) for empty input (got {X.shape})")
    ok2 = assert_true(customer_ids == [], "customer_ids == []")

    X2, ids2 = extract_lrfm([], customer_id_field="cust",
                             date_field="date", amount_field="amt")
    ok3 = assert_true(X2.shape == (0, 4), f"LRFM: shape (0,4) for empty input (got {X2.shape})")
    assert ok1 and ok2 and ok3


def test_malformed_date_raises_with_row_context():
    print("\n--- Test 6: malformed date raises a clear, row-located error ---")
    print("    (data_cleaning.remove_invalid_records only checks non-null,")
    print("     never actually parses the date -- this is feature_extraction's job)")
    bad_records = [
        {"cust": "A", "date": "2024-01-01", "amt": "100"},
        {"cust": "B", "date": "not-a-real-date", "amt": "50"},  # slipped through cleaning
    ]
    raised = False
    try:
        extract_rfm(bad_records, customer_id_field="cust",
                    date_field="date", amount_field="amt")
    except ValueError as e:
        raised = True
        msg = str(e)
        print(f"    ValueError raised: {msg[:100]}...")
        ok_has_row = assert_true("row 1" in msg, "error message identifies the row index (row 1)")
        ok_has_cust = assert_true("'B'" in msg, "error message identifies the customer id (B)")
        ok_has_value = assert_true("not-a-real-date" in msg, "error message includes the offending raw value")
    assert raised and ok_has_row and ok_has_cust and ok_has_value


def test_negative_recency_raises_by_default():
    print("\n--- Test 7: reference_date before last transaction -> negative Recency raises ---")
    records = [
        {"cust": "A", "date": "2024-06-01", "amt": "100"},
    ]
    raised = False
    try:
        extract_rfm(records, customer_id_field="cust", date_field="date",
                    amount_field="amt", reference_date="2024-01-01")  # BEFORE the transaction
    except ValueError as e:
        raised = True
        print(f"    ValueError raised: {str(e)[:100]}...")
    ok = assert_true(raised, "ValueError raised for negative Recency by default")
    assert ok


def test_negative_recency_can_be_suppressed():
    print("\n--- Test 8: negative Recency can be explicitly allowed (backtesting use case) ---")
    records = [
        {"cust": "A", "date": "2024-06-01", "amt": "100"},
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        X, customer_ids = extract_rfm(
            records, customer_id_field="cust", date_field="date",
            amount_field="amt", reference_date="2024-01-01",
            raise_on_negative_recency=False
        )
    expected_recency = (datetime(2024, 1, 1) - datetime(2024, 6, 1)).days  # negative
    ok = assert_close(X[0, 0], expected_recency, 1e-9,
                       f"negative Recency computed correctly when suppressed (expected {expected_recency})")
    assert ok



if __name__ == "__main__":
    test_rfm_hand_verified()
    test_lrfm_hand_verified()
    test_single_transaction_customer_has_zero_length()
    test_explicit_reference_date_overrides_default()
    test_empty_records_returns_empty_arrays()
    test_malformed_date_raises_with_row_context()
    test_negative_recency_raises_by_default()
    test_negative_recency_can_be_suppressed()
    print("\nAll feature_extraction tests completed.")