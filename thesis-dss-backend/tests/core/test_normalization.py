"""
Validation checkpoint — clustering/normalization.py

Covers: hand-verified Z-score on a tiny dataset, round-trip inverse
transforms (Z-score and Min-Max), the "global population bounds, not
centroid-set bounds" requirement from Proposal_TA Section 6.1.4, and
the constant-feature edge case (zero std / zero span).
"""

import sys
import os
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.core.clustering.normalization import (
    z_score_normalize,
    z_score_inverse_transform,
    min_max_normalize,
    min_max_inverse_transform,
)


def assert_true(cond, label):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {label}")
    return cond


def assert_close(actual, expected, tol, label):
    actual = np.array(actual, dtype=float)
    expected = np.array(expected, dtype=float)
    diff = np.max(np.abs(actual - expected))
    status = "PASS" if diff < tol else "FAIL"
    print(f"  [{status}] {label}: max|actual-expected| = {diff:.3e} (tol={tol:.1e})")
    return diff < tol


def test_z_score_hand_verified():
    print("\n--- Test 1: z_score_normalize on a hand-computable column ---")
    # Single feature: [2, 4, 4, 4, 5, 5, 7, 9] -> classic textbook example,
    # population mean=5, population std=2 (std dev of this exact set is
    # a commonly cited textbook value).
    X = np.array([[2.0], [4.0], [4.0], [4.0], [5.0], [5.0], [7.0], [9.0]])
    Z, mean, std = z_score_normalize(X)

    ok_mean = assert_close(mean, [5.0], 1e-9, "mean == 5.0")
    ok_std = assert_close(std, [2.0], 1e-9, "population std == 2.0")

    expected_z = (X - 5.0) / 2.0
    ok_z = assert_close(Z, expected_z, 1e-9, "Z matches (x-mean)/std elementwise")

    # Standardized data must itself have mean 0, std 1
    ok_z_mean = assert_close(Z.mean(axis=0), [0.0], 1e-9, "Z has mean 0")
    ok_z_std = assert_close(Z.std(axis=0, ddof=0), [1.0], 1e-9, "Z has std 1")

    assert ok_mean and ok_std and ok_z and ok_z_mean and ok_z_std


def test_z_score_roundtrip():
    print("\n--- Test 2: z_score_normalize -> z_score_inverse_transform round-trip ---")
    rng = np.random.default_rng(42)
    X = rng.uniform(-100, 500, size=(50, 4))  # simulate LRFM-scale magnitudes
    Z, mean, std = z_score_normalize(X)
    X_recovered = z_score_inverse_transform(Z, mean, std)
    ok = assert_close(X_recovered, X, 1e-8, "inverse transform recovers original X")
    assert ok


def test_z_score_constant_feature_no_div_by_zero():
    print("\n--- Test 3: z_score_normalize on a constant-valued feature (std=0) ---")
    X = np.array([[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]])  # column 0 is constant
    Z, mean, std = z_score_normalize(X)
    ok_no_nan = assert_true(not np.any(np.isnan(Z)), "no NaN/inf produced (no div-by-zero)")
    ok_zero_col = assert_true(np.allclose(Z[:, 0], 0.0),
                               "constant column maps to all zeros")
    assert ok_no_nan and ok_zero_col


def test_min_max_hand_verified():
    print("\n--- Test 4: min_max_normalize on a hand-computable column ---")
    X = np.array([[0.0], [5.0], [10.0]])
    X_norm, data_min, data_max = min_max_normalize(X)
    ok_bounds = assert_close([data_min[0], data_max[0]], [0.0, 10.0], 1e-9,
                             "bounds computed as [0, 10]")
    ok_vals = assert_close(X_norm, [[0.0], [0.5], [1.0]], 1e-9,
                            "values scaled to [0, 0.5, 1.0]")
    assert ok_bounds and ok_vals


def test_min_max_external_bounds_population_vs_centroid_set():
    print("\n--- Test 5: min_max_normalize with EXTERNAL (population) bounds ---")
    print("    (Proposal 6.1.4: centroid bounds must come from the full")
    print("     100k-row population, not from the small centroid set itself)")
    # Simulate: full population Monetary ranges [0, 1000], but the small
    # set of centroids being scaled only ranges [400, 600] internally.
    centroids = np.array([[400.0], [500.0], [600.0]])
    population_min = np.array([0.0])
    population_max = np.array([1000.0])

    scaled_correct, dmin, dmax = min_max_normalize(
        centroids, data_min=population_min, data_max=population_max
    )
    scaled_wrong, _, _ = min_max_normalize(centroids)  # bounds from centroids themselves

    ok_correct = assert_close(scaled_correct, [[0.4], [0.5], [0.6]], 1e-9,
                               "with population bounds: centroids land near the middle of [0,1]")
    ok_wrong_differs = assert_true(
        not np.allclose(scaled_wrong, scaled_correct),
        "self-bounds (WRONG usage) gives a different, distorted result -- "
        "confirms passing explicit bounds actually matters"
    )
    assert ok_correct and ok_wrong_differs


def test_min_max_roundtrip():
    print("\n--- Test 6: min_max_normalize -> min_max_inverse_transform round-trip ---")
    rng = np.random.default_rng(7)
    X = rng.uniform(0, 1000, size=(20, 3))
    X_norm, data_min, data_max = min_max_normalize(X)
    X_recovered = min_max_inverse_transform(X_norm, data_min, data_max)
    ok = assert_close(X_recovered, X, 1e-8, "inverse transform recovers original X")
    assert ok


def test_min_max_constant_feature_no_div_by_zero():
    print("\n--- Test 7: min_max_normalize on a constant-valued feature (span=0) ---")
    X = np.array([[7.0, 1.0], [7.0, 2.0], [7.0, 3.0]])  # column 0 is constant
    X_norm, data_min, data_max = min_max_normalize(X)
    ok_no_nan = assert_true(not np.any(np.isnan(X_norm)), "no NaN/inf produced")
    ok_zero_col = assert_true(np.allclose(X_norm[:, 0], 0.0),
                               "constant column maps to all zeros, not NaN")
    assert ok_no_nan and ok_zero_col


if __name__ == "__main__":
    test_z_score_hand_verified()
    test_z_score_roundtrip()
    test_z_score_constant_feature_no_div_by_zero()
    test_min_max_hand_verified()
    test_min_max_external_bounds_population_vs_centroid_set()
    test_min_max_roundtrip()
    test_min_max_constant_feature_no_div_by_zero()
    print("\nAll normalization tests completed.")