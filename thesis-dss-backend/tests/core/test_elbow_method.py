"""
Validation checkpoint — clustering/elbow_method.py
"""

import sys
import os
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.core.clustering.elbow_method import (
    compute_wcss,
    compute_kmax,
    run_elbow_search,
    detect_elbow_point,
)
from app.core.clustering.kmeans_pp import assign_clusters


def assert_true(cond, label):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {label}")
    return cond


def assert_close(actual, expected, tol, label):
    diff = abs(float(actual) - float(expected))
    status = "PASS" if diff < tol else "FAIL"
    print(f"  [{status}] {label}: |actual-expected| = {diff:.3e} (tol={tol:.1e})")
    return diff < tol


def test_compute_wcss_hand_verified():
    print("\n--- Test 1: compute_wcss (Eq. 6.2), hand-verified ---")
    X = np.array([[0.0], [2.0], [10.0], [8.0]])
    centroids = np.array([[1.0], [9.0]])
    labels, sq_dist = assign_clusters(X, centroids)
    # Expected: point 0 -> centroid0, sq_dist=(0-1)^2=1
    #           point 1 -> centroid0, sq_dist=(2-1)^2=1
    #           point 2 -> centroid1, sq_dist=(10-9)^2=1
    #           point 3 -> centroid1, sq_dist=(8-9)^2=1
    # WCSS = 1+1+1+1 = 4
    wcss = compute_wcss(sq_dist)
    ok = assert_close(wcss, 4.0, 1e-9, "WCSS == 4.0")
    assert ok


def test_compute_kmax_hand_verified():
    print("\n--- Test 2: compute_kmax (Shi et al. 2021), hand-verified + hard cap ---")
    # sqrt(9)+1 = 4
    ok1 = assert_true(compute_kmax(9) == 4, f"compute_kmax(9) == 4 (got {compute_kmax(9)})")
    # sqrt(1)+1 = 2
    ok2 = assert_true(compute_kmax(1) == 2, f"compute_kmax(1) == 2 (got {compute_kmax(1)})")
    # sqrt(100000)+1 =~ 317.2 -> floor+1=317, but hard-capped at 10
    # (this is the proposal's actual working range: 3<=k<=10)
    ok3 = assert_true(compute_kmax(100_000) == 10,
                       f"compute_kmax(100000) == 10 (hard-capped, got {compute_kmax(100_000)})")
    # uncapped check
    ok4 = assert_true(compute_kmax(100_000, hard_cap=10_000) == 317,
                       f"uncapped compute_kmax(100000) == 317 (got {compute_kmax(100_000, hard_cap=10_000)})")
    assert ok1 and ok2 and ok3 and ok4


def test_run_elbow_search_wcss_decreases_with_k():
    print("\n--- Test 3: run_elbow_search — WCSS must be non-increasing as k grows ---")
    print("    (adding more clusters can only reduce or maintain WCSS, never increase it)")
    rng = np.random.default_rng(5)
    # 4 well-separated blobs so k=3..6 all have a clean geometric answer.
    centers = np.array([[0.0, 0.0], [30.0, 0.0], [0.0, 30.0], [30.0, 30.0]])
    blobs = [rng.normal(scale=0.5, size=(15, 2)) + c for c in centers]
    X = np.vstack(blobs)

    results = run_elbow_search(X, k_min=3, k_max=6, n_init=3, random_state=1)

    wcss_values = [r["wcss"] for r in results]
    non_increasing = all(wcss_values[i] >= wcss_values[i + 1] - 1e-6
                          for i in range(len(wcss_values) - 1))
    ok1 = assert_true(non_increasing, f"WCSS non-increasing across k=3..6: {wcss_values}")
    ok2 = assert_true(len(results) == 4, f"4 results returned for k=3..6 (got {len(results)})")
    ok3 = assert_true([r["k"] for r in results] == [3, 4, 5, 6], "k values in order 3,4,5,6")
    assert ok1 and ok2 and ok3


def test_detect_elbow_point_clear_knee():
    print("\n--- Test 4: detect_elbow_point on a hand-constructed clear knee ---")
    # Steep drop from k=1->3, then near-flat from k=3 onward.
    # The clearest visual "elbow" here is k=3.
    k_values = np.array([1, 2, 3, 4, 5, 6])
    wcss_values = np.array([100.0, 40.0, 12.0, 10.0, 8.5, 7.5])
    elbow = detect_elbow_point(k_values, wcss_values)
    print(f"    curve: k={list(k_values)}, wcss={list(wcss_values)} -> detected elbow k={elbow}")
    ok = assert_true(elbow == 3, f"detected elbow k == 3 (got {elbow})")
    assert ok


def test_detect_elbow_point_perfectly_linear_has_no_strong_preference():
    print("\n--- Test 5: detect_elbow_point on a perfectly linear WCSS decline ---")
    print("    (no real elbow exists; every interior point is equidistant from the chord")
    print("     for evenly-spaced points on a straight line, so behavior should be stable")
    print("     -- not crash, not raise -- rather than meaningful 'detection')")
    k_values = np.array([1, 2, 3, 4, 5])
    wcss_values = np.array([50.0, 40.0, 30.0, 20.0, 10.0])  # exactly linear
    elbow = detect_elbow_point(k_values, wcss_values)
    ok = assert_true(elbow in k_values, f"returns a valid k from the input range (got {elbow})")
    assert ok


def test_detect_elbow_point_flat_curve_degenerate_case():
    print("\n--- Test 6: detect_elbow_point on a flat (constant WCSS) curve ---")
    print("    Note: k still varies along the chord even though WCSS doesn't, so this")
    print("    is NOT the fully-degenerate chord_len~0 case (that needs BOTH axes flat).")
    print("    Every interior point sits exactly ON the chord (distance 0), so it's a")
    print("    tie -- np.argmax breaks ties toward the first interior point, i.e. the")
    print("    smallest INTERIOR k (endpoints k_min/k_max are never eligible as 'the elbow').")
    k_values = np.array([3, 4, 5, 6])
    wcss_values = np.array([20.0, 20.0, 20.0, 20.0])
    elbow = detect_elbow_point(k_values, wcss_values)
    ok = assert_true(elbow == 4,
                      f"tie among flat interior points resolves to smallest interior k=4 (got {elbow})")
    assert ok


def test_detect_elbow_point_fully_degenerate_single_point_curve():
    print("\n--- Test 6b: detect_elbow_point when BOTH k and WCSS are constant ---")
    print("    (this IS the fully-degenerate chord_len~0 branch: falls back to k_values[0])")
    k_values = np.array([5, 5, 5])
    wcss_values = np.array([20.0, 20.0, 20.0])
    elbow = detect_elbow_point(k_values, wcss_values)
    ok = assert_true(elbow == 5, f"fully degenerate case returns k_values[0]=5 (got {elbow})")
    assert ok


def test_detect_elbow_point_requires_at_least_3_points():
    print("\n--- Test 7: detect_elbow_point rejects fewer than 3 points ---")
    raised = False
    try:
        detect_elbow_point(np.array([3, 4]), np.array([10.0, 5.0]))
    except ValueError as e:
        raised = True
        print(f"    ValueError raised: {e}")
    ok = assert_true(raised, "ValueError raised for < 3 points")
    assert ok


if __name__ == "__main__":
    test_compute_wcss_hand_verified()
    test_compute_kmax_hand_verified()
    test_run_elbow_search_wcss_decreases_with_k()
    test_detect_elbow_point_clear_knee()
    test_detect_elbow_point_perfectly_linear_has_no_strong_preference()
    test_detect_elbow_point_flat_curve_degenerate_case()
    test_detect_elbow_point_fully_degenerate_single_point_curve()
    test_detect_elbow_point_requires_at_least_3_points()
    print("\nAll elbow_method tests completed.")