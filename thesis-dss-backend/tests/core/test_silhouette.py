"""
Validation checkpoint — clustering/silhouette_score.py

Test 1 hand-derivation (worked by hand, not just asserted):
    Cluster A = {0, 1} ; Cluster B = {10, 11}   (1D points)

    point 0: a(0)=|0-1|=1 ; b(0)=mean(|0-10|,|0-11|)=mean(10,11)=10.5
             s(0)=(10.5-1)/max(1,10.5)=9.5/10.5=0.904761904762
    point 1: a(1)=|1-0|=1 ; b(1)=mean(|1-10|,|1-11|)=mean(9,10)=9.5
             s(1)=(9.5-1)/9.5=8.5/9.5=0.894736842105
    point10: a(10)=|10-11|=1 ; b(10)=mean(|10-0|,|10-1|)=mean(10,9)=9.5
             s(10)=(9.5-1)/9.5=0.894736842105
    point11: a(11)=|11-10|=1 ; b(11)=mean(|11-0|,|11-1|)=mean(11,10)=10.5
             s(11)=(10.5-1)/10.5=0.904761904762

    mean silhouette = (0.904761904762*2 + 0.894736842105*2) / 4
                     = 0.899749373434

Test 2 hand-derivation (singleton-cluster convention):
    Cluster A = {0} (singleton) ; Cluster B = {10, 11}

    point 0 (singleton): a(0)=0 (convention) ; b(0)=mean(10,11)=10.5
             s(0)=(10.5-0)/max(0,10.5)=1.0
    point10: a(10)=1 ; b(10)=|10-0|=10 ; s(10)=(10-1)/10=0.9
    point11: a(11)=1 ; b(11)=|11-0|=11 ; s(11)=(11-1)/11=0.909090909091

    mean silhouette = (1.0+0.9+0.909090909091)/3 = 0.936363636364
"""

import sys
import os
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.core.clustering.silhouette_score import silhouette_samples, silhouette_score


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


def test_hand_verified_4_point_example():
    print("\n--- Test 1: fully hand-derived 4-point example (see module docstring) ---")
    X = np.array([[0.0], [1.0], [10.0], [11.0]])
    labels = np.array([0, 0, 1, 1])

    s = silhouette_samples(X, labels)
    expected_s = np.array([0.904761904762, 0.894736842105, 0.894736842105, 0.904761904762])
    ok1 = assert_close(s, expected_s, 1e-9, "per-sample s(i) matches hand derivation")

    mean_s = silhouette_score(X, labels)
    ok2 = assert_close(mean_s, 0.899749373434, 1e-9, "mean silhouette matches hand derivation")

    assert ok1 and ok2


def test_singleton_cluster_convention():
    print("\n--- Test 2: singleton-cluster convention (sklearn: s(i)=0) ---")
    X = np.array([[0.0], [10.0], [11.0]])
    labels = np.array([0, 1, 1])  # cluster 0 has exactly 1 member

    # A singleton has no in-cluster distance a(i), so its silhouette is
    # UNDEFINED. sklearn defines it as 0, and silhouette_samples() follows
    # that convention. (Previously this test expected 1.0 while the
    # implementation returned 0.0 -- the test was wrong, not the code.)
    s = silhouette_samples(X, labels)
    expected_s = np.array([0.0, 0.9, 0.909090909091])
    ok1 = assert_close(s, expected_s, 1e-9, "per-sample s(i) matches hand derivation")

    mean_s = silhouette_score(X, labels)
    expected_mean = float(np.mean(expected_s))
    ok2 = assert_close(mean_s, expected_mean, 1e-9, "mean silhouette matches hand derivation")

    assert ok1 and ok2


def test_well_separated_blobs_near_perfect_score():
    print("\n--- Test 3: well-separated, tight blobs -> silhouette close to 1.0 ---")
    rng = np.random.default_rng(0)
    blob_a = rng.normal(loc=[0.0, 0.0], scale=0.01, size=(20, 2))
    blob_b = rng.normal(loc=[100.0, 0.0], scale=0.01, size=(20, 2))
    X = np.vstack([blob_a, blob_b])
    labels = np.array([0] * 20 + [1] * 20)

    mean_s = silhouette_score(X, labels)
    ok = assert_true(mean_s > 0.99, f"near-perfect separation gives silhouette > 0.99 (got {mean_s:.6f})")
    assert ok


def test_overlapping_clusters_near_zero_score():
    print("\n--- Test 4: two fully overlapping (identical-distribution) clusters -> silhouette near 0 ---")
    rng = np.random.default_rng(1)
    X = rng.normal(loc=[0.0, 0.0], scale=1.0, size=(200, 2))
    labels = rng.integers(0, 2, size=200)  # arbitrary/random split of the SAME distribution

    mean_s = silhouette_score(X, labels)
    ok = assert_true(abs(mean_s) < 0.15,
                      f"arbitrary split of one distribution gives silhouette near 0 (got {mean_s:.4f})")
    assert ok


def test_single_cluster_raises():
    print("\n--- Test 5: silhouette is undefined for a single cluster -> raises ValueError ---")
    X = np.array([[0.0], [1.0], [2.0]])
    labels = np.array([0, 0, 0])
    raised = False
    try:
        silhouette_samples(X, labels)
    except ValueError as e:
        raised = True
        print(f"    ValueError raised: {e}")
    ok = assert_true(raised, "ValueError raised for a single cluster")
    assert ok


def test_score_bounded_in_valid_range():
    print("\n--- Test 6: silhouette values always lie within [-1, 1] ---")
    rng = np.random.default_rng(3)
    X = rng.uniform(-50, 50, size=(60, 3))
    labels = rng.integers(0, 4, size=60)
    s = silhouette_samples(X, labels)
    ok = assert_true(np.all(s >= -1.0 - 1e-9) and np.all(s <= 1.0 + 1e-9),
                      f"all s(i) in [-1,1] (min={s.min():.4f}, max={s.max():.4f})")
    assert ok


if __name__ == "__main__":
    test_hand_verified_4_point_example()
    test_singleton_cluster_convention()
    test_well_separated_blobs_near_perfect_score()
    test_overlapping_clusters_near_zero_score()
    test_single_cluster_raises()
    test_score_bounded_in_valid_range()
    print("\nAll silhouette_score tests completed.")