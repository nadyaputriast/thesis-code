"""
Validation checkpoint — clustering/kmeans_pp.py

Test 1: Eq. 6.1 Euclidean distance, hand-verified (3-4-5 triangle).
Test 2: pairwise_sq_distances vectorized form matches brute-force loop.
Test 3: kmeans_pp_init never returns a duplicate point when k <= n and
        distinct points exist; first centroid drawn from X.
Test 4: assign_clusters correctness on a trivial 1D case.
Test 5: compute_centroids basic case + empty-cluster remedy.
Test 6: kmeans_pp_fit recovers well-separated synthetic blobs exactly
        (the standard "is this a real, working K-Means" sanity check --
        if a dataset has 3 obviously separated blobs, ANY competent
        K-Means implementation must recover them with WCSS close to 0
        for k=3, every run, regardless of random init).
"""

import sys
import os
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.core.clustering.kmeans_pp import (
    euclidean_distance,
    pairwise_sq_distances,
    kmeans_pp_init,
    assign_clusters,
    compute_centroids,
    kmeans_pp_fit,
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


def test_euclidean_distance_hand_verified():
    print("\n--- Test 1: euclidean_distance, hand-verified (3-4-5 triangle) ---")
    a = np.array([0.0, 0.0])
    b = np.array([3.0, 4.0])
    d = euclidean_distance(a, b)
    ok = assert_close(d, 5.0, 1e-9, "d((0,0),(3,4)) == 5.0")
    assert ok


def test_pairwise_sq_distances_matches_brute_force():
    print("\n--- Test 2: pairwise_sq_distances vs brute-force nested loop ---")
    rng = np.random.default_rng(0)
    X = rng.uniform(-5, 5, size=(6, 3))
    centroids = rng.uniform(-5, 5, size=(4, 3))

    vectorized = pairwise_sq_distances(X, centroids)

    brute = np.zeros((6, 4))
    for i in range(6):
        for j in range(4):
            diff = X[i] - centroids[j]
            brute[i, j] = np.sum(diff * diff)

    ok = assert_close(vectorized, brute, 1e-9,
                       "vectorized broadcasting matches explicit double loop")
    assert ok


def test_kmeans_pp_init_no_immediate_duplicate_on_distinct_points():
    print("\n--- Test 3: kmeans_pp_init picks distinct points from a distinct dataset ---")
    # 4 well-separated points, k=4 -> should pick all 4 distinct points
    # (D^2 weighting drives probability of an already-chosen point to 0
    # once it's the ONLY closest centroid to itself).
    X = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0], [100.0, 100.0]])
    rng = np.random.default_rng(1)
    centroids = kmeans_pp_init(X, k=4, rng=rng)

    # Every returned centroid should match exactly one row of X, and all
    # 4 rows of X should be covered (no duplicates, since duplicate
    # selection would leave some far-apart point permanently unchosen
    # while D^2 weighting strongly favors it).
    matched_rows = set()
    for c in centroids:
        dists = np.sum((X - c) ** 2, axis=1)
        matched_rows.add(int(np.argmin(dists)))

    ok = assert_true(len(matched_rows) == 4,
                      f"all 4 well-separated points chosen exactly once (got {len(matched_rows)} distinct)")
    assert ok


def test_kmeans_pp_init_first_centroid_from_X():
    print("\n--- Test 4: first centroid is always literally a row of X ---")
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    rng = np.random.default_rng(2)
    centroids = kmeans_pp_init(X, k=2, rng=rng)
    is_row_of_X = any(np.allclose(centroids[0], row) for row in X)
    ok = assert_true(is_row_of_X, "centroids[0] exactly matches some row of X")
    assert ok


def test_assign_clusters_trivial_1d():
    print("\n--- Test 5: assign_clusters on a trivial 1D case ---")
    X = np.array([[0.0], [1.0], [9.0], [10.0]])
    centroids = np.array([[0.5], [9.5]])
    labels, sq_dist = assign_clusters(X, centroids)
    ok_labels = assert_true(list(labels) == [0, 0, 1, 1],
                             f"labels == [0,0,1,1] (got {list(labels)})")
    ok_dist = assert_close(sq_dist, [0.25, 0.25, 0.25, 0.25], 1e-9,
                            "squared distances all 0.25 (|x-centroid|=0.5)")
    assert ok_labels and ok_dist


def test_compute_centroids_basic():
    print("\n--- Test 6: compute_centroids on a simple 2-cluster case ---")
    X = np.array([[0.0], [2.0], [10.0], [12.0]])
    labels = np.array([0, 0, 1, 1])
    centroids = compute_centroids(X, labels, k=2)
    ok = assert_close(centroids, [[1.0], [11.0]], 1e-9,
                       "cluster means == [1.0, 11.0]")
    assert ok


def test_compute_centroids_empty_cluster_remedy():
    print("\n--- Test 7: compute_centroids handles an empty cluster (k=3, only 2 used) ---")
    X = np.array([[0.0], [1.0], [100.0]])
    labels = np.array([0, 0, 1])  # cluster 2 has zero points assigned
    centroids = compute_centroids(X, labels, k=3)

    ok_no_nan = assert_true(not np.any(np.isnan(centroids)), "no NaN produced for empty cluster")
    # Farthest point from the nearest filled centroid should be handed
    # to the empty cluster. Filled centroids: cluster0=0.5, cluster1=100.
    # Distances: pt(0)->nearest filled=0.5 (0.25 sq), pt(1)->0.5(0.25 sq),
    # pt(100)->100(0 sq, it IS cluster 1's centroid... but cluster1 has 1
    # point so its own distance to itself is 0). The farthest point from
    # its nearest filled centroid among all points is either 0 or 1 (tie),
    # so the empty cluster 2 should be assigned point 0 or point 1's value.
    assigned_val = float(centroids[2, 0])
    ok_reasonable = assert_true(
        assigned_val in (0.0, 1.0),
        f"empty cluster centroid reassigned to one of the existing data points (got {assigned_val})"
    )
    assert ok_no_nan and ok_reasonable


def test_kmeans_pp_fit_recovers_separable_blobs():
    print("\n--- Test 8: kmeans_pp_fit recovers 3 well-separated synthetic blobs ---")
    rng = np.random.default_rng(123)
    centers_true = np.array([[0.0, 0.0], [50.0, 0.0], [25.0, 50.0]])
    blob = rng.normal(scale=1.0, size=(30, 2))
    X = np.vstack([
        centers_true[0] + blob[0:10],
        centers_true[1] + blob[10:20],
        centers_true[2] + blob[20:30],
    ])

    centroids, labels, wcss, n_iter = kmeans_pp_fit(
        X, k=3, max_iter=100, tol=1e-6, n_init=5, random_state=42
    )

    # Each true center must be close to exactly one recovered centroid
    # (order of cluster labels is arbitrary, so match by nearest centroid).
    all_matched = True
    for center in centers_true:
        dists = np.sqrt(np.sum((centroids - center) ** 2, axis=1))
        closest = np.min(dists)
        ok = assert_true(closest < 2.0,
                          f"true center {center} matched by a recovered centroid "
                          f"within distance {closest:.3f} (< 2.0)")
        all_matched = all_matched and ok

    ok_wcss_small = assert_true(
        wcss < 60.0,  # ~2 * n_samples * variance(=1) as a loose sanity bound
        f"WCSS is small for well-separated blobs (got {wcss:.2f})"
    )
    ok_converged = assert_true(n_iter < 100, f"converged before max_iter (took {n_iter} iters)")

    assert all_matched and ok_wcss_small and ok_converged


if __name__ == "__main__":
    test_euclidean_distance_hand_verified()
    test_pairwise_sq_distances_matches_brute_force()
    test_kmeans_pp_init_no_immediate_duplicate_on_distinct_points()
    test_kmeans_pp_init_first_centroid_from_X()
    test_assign_clusters_trivial_1d()
    test_compute_centroids_basic()
    test_compute_centroids_empty_cluster_remedy()
    test_kmeans_pp_fit_recovers_separable_blobs()
    print("\nAll kmeans_pp tests completed.")