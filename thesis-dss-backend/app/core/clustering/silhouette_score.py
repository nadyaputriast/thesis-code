from typing import Optional
import numpy as np

_MAX_BLOCK_ELEMENTS = 4_000_000
DEFAULT_SILHOUETTE_SAMPLE_SIZE = 10_000

def _row_dist_sums(A: np.ndarray, B: np.ndarray, max_elems: int = _MAX_BLOCK_ELEMENTS) -> np.ndarray:
    """
    For every row a in A, sum of Euclidean distances to every row of B.

    Uses the BLAS identity ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b. The old
    version built a (block, n_b, d) difference tensor; at 4M elements that
    is a 32 MB temporary per block, and this function is called once per
    cluster pair. The identity reuses a single (block, n_b) buffer and
    offloads the heavy work to matrix multiplication.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)

    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(
            f"A and B must be 2D; got shapes {A.shape} and {B.shape}."
        )
    if A.shape[1] != B.shape[1]:
        raise ValueError(
            f"A and B must have same feature count; got {A.shape[1]} "
            f"and {B.shape[1]}."
        )

    n_a = A.shape[0]
    n_b = B.shape[0]

    # Fixed-memory block size: guarantee block * n_b <= max_elems.
    block = max(1, max_elems // max(1, n_b))

    b_sq = np.einsum("ij,ij->i", B, B)[np.newaxis, :]
    sums = np.empty(n_a, dtype=float)
    for start in range(0, n_a, block):
        end = min(start + block, n_a)
        a_block = A[start:end]
        a_sq = np.einsum("ij,ij->i", a_block, a_block)[:, np.newaxis]

        sq = a_block @ B.T
        sq *= -2.0
        sq += a_sq
        sq += b_sq
        np.maximum(sq, 0.0, out=sq)
        # sqrt is monotonic; clip above guarantees no NaN.
        sums[start:end] = np.sqrt(sq).sum(axis=1)

    return sums

def silhouette_samples(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    n_samples = X.shape[0]
    unique_labels = np.unique(labels)
    
    if len(unique_labels) < 2:
        raise ValueError(
			"silhouette_samples requires at least 2 distinct clusters "
            f"(got {len(unique_labels)}). Silhouette is undefined for a "
            "single cluster -- there is no 'nearest other cluster' b(i) "
            "to compare against."
		)
        
    cluster_indices = {c: np.where(labels == c)[0] for c in unique_labels}
    cluster_points = {c: X[idx] for c, idx in cluster_indices.items()}
    
    s = np.zeros(n_samples, dtype=float)
    
    for c in unique_labels:
        idx_c = cluster_indices[c]
        points_c = cluster_points[c]
        n_c = len(idx_c)
        
        # a(i): mean distance to other points in the same cluster
        if n_c == 1:
            a_i = np.zeros(1, dtype=float)
        else:
            row_sums = _row_dist_sums(points_c, points_c)
            a_i = row_sums / (n_c - 1)
        
        # b(i): mean distance to every other cluster, take the min
        b_i = np.full(n_c, np.inf, dtype=float)
        for other_c in unique_labels:
            if other_c == c:
                continue
            points_other = cluster_points[other_c]
            row_sums = _row_dist_sums(points_c, points_other)
            mean_dist_to_other = row_sums / len(points_other)
            b_i = np.minimum(b_i, mean_dist_to_other)
        
        denom = np.maximum(a_i, b_i)
        # denom == 0 only when a_i==b_i==0, i.e. i is at the exact same
        # coordinates as its own cluster mates AND the nearest other
        # cluster's points -- a fully degenerate tie. Silhouette is conventionally 0 in that case (no separation signal either way)
        denom_safe = np.where(denom == 0.0, 1.0, denom)
        s_c = np.where(denom == 0.0, 0.0, (b_i - a_i) / denom_safe)
        
        if n_c == 1:
            s_c = np.zeros(1, dtype=float)

        s[idx_c] = s_c
        
    return s

def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(silhouette_samples(X, labels)))

def silhouette_estimate(
    X: np.ndarray,
    labels: np.ndarray,
    sample_size: Optional[int] = DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    random_state: Optional[int] = 42,
) -> dict:
    """
    Silhouette score with a deterministic, stratified sample cap.

    Silhouette is O(n^2) in memory traffic and time. At 9,000 customers a
    single evaluation already touches ~81M pairwise distances; at 50,000
    it becomes minutes per call, and the pipeline computes it twice (RFM
    and LRFM). Above `sample_size`, this evaluates on a stratified sample
    and reports `sampled=True` so the caller can disclose it.

    Returns
    -------
    {"score": float, "sampled": bool, "n_samples": int, "sample_size": int | None}
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    n_samples = int(X.shape[0])

    if sample_size is None or n_samples <= sample_size:
        return {
            "score": silhouette_score(X, labels),
            "sampled": False,
            "n_samples": n_samples,
            "sample_size": None,
        }

    rng = np.random.default_rng(random_state)
    unique_labels = np.unique(labels)
    if sample_size < len(unique_labels) * 2:
        # Not enough budget to give every cluster at least 2 points; fall
        # back to the exact computation instead of returning garbage.
        return {
            "score": silhouette_score(X, labels),
            "sampled": False,
            "n_samples": n_samples,
            "sample_size": None,
        }

    frac = sample_size / n_samples
    chosen = []
    for label in unique_labels:
        idx = np.flatnonzero(labels == label)
        take = min(max(2, int(round(len(idx) * frac))), len(idx))
        chosen.append(rng.choice(idx, size=take, replace=False))

    subset_idx = np.sort(np.concatenate(chosen))
    return {
        "score": silhouette_score(X[subset_idx], labels[subset_idx]),
        "sampled": True,
        "n_samples": n_samples,
        "sample_size": int(len(subset_idx)),
    }