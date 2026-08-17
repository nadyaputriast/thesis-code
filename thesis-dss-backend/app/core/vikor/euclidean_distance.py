import numpy as np

def compute_normalized_euclidean(V: np.ndarray, C: np.ndarray) -> np.ndarray:
    """
    Compute Euclidean distance normalized by sqrt(n) between target vectors and a cluster centroid.
    V: Target ideal strategy vectors (m x n)
    C: Cluster centroid empirical data (1 x n) or (n,)
    Returns: D_norm array of size (m,)
    """
    V = np.asarray(V, dtype=float)
    C = np.asarray(C, dtype=float)
    
    if V.ndim != 2:
        raise ValueError("Target vectors V must be a 2D array")
        
    n = V.shape[1]
    
    # Eq 6.23: d(Vi, Cc)
    diff_sq = (V - C)**2
    sum_sq = np.sum(diff_sq, axis=1)
    euclidean_dist = np.sqrt(sum_sq)
    
    # Eq 6.24: Dnorm(Vi, Cc)
    D_norm = euclidean_dist / np.sqrt(n)
    
    return D_norm