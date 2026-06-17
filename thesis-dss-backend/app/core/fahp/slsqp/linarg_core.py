"""
Implements, entirely from scratch:
    1.1  lu_decompose(A)                  -> L, U, P
    1.2  forward_substitution(L, b)       -> y
         back_substitution(U, y)          -> x
    1.3  solve_linear_system(A, b)        -> x   (Ax = b)
"""

import numpy as np

def lu_decompose(A):
    """
    LU decomposition with partial pivoting: PA = LU.

    Parameters
    A : array-like, shape (n, n)
        Square matrix to decompose. Used only as a numeric container;
        no numpy.linalg call is made on it.

    Returns
    L : np.ndarray, shape (n, n)
        Lower-triangular matrix with unit diagonal.
    U : np.ndarray, shape (n, n)
        Upper-triangular matrix.
    P : np.ndarray, shape (n, n)
        Permutation matrix such that P @ A == L @ U (up to floating point).

    Notes
    Algorithm (Gaussian elimination with partial pivoting):
        For each pivot column k = 0 .. n-1:
            1. Find the row r >= k with the largest |U[r, k]| (partial pivot).
            2. Swap rows k and r in U (and record the swap in P).
            3. Swap the already-computed multipliers in L for rows k and r
               (only the columns < k, since those are the only entries
               filled in so far).
            4. Eliminate entries below the pivot: for each row i > k,
               multiplier = U[i, k] / U[k, k]; store it in L[i, k];
               subtract multiplier * (pivot row) from row i.

    Raises ValueError
        If A is not square, or a (numerically) singular matrix is
        encountered (pivot ~ 0 after searching all candidate rows).
    """
    A = np.array(A, dtype=float)
    n, m = A.shape
    if n != m:
        raise ValueError(f"lu_decompose requires a square matrix, got shape {A.shape}")

    U = A.copy()
    L = np.zeros((n, n), dtype=float)
    P = np.eye(n, dtype=float)

    for k in range(n):
        # 1. partial pivot: find row with largest absolute value in column k, searching only rows k..n-1 (rows above are already finalized)
        pivot_row = k
        pivot_val = abs(U[k, k])
        for i in range(k + 1, n):
            if abs(U[i, k]) > pivot_val:
                pivot_val = abs(U[i, k])
                pivot_row = i

        if pivot_val < 1e-14:
            raise ValueError(
                f"Matrix is singular (or numerically singular) at column {k}: "
                f"largest available pivot magnitude is {pivot_val:.3e}"
            )

        # 2. swap rows k and pivot_row in U, and record it in P
        if pivot_row != k:
            U[[k, pivot_row], :] = U[[pivot_row, k], :]
            P[[k, pivot_row], :] = P[[pivot_row, k], :]
            # 3. swap already-computed L multipliers for these two rows (only columns < k are populated at this point)
            if k > 0:
                L[[k, pivot_row], 0:k] = L[[pivot_row, k], 0:k]

        # 4. eliminate below the pivot
        pivot = U[k, k]
        for i in range(k + 1, n):
            multiplier = U[i, k] / pivot
            L[i, k] = multiplier
            U[i, k:] = U[i, k:] - multiplier * U[k, k:]

    for k in range(n):
        L[k, k] = 1.0

    return L, U, P


def forward_substitution(L, b):
    """
    Solve L y = b for y, where L is lower-triangular with unit diagonal.

    Parameters
    L : array-like, shape (n, n)
    b : array-like, shape (n,)

    Returns
    y : np.ndarray, shape (n,)
    """

    L = np.array(L, dtype=float)
    b = np.array(b, dtype=float)
    n = L.shape[0]
    y = np.zeros(n, dtype=float)

    for i in range(n):
        y[i] = (b[i] - np.dot(L[i, :i], y[:i])) / L[i, i]
        
    return y


def back_substitution(U, y):
    """
    Solve U x = y for x, where U is upper-triangular.

    Parameters
    U : array-like, shape (n, n)
    y : array-like, shape (n,)

    Returns
    x : np.ndarray, shape (n,)
    """
    U = np.array(U, dtype=float)
    y = np.array(y, dtype=float)
    n = U.shape[0]
    x = np.zeros(n, dtype=float)

    for i in range(n - 1, -1, -1):
        if abs(U[i, i]) < 1e-14:
            raise ValueError(f"Zero pivot in back_substitution at row {i}")
        x[i] = (y[i] - np.dot(U[i, i+1:], x[i+1:])) / U[i, i]
        
    return x

def solve_linear_system(A, b):
    """
    Solve A x = b via LU decomposition with partial pivoting.

    Pipeline: PA = LU  =>  A x = b  =>  PA x = Pb  =>  LU x = Pb
              Let y = U x. Solve L y = P b (forward substitution),
              then solve U x = y (back substitution).

    Parameters
    A : array-like, shape (n, n)
    b : array-like, shape (n,)

    Returns
    x : np.ndarray, shape (n,)
        Solution vector such that A @ x ≈ b.
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    L, U, P = lu_decompose(A)
    Pb = P @ b  # plain matrix-vector product (elementwise/dot), not np.linalg
    y = forward_substitution(L, Pb)
    x = back_substitution(U, y)
    return x