"""
Implements:
    numerical_gradient(f, x, epsilon=1e-6) -> grad

This module computes an approximate gradient of an arbitrary scalar
objective function f: R^n -> R, since the FAHP objective J (Eq. 6.13 /
6.12 in the proposal — the logarithmic least-squares error term) is
not hand-differentiated symbolically. SLSQP needs grad(J) at every
iteration of the master loop (Phase 5), so this function is called
once per outer iteration (and again for the post-step gradient).
"""

import numpy as np


def numerical_gradient(f, x, epsilon=1e-6):
    """
    Approximate the gradient of f at point x using central differences.

    For each dimension i:
        d f/d x_i (x) ~= [f(x + eps*e_i) - f(x - eps*e_i)] / (2*eps)

    where e_i is the i-th standard basis vector (a vector of zeros with
    a 1 in position i).

    Parameters
    ----------
    f : callable
        Scalar objective function. Must accept a 1-D array-like of
        length n and return a single float. f is NOT assumed to be
        analytically differentiable — it is treated as a black box,
        which is why central differences (rather than, say, automatic
        differentiation) is the appropriate tool here.
    x : array-like, shape (n,)
        Point at which to evaluate the gradient.
    epsilon : float, optional (default 1e-6)
        Step size for the central difference. See module-level note
        below on the epsilon tradeoff; 1e-6 is the value locked in
        after the tuning sweep described in the roadmap (Phase 2.1).

    Returns
    -------
    grad : np.ndarray, shape (n,)
        Approximate gradient vector, same length as x.

    Notes on epsilon tuning
    ------------------------
    - epsilon too SMALL (e.g. 1e-8 or below): f(x+eps) and f(x-eps) become
      so close in value that floating-point subtraction cancels out real
      precision, leaving mostly rounding noise in the numerator. This is
      "subtractive cancellation" — the classic central-difference failure
      mode at small step sizes.
    - epsilon too LARGE (e.g. 1e-2 or above): the finite-difference
      quotient stops approximating the *local* slope and starts picking
      up curvature from further away (truncation error), biasing the
      gradient — especially bad near the steep log() terms in J.
    - 1e-6 sits in the standard "sweet spot" range for double-precision
      (float64) central differences: small enough to track local slope
      accurately, large enough to stay well above machine-epsilon noise
      (~1e-16) relative to typical weight magnitudes here (weights are
      O(0.1) to O(1) by construction, since they are FAHP priority
      weights bounded via the Eq. 6.13 constraints).
    """
    x = np.array(x, dtype=float)
    n = x.shape[0]
    grad = np.zeros(n, dtype=float)

    for i in range(n):
        e_i = np.zeros(n, dtype=float)
        e_i[i] = 1.0

        x_plus = x + epsilon * e_i
        x_minus = x - epsilon * e_i

        f_plus = f(x_plus)
        f_minus = f(x_minus)

        grad[i] = (f_plus - f_minus) / (2.0 * epsilon)

    return grad