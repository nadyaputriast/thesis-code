# SLSQP From-Scratch Implementation Roadmap
### Context: Modified Fuzzy LLSM weight extraction (Wang et al., 2008) for FAHP

> **Implementation status: complete.** The plan below is retained as the methodological specification and design rationale. The implementation lives in `app/core/fahp/slsqp/`:
>
> | Phase | Implementation file | Primary test |
> | --- | --- | --- |
> | 1 — Linear algebra | `linarg_core.py` | `tests/core/test_slsqp_linarg.py` |
> | 2 — Gradient + BFGS | `gradient.py`, `bfgs.py` | `tests/core/test_slsqp_optimizer_backbone.py` |
> | 3 — QP subproblem | `qp_subproblem.py` | `tests/core/test_slsqp_qp_subproblem.py` |
> | 4 — Line search | `line_search.py` | `tests/core/test_slsqp_line_search.py` |
> | 5 — Master loop | `solver.py` | `tests/core/test_slsqp_solver.py` |
> | 6 — Validation | `solver.py` + TFN data | `tests/core/test_slsqp_phase6_real_data.py` (manual script) |
>
> Implementation notes:
> - The actual `solve_qp_subproblem` signature is `(B, grad, x, constraints, active_ineq=None)` and it uses `solve_equality_qp(B, grad, A, b)` for the KKT system; all Eq. 6.14 constraints are linear.
> - The line search implements two modes: pure Armijo (without `constraints`) and a quadratic penalty merit function for constraint violations. This is the simplification described in Phase 4, not the Han-Powell L1 merit function.
> - The implementation does not use `numpy.linalg`, `scipy`, or any other optimization library; NumPy is used only as an array container and for elementwise operations.
> - Run the automated tests with `python -m pytest tests/core/test_slsqp_*.py` from `thesis-dss-backend/`. `test_slsqp_phase6_real_data.py` is a manual validation script, not an automated test.

This document is a self-contained reference for implementing a **simplified, from-scratch SLSQP solver** to optimize the objective function in Equation 6.13 (Wang et al.'s Modified Fuzzy LLSM), subject to the 5 constraints in Equation 6.14. It is structured so it can be handed directly to an AI assistant or used as a personal checklist, with clear inputs/outputs at each stage.

**Constraint on scope:** This is *not* a general-purpose, industrial-strength SLSQP. It is scoped specifically to a small problem (n = number of criteria/subcriteria being compared, typically 3–8), so simplifications that would be invalid for large-scale problems are acceptable here.

**Library policy:** NumPy is allowed only as an array container (`np.array`, indexing, basic elementwise arithmetic). No `numpy.linalg`, no `scipy.optimize`, no other optimization/linear-algebra libraries. All linear algebra (solving systems, decompositions) must be hand-implemented.

---

## 0. Problem Definition (fixed, do not change)

**Objective function** (Eq. 6.13 — minimize total logarithmic squared error):

```
J(w) = Σ_i Σ_{j≠i} [
    (ln(wL_i) - ln(wU_j) - ln(l_ij))^2 +
    (ln(wM_i) - ln(wM_j) - ln(m_ij))^2 +
    (ln(wU_i) - ln(wL_j) - ln(u_ij))^2
]
```

**Decision variables:** `w = [wL_1..wL_n, wM_1..wM_n, wU_1..wU_n]` → length `3n`.

**Constraints** (Eq. 6.14, for all i):
1. `wL_i + Σ_{j≠i} wU_j ≥ 1` (inequality)
2. `wU_i + Σ_{j≠i} wL_j ≤ 1` (inequality)
3. `Σ_j wM_j = 1` (equality)
4. `Σ_i (wL_i + wU_i) = 2` (equality)
5. `wU_i ≥ wM_i ≥ wL_i > 0` (bound/ordering inequality)

**Inputs to the solver:** `l_matrix, m_matrix, u_matrix` (n×n fuzzy comparison matrices from Table 6.1 conversion), `n`.

**Output of the solver:** `w*` (optimal weight vector), satisfying constraints to within tolerance.

---

## Phase 1 — Engine Room (Linear Algebra Primitives)
**Goal:** Build the minimum linear algebra needed to solve linear systems that appear inside the QP subproblem and BFGS update. No `numpy.linalg`.

### 1.1 `lu_decompose(A)`
- Implement LU decomposition **with partial pivoting** (needed for numerical stability).
- Input: square matrix `A` (as nested list or 2D `np.array` used only as container).
- Output: `L`, `U`, `P` (permutation), OR a combined representation you choose — just be consistent with what `solve_linear_system` expects.

### 1.2 `forward_substitution(L, b)` and `back_substitution(U, y)`
- Solve `Ly = Pb` then `Ux = y`.
- These are the two halves of solving `Ax = b` once you have `LU = PA`.

### 1.3 `solve_linear_system(A, b)`
- Wraps 1.1 + 1.2 into one call: given `A`, `b`, return `x` such that `Ax = b`.

### 1.4 Validation checkpoint (DO NOT SKIP)
- Test against a **known 4×4 system** with a hand-verified or independently-checked solution.
- Test against at least one **ill-conditioned but still solvable** 3×3 system to confirm partial pivoting is actually doing something (compare with and without pivoting if curious).
- **Stop condition:** Do not proceed to Phase 2 until this module produces correct results on at least 3 test systems of varying size (2×2, 3×3, 4×4).

**Estimated effort:** 8–10 hours.

---

## Phase 2 — Optimizer Backbone (Gradient + Curvature)

### 2.1 `numerical_gradient(f, x, epsilon=1e-6)`
- Central difference: `f'(x_i) ≈ [f(x + ε·e_i) − f(x − ε·e_i)] / (2ε)` for each dimension `i`.
- Returns a vector the same length as `x`.
- **Tuning note:** epsilon too small → floating point noise; too large → inaccurate gradient. Test a few values (1e-4, 1e-6, 1e-8) against the objective function and sanity-check stability before locking one in.

### 2.2 `bfgs_update(B, s, y)`
- Standard BFGS Hessian approximation update:
  ```
  B_new = B + (y yᵗ)/(yᵗs) − (B s sᵗ B)/(sᵗ B s)
  ```
  where `s = x_new − x_old`, `y = grad_new − grad_old`.
- **Safety check:** if `yᵗs ≤ 0`, skip the update for that iteration (this preserves positive-definiteness — a known practical safeguard, not optional).

### 2.3 Validation checkpoint
- Test `bfgs_update` in isolation on a simple unconstrained quadratic function (e.g. `f(x) = x₁² + x₂²`) and confirm the Hessian approximation converges toward the true Hessian (in this case, `2·I`).

**Estimated effort:** 10–12 hours.

---

## Phase 3 — QP Subproblem Solver (Simplified Active-Set)
**This is the highest-risk phase. Budget extra contingency time here.**

### 3.1 Scope simplification (explicit, intentional)
Because `n` is small (few criteria/subcriteria) and the constraint count is fixed at 5 per Eq. 6.14, you do **not** need a general-purpose, scalable active-set QP solver. A simplified version is acceptable:
- Treat equality constraints (3, 4) by direct elimination or Lagrange multiplier substitution into the linear system solved via Phase 1's `solve_linear_system`.
- Treat inequality constraints (1, 2, 5) via a basic active-set loop: start with no active inequality constraints, solve unconstrained QP step, check which constraints are violated, add violated ones to active set, resolve, repeat until no new violations.

### 3.2 `solve_qp_subproblem(B, grad, active_constraints)`
- Given current Hessian approximation `B`, current gradient `grad`, and the current active constraint set, formulate and solve the QP subproblem for search direction `p`.
- Internally calls `solve_linear_system` from Phase 1 (KKT system: gradient + Lagrange multiplier terms).

### 3.3 Active-set update logic
- After computing a candidate `p`, check constraint values at `x + p`.
- If any inactive constraint becomes violated, add it to the active set and re-solve.
- If any active constraint's Lagrange multiplier becomes negative (for inequality), remove it from the active set and re-solve.

### 3.4 Validation checkpoint — STOP CONDITION
- Test on the **Hock-Schittkowski test suite** (pick 2–3 small constrained problems, 2D or 3D, with known optimal solutions — these are standard benchmark problems for constrained optimization, easy to find documented online).
- **If stuck on this phase for more than 15 hours in a single sitting with no working QP subproblem, pause and reassess** rather than continuing to sink time blindly. With the full 6-month timeline, this is not an emergency — it's a normal part of debugging constrained optimization. Reasonable next steps, in order of preference:
  - (a) Step away, revisit with fresh eyes, re-check Phase 1's linear algebra against the KKT system being formed here (this is the most common hidden source of Phase 3 bugs).
  - (b) Discuss the specific blocker with your supervisor — not as a failure report, but as a normal checkpoint conversation.
  - (c) Only as a last resort, if a genuine wall is hit after sustained effort: simplify further (e.g., handle constraints 3, 4, 5 rigorously via elimination, treat 1, 2 with a penalty term) — and if this happens, name the resulting method accurately (see Honesty Checkpoints), don't relabel it as pure SLSQP.

**Estimated effort:** 15–20 hours (highest variance — could be faster or slower).

---

## Phase 4 — Line Search (Backtracking + Armijo)

### 4.1 `backtracking_line_search(f, x, p, grad, alpha_init=1.0, rho=0.5, c=1e-4)`
- Standard Armijo sufficient-decrease condition:
  ```
  f(x + α·p) ≤ f(x) + c·α·gradᵗ·p
  ```
- If condition fails, shrink `α ← ρ·α` and retry.
- This is a deliberately simplified line search compared to the full Han-Powell L1 merit function used in reference SLSQP implementations — document this simplification explicitly in your thesis methodology (it is a legitimate, named simplification, not a different algorithm).

### 4.2 Constraint-aware variant (if Phase 3 active-set alone proves insufficient)
- If pure Armijo on the objective causes constraint violations to grow, extend the merit function to also penalize constraint violation:
  ```
  merit(x) = f(x) + μ · Σ max(0, violated_constraints(x))
  ```
  This is still within the SLSQP family (a simplified merit function), not a different algorithm.

**Estimated effort:** 8–10 hours.

---

## Phase 5 — Master Loop (Integration)

```
1. Initialize w (e.g., equal weights, or small random perturbation)
2. Initialize B = Identity matrix (3n × 3n)
3. Loop:
    a. Compute grad = numerical_gradient(J, w)
    b. Compute p = solve_qp_subproblem(B, grad, active_constraints)
    c. alpha = backtracking_line_search(J, w, p, grad)
    d. w_new = w + alpha * p
    e. Compute grad_new = numerical_gradient(J, w_new)
    f. s = w_new - w ; y = grad_new - grad
    g. B = bfgs_update(B, s, y)
    h. Check convergence: ||grad_new|| < tolerance OR max_constraint_violation < tolerance
    i. w = w_new ; grad = grad_new
    j. If converged or max_iterations reached, break
4. Return w
```

### 5.1 Debugging discipline (non-negotiable)
- **Print every iteration:** objective value `J(w)`, gradient norm `||grad||`, and max constraint violation.
- If objective value or constraint violation **grows** instead of shrinking, the line search or active-set logic has a bug — do not proceed without fixing this.

**Estimated effort:** 10–12 hours (including integration debugging).

---

## Phase 6 — Validation Against Real Data

1. Run the solver on the **actual fuzzy comparison matrices** from your expert questionnaire (already collected).
2. Verify:
   - All weights `wL_i, wM_i, wU_i > 0` (no zero-weight failure mode, the entire point of using Wang et al. over Chang).
   - `wU_i ≥ wM_i ≥ wL_i` for every `i`.
   - `Σ wM_i = 1` (within tolerance).
   - `Σ (wL_i + wU_i) = 2` (within tolerance).
3. Sanity-check the *ranking* of crisp defuzzified weights against your own intuitive judgment of the questionnaire answers (does the criterion you'd expect to be "most important" come out highest?).

**Estimated effort:** 4–6 hours.

---

## Honesty Checkpoints (apply throughout, not just at the end)

- If at any phase you substitute a fundamentally different algorithm (e.g., pure penalty-based unconstrained gradient descent with no active-set / QP subproblem at all) because the SLSQP approach failed, **this must be named accurately in the thesis** as what it actually is (e.g., "Penalty-Based Gradient Descent," not "Modified SLSQP"). Renaming a different algorithm to preserve the SLSQP label is a methodological misrepresentation, not a simplification.
- A *true* simplification (smaller active-set, simpler line search, smaller test scope) is acceptable and should be documented as "a simplified implementation of SLSQP, with [specific simplification] relative to general-purpose implementations" — this is standard academic practice.

---

## Total Estimated Effort

| Phase | Hours |
|---|---|
| 1. Engine Room | 8–10 |
| 2. Optimizer Backbone | 10–12 |
| 3. QP Subproblem (highest risk) | 15–20 |
| 4. Line Search | 8–10 |
| 5. Master Loop Integration | 10–12 |
| 6. Validation | 4–6 |
| **Total** | **55–70** |

**Note:** this is higher than an earlier 35–50 hour rough estimate because it includes the full validation/debugging discipline steps explicitly. The actual thesis deadline is ~6 months out (matches the 6-month research schedule already in the proposal), so there is no need to compress all 6 phases into 2 weeks.

### Suggested personal milestone (pre-KKN checkpoint, ~2 weeks / ~40 hours)

Treat this as a **progress checkpoint, not a finish line**:

- **Target:** Fully complete and validated Phase 1 (Engine Room) and Phase 2 (Optimizer Backbone) — these are the lower-risk, more predictable phases (18–22 hours combined).
- **Stretch goal if time remains:** Begin Phase 3 (QP Subproblem) and make documented progress, even if not fully working yet.
- **Why this split:** Phases 1–2 are foundational — every later phase depends on them being correct (a bug here silently breaks everything downstream). Validating them solidly *before* KKN means that when work resumes afterward, debugging time isn't wasted chasing a Phase 3 bug that's actually rooted in Phase 1.
- Phases 3–6 (the remaining 35–50 hours) continue after KKN, well within the December deadline.

---

## How to Use This With an AI Assistant

When discussing a specific phase with an AI, you can copy just that phase's section plus the Problem Definition (Section 0) for context, e.g.:

> "I'm implementing Phase 3 (QP Subproblem Solver) from my SLSQP roadmap. Here's the objective function and constraints: [paste Section 0]. Here's what Phase 3 requires: [paste Phase 3]. I'm stuck on [specific issue]."

This keeps each conversation scoped to one phase instead of re-explaining the whole pipeline each time.
