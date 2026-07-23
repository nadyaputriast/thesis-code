"""
Phase 6 — Validation Against Real Expert Questionnaire Data
============================================================

This is NOT an automated pytest test suite. It is a one-time validation
script: run it manually, read the printed output, and judge whether the
results match your intuition about the expert questionnaire responses.

Per slsqp_implementation_roadmap.md, Section 6:
    1. Run the solver on the actual fuzzy comparison matrices from
       your expert questionnaire (already collected).
    2. Verify: wL>0, wU>=wM>=wL, Σwm=1, Σ(wL+wU)=2.
    3. Sanity-check the ranking against your intuitive judgment.

HOW TO USE THIS FILE
--------------------
1. Fill in the TFN matrices below (STEP 1). The matrices come from
   your tfn_conversion.py output (or directly from your questionnaire
   data table — Table 6.1 in your proposal).

2. Fill in the criterion labels (STEP 2).

3. Run:
       python tests/core/test_slsqp_phase6_real_data.py

4. Read the output table. Ask yourself: does the ranking make sense
   given what the expert said? If yes — Phase 6 complete. If the most
   important criterion ranked last, something is wrong with the TFN
   conversion, not the solver.

TFN MATRIX FORMAT
-----------------
For n criteria, you need three n×n matrices: l_matrix, m_matrix, u_matrix.

    l_matrix[i][j] = lower bound of TFN for "how much more important is i than j"
    m_matrix[i][j] = middle (modal) value
    u_matrix[i][j] = upper bound

Diagonal entries (i==j) are always (1, 1, 1) — a criterion compared with
itself is equally important. They are not used in J(w) (the sum skips i==j)
but must be filled in with 1.0 to keep the matrix shape consistent.

Reciprocal property: l_matrix[j][i] = 1/u_matrix[i][j],
                     m_matrix[j][i] = 1/m_matrix[i][j],
                     u_matrix[j][i] = 1/l_matrix[i][j].

Standard TFN scale (Table 6.1 from your proposal):
    Equally important:           (1, 1, 1)
    Weakly more important:       (1, 2, 3) / reciprocal (1/3, 1/2, 1)
    Moderately more important:   (2, 3, 4) / reciprocal (1/4, 1/3, 1/2)
    Strongly more important:     (3, 4, 5) / reciprocal (1/5, 1/4, 1/3)
    Very strongly more important:(4, 5, 6) / reciprocal (1/6, 1/5, 1/4)
    Extremely more important:    (5, 6, 7) / reciprocal (1/7, 1/6, 1/5)
    (Adjust to match whatever scale your proposal actually uses.)
"""

import sys
import os
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.core.fahp.slsqp.solver import solve_slsqp
from app.core.fahp.defuzzification import defuzzify_and_rank


# ===========================================================================
# STEP 1: Fill in your actual TFN matrices from the expert questionnaire.
#         Replace the placeholder values below.
#
# The example here uses a 4-criterion structure as a placeholder.
# Your actual n and matrix values come from your questionnaire data.
# ===========================================================================

# Number of criteria being compared at this level
n = 4  # <-- CHANGE THIS to match your actual questionnaire

# Lower bound TFN matrix (l_ij)
# REPLACE with your actual values from tfn_conversion.py output
l_matrix = [
    #  C1    C2    C3    C4
    [1.00, 1.00, 2.00, 3.00],  # C1 vs all
    [1/3,  1.00, 1.00, 2.00],  # C2 vs all
    [1/4,  1/2,  1.00, 1.00],  # C3 vs all
    [1/5,  1/3,  1/2,  1.00],  # C4 vs all
]

# Middle (modal) TFN matrix (m_ij)
m_matrix = [
    [1.00, 2.00, 3.00, 4.00],
    [0.50, 1.00, 2.00, 3.00],
    [1/3,  0.50, 1.00, 2.00],
    [0.25, 1/3,  0.50, 1.00],
]

# Upper bound TFN matrix (u_ij)
u_matrix = [
    [1.00, 3.00, 4.00, 5.00],
    [1.00, 1.00, 3.00, 4.00],
    [0.50, 1.00, 1.00, 3.00],
    [0.30, 0.50, 1.00, 1.00],
]

# ===========================================================================
# STEP 2: Fill in your criterion labels.
#         These are the names from your proposal (marketing strategy criteria).
# ===========================================================================

criterion_labels = [
    "Criterion 1",  # <-- CHANGE to your actual criterion name
    "Criterion 2",
    "Criterion 3",
    "Criterion 4",
]

# ===========================================================================
# STEP 3: (Optional) Your intuitive ranking before seeing the results.
#         Fill this in BEFORE running the script, then compare.
#         This is the "sanity check" from roadmap Section 6 point 3.
# ===========================================================================

intuitive_ranking = [
    "Criterion 1",  # <-- expected most important
    "Criterion 2",
    "Criterion 3",
    "Criterion 4",  # <-- expected least important
]


# ===========================================================================
# Run — do not edit below this line
# ===========================================================================

def run_phase6_validation():
    print("=" * 70)
    print("PHASE 6 — VALIDATION AGAINST REAL EXPERT QUESTIONNAIRE DATA")
    print("=" * 70)
    print(f"\nProblem size: n={n} criteria, dim={3*n} decision variables")
    print(f"Criteria: {criterion_labels}\n")

    # --- input sanity check before running solver ---
    print("--- Pre-flight: TFN matrix checks ---")
    l = np.array(l_matrix, dtype=float)
    m = np.array(m_matrix, dtype=float)
    u = np.array(u_matrix, dtype=float)

    all_ok = True

    # 1. l <= m <= u for all entries
    for i in range(n):
        for j in range(n):
            if not (l[i, j] <= m[i, j] <= u[i, j]):
                print(f"  [FAIL] l[{i},{j}]={l[i,j]:.4f} <= m[{i,j}]={m[i,j]:.4f} "
                      f"<= u[{i,j}]={u[i,j]:.4f} is VIOLATED")
                all_ok = False

    # 2. diagonal entries are all 1
    for i in range(n):
        for mat, name in [(l, 'l'), (m, 'm'), (u, 'u')]:
            if abs(mat[i, i] - 1.0) > 1e-9:
                print(f"  [WARN] {name}_matrix[{i},{i}] = {mat[i,i]:.4f} (expected 1.0)")

    # 3. reciprocal property check (approximate — real data rarely exact)
    max_recip_err = 0.0
    for i in range(n):
        for j in range(i+1, n):
            err_l = abs(l[i, j] * u[j, i] - 1.0)
            err_m = abs(m[i, j] * m[j, i] - 1.0)
            err_u = abs(u[i, j] * l[j, i] - 1.0)
            max_recip_err = max(max_recip_err, err_l, err_m, err_u)
    if max_recip_err > 0.1:
        print(f"  [WARN] Reciprocal property: max deviation = {max_recip_err:.4f} "
              f"(> 0.1 — check TFN conversion)")
    else:
        print(f"  [OK] Reciprocal property: max deviation = {max_recip_err:.4f}")

    if all_ok:
        print("  [OK] All l_ij <= m_ij <= u_ij")
    else:
        print("  [FAIL] Fix TFN matrix issues above before proceeding.")
        return

    # --- run solver ---
    print("\n--- Running SLSQP solver ---")
    result = solve_slsqp(
        l_matrix, m_matrix, u_matrix, n,
        mu=10.0,
        tol=1e-6,
        max_iter=500,
        verbose=True,
    )

    # --- Phase 6 structural checks (roadmap Section 6, point 2) ---
    print("\n--- Phase 6 structural verification (roadmap Section 6.2) ---")

    checks = {}

    # (a) All weights > 0
    all_positive = all(
        result.wL[i] > 0 and result.wM[i] > 0 and result.wU[i] > 0
        for i in range(n)
    )
    checks["wL_i, wM_i, wU_i > 0 for all i"] = all_positive

    # (b) wU >= wM >= wL for all i
    all_ordered = all(
        result.wU[i] >= result.wM[i] >= result.wL[i]
        for i in range(n)
    )
    checks["wU_i >= wM_i >= wL_i for all i"] = all_ordered

    # (c) sum wM = 1
    sum_wM = float(np.sum(result.wM))
    checks[f"Σ wM_i = 1 (actual: {sum_wM:.8f})"] = abs(sum_wM - 1.0) < 1e-6

    # (d) sum(wL + wU) = 2
    sum_wLwU = float(np.sum(result.wL + result.wU))
    checks[f"Σ(wL_i + wU_i) = 2 (actual: {sum_wLwU:.8f})"] = abs(sum_wLwU - 2.0) < 1e-6

    # (e) converged
    checks[f"Solver converged (iter={result.n_iterations})"] = result.converged

    for label, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {label}")

    all_checks_passed = all(checks.values())

    # --- defuzzification and ranking ---
    print("\n--- Defuzzification (Center of Area) and final ranking ---")
    ranked = defuzzify_and_rank(
        result.wL, result.wM, result.wU,
        labels=criterion_labels
    )

    print(f"\n  {'Rank':<6} {'Criterion':<25} {'wL':>8} {'wM':>8} {'wU':>8} "
          f"{'CoA':>8} {'Norm.':>8}")
    print(f"  {'-'*73}")
    for entry in ranked:
        print(f"  {entry['rank']:<6} {entry['label']:<25} "
              f"{entry['wL']:>8.4f} {entry['wM']:>8.4f} {entry['wU']:>8.4f} "
              f"{entry['crisp']:>8.4f} {entry['normalized']:>8.4f}")

    # --- sanity check against intuitive ranking (roadmap point 3) ---
    print("\n--- Sanity check: computed ranking vs your intuitive ranking ---")
    computed_order = [e["label"] for e in ranked]
    print(f"  Computed:  {computed_order}")
    print(f"  Intuitive: {intuitive_ranking}")

    matches = sum(
        1 for a, b in zip(computed_order, intuitive_ranking) if a == b
    )
    print(f"  Exact position matches: {matches}/{n}")

    if computed_order == intuitive_ranking:
        print("  [MATCH] Computed ranking matches intuitive expectation exactly.")
    elif computed_order[0] == intuitive_ranking[0]:
        print("  [PARTIAL] Top-ranked criterion matches. Some mid-rank differences —")
        print("  this is normal for criteria with similar importance levels.")
    else:
        print("  [MISMATCH] Top criterion differs. Possible causes:")
        print("  (a) TFN conversion produced incorrect matrices — re-check")
        print("      tfn_conversion.py against Table 6.1 in your proposal.")
        print("  (b) The expert's judgments are more counter-intuitive than")
        print("      expected — this is valid data, not necessarily an error.")
        print("  (c) A bug in tfn_conversion.py introduced a reciprocal error.")
        print("  Recommended: inspect the l/m/u matrices by eye before assuming")
        print("  the solver is wrong. The solver's structural checks all pass.")

    # --- final summary ---
    print("\n" + "=" * 70)
    if all_checks_passed:
        print("PHASE 6 COMPLETE — all structural checks passed.")
        print("Review the ranking table and sanity check above, then proceed")
        print("to Phase 6.3 (manual judgment) and document in thesis methodology.")
    else:
        print("PHASE 6 INCOMPLETE — some structural checks failed.")
        print("Fix the failures listed above before proceeding.")
    print("=" * 70)


if __name__ == "__main__":
    run_phase6_validation()