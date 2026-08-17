import numpy as np

from app.core.fahp.tfn_conversion import build_tfn_matrix
from app.core.fahp.consistency_check import check_consistency
from app.core.fahp.slsqp.solver import solve_slsqp
from app.core.fahp.defuzzification import defuzzify_and_rank


class FAHPService:
    @staticmethod
    def execute_pipeline(intensity_matrix: np.ndarray, criteria_labels: list = None) -> dict:
        """
        Orchestrates the End-to-End FAHP weighting process using the
        from-scratch SLSQP solver (app/core/fahp/slsqp/solver.py) --
        NOT scipy.optimize. Per project policy, scipy.optimize is not
        permitted anywhere in the core weight-extraction path.
        """
        n = len(intensity_matrix)

        # 1. Convert Saaty 1-9 scale to Triangular Fuzzy Numbers (TFN)
        l_mat, m_mat, u_mat = build_tfn_matrix(intensity_matrix, n, fill_lower=True)

        # 2. Check Consistency (Saaty CR, column-mean approximation --
        #    see consistency_check.py's compute_cr() for the exact method)
        consistency = check_consistency(l_mat, m_mat, u_mat, n)

        if not consistency.is_consistent:
            raise ValueError(
                f"Matrix is inconsistent (CR = {consistency.CR:.4f}). "
                f"Please revise the pairwise comparisons. {consistency.message}"
            )

        # 3. Run the from-scratch SLSQP solver (Phases 1-5: LU decomposition,
        #    numerical gradient, BFGS, active-set QP, Armijo line search).
        #    solve_slsqp() already handles its own feasible initialization
        #    (see solver.py's _make_initial_w) -- no x0 needs to be built here.
        solver_result = solve_slsqp(
            l_mat, m_mat, u_mat, n,
            mu=10.0,
            tol=1e-6,
            max_iter=500,
            verbose=False,
        )

        if not solver_result.converged:
            raise RuntimeError(
                f"SLSQP solver did not converge within max_iter. "
                f"{solver_result.message}"
            )

        # 4. Defuzzify (CoA) and normalize the final crisp weights
        final_ranking = defuzzify_and_rank(
            solver_result.wL, solver_result.wM, solver_result.wU,
            labels=criteria_labels,
        )

        return {
            "consistency_ratio": consistency.CR,
            "is_consistent": consistency.is_consistent,
            "optimization_converged": solver_result.converged,
            "n_iterations": solver_result.n_iterations,
            "J_final": solver_result.J_final,
            "weights": final_ranking,
        }