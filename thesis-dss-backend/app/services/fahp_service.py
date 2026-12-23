import numpy as np

from app.core.fahp.tfn_conversion import build_tfn_matrix, build_tfn_matrix_from_crisp
from app.core.fahp.consistency_check import check_consistency, check_consistency_from_crisp
from app.core.fahp.slsqp.solver import solve_slsqp
from app.core.fahp.defuzzification import defuzzify_and_rank
from app.core.fahp.hierarchical_weights import global_weights_to_vector
from app.db import metadata_repo

class FAHPService:
    @staticmethod
    def _build_intensity_matrix_from_comparison(n_criteria: int, pairs: list[tuple[int, int, float, str]]) -> list:
        """
                Build the full n x n Saaty intensity matrix that build_tfn_matrix()
                expects, from the flat list of pairwise comparisons a FAHPRequest
                actually carries (see app/schemas/fahp_schema.py).
         
                Parameters
                ----------
                n_criteria : int
                    n. Matches FAHPRequest.n_criteria.
                pairs : list[tuple[int, int, float, str]]
                    Each item is a tuple (i, j, intensity, preferred) representing a pairwise comparison.
                    FAHPRequest's own validators already guarantee, before this
                    method is ever called, that: every i<j pair appears exactly
                    once, no pair is duplicated, and no index is out of range --
                    so this method does not re-check any of that.
         
                Returns
                -------
                list[list[float]], shape (n_criteria, n_criteria)
                    a_ij = intensity when preferred == "i" (the default), or
                    1/intensity when preferred == "j". Diagonal and
                    lower-triangle cells are filled with a placeholder value of
                    1. This is NOT a claim that the reciprocal is 1 --
                    build_tfn_matrix(..., fill_lower=True) never reads the
                    diagonal or lower triangle it's handed; it derives the
                    diagonal as (1,1,1) and the lower triangle as the reciprocal
                    of the upper triangle itself (see tfn_conversion.py). The
                    placeholder here exists purely so this is a well-formed
                    n x n structure to pass into that method's existing
                    signature.
                """
                
        matrix = [[1.0 for _ in range(n_criteria)] for _ in range(n_criteria)]
        for i, j, intensity, preferred in pairs:
            if not (0 <= i < j < n_criteria):
                raise ValueError(f"Invalid pair indices ({i}, {j}) for n={n_criteria}; expected 0 <= i < j < n.")
            val = float(intensity)
            if val <= 0.0:
                raise ValueError(f"Intensity must be positive, got {val}.")
            pref = str(preferred).strip().lower()
            if pref not in ("i", "j"):
                raise ValueError(f"preferred must be 'i' or 'j', got {preferred!r}.")
            matrix[i][j] = 1.0 / val if pref == "j" else val
        return matrix
        
    @staticmethod
    def execute_pipeline(intensity_matrix: np.ndarray, criteria_labels: list = None, matrix_format: str = "comparisons") -> dict:
        """
        Orchestrates the End-to-End FAHP weighting process using the
        from-scratch SLSQP solver (app/core/fahp/slsqp/solver.py) --
        NOT scipy.optimize. Per project policy, scipy.optimize is not
        permitted anywhere in the core weight-extraction path.
        """
        n = len(intensity_matrix)

        if matrix_format == "comparisons":
            l_mat, m_mat, u_mat = build_tfn_matrix(intensity_matrix, n, fill_lower=True)
        elif matrix_format == "crisp":
            l_mat, m_mat, u_mat = build_tfn_matrix_from_crisp(intensity_matrix, n)
        else:
            raise ValueError(
                f"matrix_format must be 'comparisons' or 'crisp', got {matrix_format!r}."
            )
        
        # 2. Check Consistency (Saaty CR via the row geometric mean, Eq 6.7-6.12
        #    -- see consistency_check.py's compute_cr() for the exact method)
        if matrix_format == "crisp":
            crisp_for_check = np.array(intensity_matrix, dtype=float)
        else:
            # comparisons format: only upper triangle is filled.
            # Mirror reciprocals to build a full crisp matrix.
            crisp_for_check = np.ones((n, n), dtype=float)
            for i in range(n):
                for j in range(i + 1, n):
                    v = float(intensity_matrix[i][j])
                    crisp_for_check[i, j] = v
                    crisp_for_check[j, i] = 1.0 / v

        consistency = check_consistency_from_crisp(crisp_for_check, n)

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
                f"SLSQP solver did not converge within max_iter. {solver_result.message}"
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
    
    @staticmethod
    def _weights_by_label(execute_pipeline_result: dict) -> dict:
        """
        Convert execute_pipeline()'s ranked `weights` list into a plain {label: normalized_weight} dict.
        """
        return {w["label"]: w["normalized"] for w in execute_pipeline_result["weights"]}
    
    @staticmethod
    def build_intensity_matrix_from_comparison(n_criteria: int, comparisons: list) -> list:
        """Public entry point for building the intensity matrix from comparisons.

        Accepts either pydantic/dict comparison objects (the API contract: each
        item exposes i, j, intensity and an optional preferred) and delegates to
        the tuple-based internal builder.
        """
        pairs = []
        for c in comparisons:
            if isinstance(c, dict):
                pairs.append((c["i"], c["j"], c["intensity"], c.get("preferred", "i")))
            else:
                pairs.append((c.i, c.j, c.intensity, getattr(c, "preferred", "i")))
        return FAHPService._build_intensity_matrix_from_comparison(n_criteria, pairs)

    @staticmethod
    def build_intensity_matrix_from_comparison_dicts(n_criteria: int, comparisons: list) -> list:
        return FAHPService.build_intensity_matrix_from_comparison(n_criteria, comparisons)

    
    @staticmethod
    def solve_hierarchy(node: dict = None, current_global_weight: float = 1.0, cr_log: dict = None) -> dict:
        if cr_log is None:
            cr_log = {}

        if node is None:
            node = metadata_repo.FAHP_HIERARCHY_ROOT

        children = node.get("children", [])
        
        # 1. Base case: leaf node
        if not children:
            return {node["label"]: current_global_weight}
        
        child_labels = [child["label"] for child in children]
        n = len(children)
        
        if node.get("matrix") is not None:
            pipeline_result = FAHPService.execute_pipeline(
                intensity_matrix=node["matrix"],
                criteria_labels=child_labels,
                matrix_format="crisp",
            )
        elif node.get("comparisons") is not None:
            intensity_matrix = FAHPService.build_intensity_matrix_from_comparison_dicts(
                n, node["comparisons"]
            )
            pipeline_result = FAHPService.execute_pipeline(
                intensity_matrix=intensity_matrix,
                criteria_labels=child_labels,
                matrix_format="comparisons",
            )
        else:
            raise ValueError(
                f"Node '{node.get('label')}' has {n} children but neither "
                f"'matrix' nor 'comparisons' — nothing to solve this level with."
            )
        
        node_label = node.get("label", "root")
        cr_log[node_label] = {
            "n": n,
            "CR": pipeline_result["consistency_ratio"],
            "is_consistent": pipeline_result["is_consistent"],
            "n_iterations": pipeline_result["n_iterations"],
            "J_final": pipeline_result["J_final"],
            "weights": pipeline_result["weights"],
        }

        local_weights = FAHPService._weights_by_label(pipeline_result)
        
        leaf_global_weights = {}
        for child in children:
            child_labels = child["label"]
            child_local_weight = local_weights[child_labels]
            child_global_weight = current_global_weight * child_local_weight
            
            child_leaves = FAHPService.solve_hierarchy(child, child_global_weight, cr_log)
            leaf_global_weights.update(child_leaves)
        
        return leaf_global_weights

    @staticmethod
    def run_full_pipeline(node: dict = None) -> dict:
        cr_log = {}
        flat_global_weights = FAHPService.solve_hierarchy(node, current_global_weight=1.0, cr_log=cr_log)

        default_labels = list(metadata_repo.VIKOR_CRITERIA_LABELS)
        if node is None or set(flat_global_weights.keys()) == set(default_labels):
            label_order = default_labels
        else:
            label_order = list(flat_global_weights.keys())

        ordered_weight_vector = global_weights_to_vector(
            global_weights=flat_global_weights,
            label_order=label_order,
        )

        return {
            "consistency_log": cr_log,
            "weights_dict": flat_global_weights,
            "vikor_weight_vector": ordered_weight_vector.tolist(),
            "criteria_labels": label_order,
        }