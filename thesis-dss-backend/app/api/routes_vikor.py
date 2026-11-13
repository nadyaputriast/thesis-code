import logging
from functools import lru_cache
from typing import Optional

import numpy as np
from fastapi import APIRouter, Body, Depends, Query

from app.api.errors import ApiError, assert_session_access
from app.core.vikor.sensitivity_metric import find_scenario
from app.db import metadata_repo
from app.db.session_store import session_store
from app.dependencies.auth import get_current_user
from app.schemas.vikor_schema import VikorDynamicRequest, VikorGlobalResponse
from app.services.fahp_service import FAHPService
from app.services.vikor_service import BASE_BETA, BASE_V, VikorService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/vikor", tags=["VIKOR Compromise Ranking"])


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------

def _as_numeric_matrix(value, name: str) -> np.ndarray:
    """
    Convert to a finite 2-D float array, or raise a 400 the client can act on.

    np.asarray on a ragged list raises in older numpy and builds an object
    array in newer numpy -- both would surface as an opaque 500 at the
    response stage, after the pipeline already ran.
    """
    try:
        matrix = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ApiError(
            status_code=400,
            code="invalid_input",
            message=f"{name} is not a numeric matrix: {exc}",
        ) from exc

    if matrix.ndim != 2:
        raise ApiError(
            status_code=400,
            code="invalid_input",
            message=f"{name} must be a 2-D array, got shape {matrix.shape}.",
        )
    if matrix.size == 0:
        raise ApiError(
            status_code=400,
            code="invalid_input",
            message=f"{name} is empty.",
        )
    if not np.all(np.isfinite(matrix)):
        raise ApiError(
            status_code=400,
            code="invalid_input",
            message=f"{name} contains NaN or Inf values.",
        )
    return matrix


def _jsonable_scenario(result: dict) -> dict:
    """Turn a cached modified_vikor() result into a JSON-safe payload.

    modified_vikor() returns numpy arrays for S/R/Q. FastAPI's encoder does
    not know how to serialise those, so returning the cached dict directly
    makes GET /api/vikor/scenario fail with a 500 after the ranking was
    already computed.
    """
    return {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in result.items()
    }


def _snap_scenario_value(value: float, name: str) -> float:
    """Round to the 0.1 grid, or reject values that are not on it."""
    value = float(value)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ApiError(
            status_code=400,
            code="invalid_scenario",
            message=(
                f"{name} must be in [0.0, 1.0], got {value}."
            ),
        )

    snapped = round(value, 1)
    if abs(value - snapped) > 1e-9:
        raise ApiError(
            status_code=400,
            code="invalid_scenario",
            message=(
                f"{name} must be a multiple of 0.1 in [0.0, 1.0], "
                f"got {value}."
            ),
        )
    return snapped


def _resolve_fahp_weights(session_id: str, expected_labels: list[str]) -> dict:
    """
    Return a {"criteria_labels", "vikor_weight_vector"} payload for VIKOR.

    The hierarchy endpoint is authoritative. The flat /api/fahp/calculate
    endpoint is a standalone calculator; its weights are only usable here
    when they cover exactly the expected criteria, and in that case they are
    re-ordered by label rather than by the ranked list's position (that list
    is sorted by weight, so zipping it with criteria_labels would silently
    attach every weight to the wrong criterion).
    """
    hierarchy = session_store.get(session_id, "fahp_hierarchical_result")
    if hierarchy:
        labels = list(hierarchy.get("criteria_labels") or [])
        vector = list(hierarchy.get("vikor_weight_vector") or [])
        return {"criteria_labels": labels, "vikor_weight_vector": vector}

    flat = session_store.get(session_id, "fahp_result")
    if not flat:
        raise ApiError(
            status_code=400,
            code="upstream_missing",
            message=(
                "No FAHP weights found for this session. Run "
                "POST /api/fahp/calculate-hierarchy first."
            ),
        )

    by_label = {
        str(entry.get("label")): float(entry.get("normalized", 0.0))
        for entry in (flat.get("weights") or [])
    }
    if not all(label in by_label for label in expected_labels):
        raise ApiError(
            status_code=400,
            code="upstream_missing",
            message=(
                "A flat FAHP result exists for this session, but it weights "
                f"{sorted(by_label)} while VIKOR needs the hierarchy leaves "
                f"{expected_labels}. Run POST /api/fahp/calculate-hierarchy."
            ),
        )

    return {
        "criteria_labels": expected_labels,
        "vikor_weight_vector": [by_label[label] for label in expected_labels],
    }


@lru_cache(maxsize=1)
def _default_fahp_weights() -> tuple[tuple[str, ...], tuple[float, ...]]:
    """
    Compute the literature hierarchy's VIKOR weight vector once per process.

    Global VIKOR is a standalone calculator: it must work without an upload
    session. SLSQP is deterministic for the fixed metadata_repo hierarchy, so
    recomputing it on every request is pure waste. Tuples keep the cached value
    immutable; callers convert them to lists before exposing them.
    """
    result = FAHPService.run_full_pipeline(None)
    return (
        tuple(result["criteria_labels"]),
        tuple(float(value) for value in result["vikor_weight_vector"]),
    )


# ---------------------------------------------------------------------------
# POST /api/vikor/global
# ---------------------------------------------------------------------------

@router.post("/global", response_model=VikorGlobalResponse)
def calculate_global_vikor(
    session_id: Optional[str] = Query(
        None,
        description=(
            "Optional session ID. If supplied, reuse that session's cached "
            "hierarchical FAHP weights instead of the literature defaults."
        ),
    ),
    user=Depends(get_current_user),
):
    """
    Pure global VIKOR over the literature decision matrix.

    This endpoint answers exactly one question: with v=0.5 and no cluster
    personalization (beta=0.0), what are S_i, R_i, and Q_i for each strategy?

    It deliberately does NOT:
      - require clustering, uploads, target vectors, or a session;
      - use cluster distances or per-cluster normalization;
      - run the 121-scenario (v, beta) sweep;
      - reuse /api/vikor/calculate, whose contract is per-cluster and cached.

    If `session_id` is supplied, its cached hierarchical FAHP weights are used.
    Otherwise the literature hierarchy is solved once and cached in-process.
    """
    expected_labels = list(metadata_repo.VIKOR_CRITERIA_LABELS)

    if session_id:
        assert_session_access(session_id, user)
        fahp_result = _resolve_fahp_weights(session_id, expected_labels)
        cached_labels = list(fahp_result.get("criteria_labels") or [])
        if cached_labels != expected_labels:
            raise ApiError(
                status_code=400,
                code="upstream_missing",
                message=(
                    f"Cached FAHP leaf order {cached_labels} does not match the "
                    f"default VIKOR decision matrix order {expected_labels}. "
                    "Global VIKOR uses the literature decision matrix, so it "
                    "requires the default FAHP hierarchy."
                ),
            )
    else:
        labels, vector = _default_fahp_weights()
        if list(labels) != expected_labels or len(vector) != len(expected_labels):
            logger.error(
                "Default FAHP hierarchy produced labels=%s and %d weights; "
                "expected labels=%s and %d weights.",
                list(labels),
                len(vector),
                expected_labels,
                len(expected_labels),
            )
            raise ApiError(
                status_code=500,
                code="internal_error",
                message=(
                    "The default FAHP hierarchy does not match the VIKOR "
                    "decision matrix. This is a server configuration error."
                ),
            )
        fahp_result = {
            "criteria_labels": list(labels),
            "vikor_weight_vector": list(vector),
        }

    decision_matrix = np.asarray(metadata_repo.VIKOR_DECISION_MATRIX, dtype=float)
    criteria_types = list(metadata_repo.VIKOR_CRITERIA_TYPES)
    alternative_labels = list(metadata_repo.VIKOR_STRATEGY_LABELS)
    try:
        weights = np.asarray(fahp_result["vikor_weight_vector"], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ApiError(
            status_code=400,
            code="upstream_missing",
            message=(
                f"Cached FAHP weight vector is malformed: {exc}. Re-run "
                "POST /api/fahp/calculate-hierarchy."
            ),
        ) from exc

    m_alternatives = decision_matrix.shape[0]
    if decision_matrix.shape[1] != weights.size:
        raise ApiError(
            status_code=400,
            code="dimension_mismatch",
            message=(
                f"decision_matrix has {decision_matrix.shape[1]} columns but "
                f"FAHP produced {weights.size} criteria weights."
            ),
        )
    if len(criteria_types) != weights.size:
        raise ApiError(
            status_code=400,
            code="dimension_mismatch",
            message=(
                f"criteria_types has {len(criteria_types)} entries but there "
                f"are {weights.size} criteria."
            ),
        )
    if len(alternative_labels) != m_alternatives:
        raise ApiError(
            status_code=400,
            code="dimension_mismatch",
            message=(
                f"alternative_labels has {len(alternative_labels)} entries but "
                f"the decision matrix has {m_alternatives} alternatives."
            ),
        )
    if decision_matrix.min() < 1.0 or decision_matrix.max() > m_alternatives:
        raise ApiError(
            status_code=400,
            code="invalid_scale",
            message=(
                f"decision_matrix must be in RANK scale: integers from 1 to "
                f"{m_alternatives}. Got range "
                f"[{decision_matrix.min():g}, {decision_matrix.max():g}]."
            ),
        )

    if weights.ndim != 1 or weights.size == 0:
        raise ApiError(
            status_code=400,
            code="invalid_input",
            message=f"FAHP weight vector has invalid shape {weights.shape}.",
        )
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ApiError(
            status_code=400,
            code="invalid_input",
            message="FAHP weight vector must be finite and non-negative.",
        )
    weight_sum = float(weights.sum())
    if not np.isclose(weight_sum, 1.0, atol=1e-4):
        raise ApiError(
            status_code=400,
            code="weights_not_normalized",
            message=(
                f"FAHP weights sum to {weight_sum:.6f}, expected 1.0. "
                "Re-run POST /api/fahp/calculate-hierarchy."
            ),
        )

    try:
        result = VikorService.calculate_global(
            decision_matrix=decision_matrix,
            weights=weights,
            criteria_types=criteria_types,
            alternative_labels=alternative_labels,
        )
    except ValueError as exc:
        raise ApiError(
            status_code=400,
            code="invalid_input",
            message=str(exc),
        ) from exc
    except Exception as exc:  # noqa: BLE001 - converted to a stable contract
        logger.exception("Global VIKOR failed")
        raise ApiError(
            status_code=500,
            code="internal_error",
            message=(
                "Global VIKOR failed while computing S, R, and Q. This is a "
                "server-side failure; check the server log for the traceback."
            ),
        ) from exc

    result["criteria_labels"] = expected_labels
    result["weights"] = [float(value) for value in weights]
    return result


# ---------------------------------------------------------------------------
# POST /api/vikor/calculate
# ---------------------------------------------------------------------------

@router.post("/calculate")
def calculate_vikor_ranking(
    session_id: str = Query(..., description="Session ID returned by /api/upload."),
    beta: float = Query(
        BASE_BETA,
        ge=0.0,
        le=1.0,
        description=(
            "Personalization weight (beta) on the 0.1 grid. "
            "0.0 = pure literature, 1.0 = pure segment."
        ),
    ),
    payload: VikorDynamicRequest = Body(
        default=None, description="Optional custom VIKOR parameters."
    ),
    user=Depends(get_current_user),
):
    """
    Rank the six strategy alternatives for every cluster.

    Inputs come from the session, not the request body:
      - clustering_result -> winning model, raw centroids, global min/max
      - fahp_hierarchical_result -> weights in VIKOR criterion order

    `beta` selects which cached (v, beta) scenario becomes the headline
    recommended_ranking. It is validated on the sweep's 0.1 grid before the
    pipeline runs. `v` remains fixed at BASE_V.

    The body can override the decision matrix, criteria types, target
    vectors and alternative labels. Those are expert-facing overrides and
    are validated here rather than deep inside the numerics.
    """
    assert_session_access(session_id, user)
    beta = _snap_scenario_value(beta, "beta")

    clustering_result = session_store.get(session_id, "clustering_result")
    if not clustering_result:
        raise ApiError(
            status_code=400,
            code="upstream_missing",
            message=(
                "No clustering result found for this session. Run "
                "POST /api/clustering/compare first."
            ),
        )

    expected_labels = list(metadata_repo.VIKOR_CRITERIA_LABELS)
    fahp_result = _resolve_fahp_weights(session_id, expected_labels)

    # -- upstream payload -------------------------------------------------
    try:
        centroids_raw = _as_numeric_matrix(
            clustering_result["centroids_raw"], "clustering centroids"
        )
        data_min = np.asarray(clustering_result["data_min"], dtype=float)
        data_max = np.asarray(clustering_result["data_max"], dtype=float)
        data_distribution_raw = clustering_result["data_distribution"]
        winning_model = clustering_result["winning_model"]
    except KeyError as exc:
        raise ApiError(
            status_code=400,
            code="upstream_missing",
            message=(
                f"Cached clustering result is missing field {exc}. Re-run "
                f"POST /api/clustering/compare for this session."
            ),
        ) from exc
    except (TypeError, ValueError) as exc:
        raise ApiError(
            status_code=400,
            code="upstream_missing",
            message=f"Cached clustering result is malformed: {exc}",
        ) from exc

    if winning_model not in ("RFM", "LRFM"):
        raise ApiError(
            status_code=400,
            code="upstream_missing",
            message=(
                f"Clustering result reports winning_model={winning_model!r}; "
                f"expected 'RFM' or 'LRFM'. Re-run the clustering comparison."
            ),
        )

    n_features = centroids_raw.shape[1]
    for name, vector in (("data_min", data_min), ("data_max", data_max)):
        if vector.shape != (n_features,):
            raise ApiError(
                status_code=400,
                code="dimension_mismatch",
                message=(
                    f"{name} has shape {vector.shape} but the winning model "
                    f"({winning_model}) has {n_features} features."
                ),
            )
        if not np.all(np.isfinite(vector)):
            raise ApiError(
                status_code=400,
                code="invalid_input",
                message=f"{name} contains NaN or Inf.",
            )

    try:
        if not isinstance(data_distribution_raw, (list, tuple)):
            raise TypeError(
                f"expected list, got {type(data_distribution_raw).__name__}"
            )
        data_distribution = [
            np.asarray(arr, dtype=float).ravel() for arr in data_distribution_raw
        ]
    except (TypeError, ValueError) as exc:
        raise ApiError(
            status_code=400,
            code="upstream_missing",
            message=(
                f"Cached clustering result has malformed data_distribution: "
                f"{exc}. Re-run POST /api/clustering/compare."
            ),
        ) from exc

    if len(data_distribution) != n_features:
        raise ApiError(
            status_code=400,
            code="dimension_mismatch",
            message=(
                f"data_distribution has {len(data_distribution)} feature "
                f"arrays but the {winning_model} centroids have {n_features}. "
                f"Re-run POST /api/clustering/compare."
            ),
        )
    for j, ref in enumerate(data_distribution):
        if ref.size == 0:
            raise ApiError(
                status_code=400,
                code="invalid_input",
                message=(
                    f"data_distribution[{j}] is empty; percentile-rank "
                    f"normalization needs at least one reference value."
                ),
            )
        if not np.all(np.isfinite(ref)):
            raise ApiError(
                status_code=400,
                code="invalid_input",
                message=(
                    f"data_distribution[{j}] contains NaN or Inf. Re-run "
                    f"POST /api/clustering/compare."
                ),
            )

    weights = np.asarray(fahp_result["vikor_weight_vector"], dtype=float)
    if weights.ndim != 1 or weights.size == 0:
        raise ApiError(
            status_code=400,
            code="invalid_input",
            message=f"FAHP weight vector has invalid shape {weights.shape}.",
        )
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ApiError(
            status_code=400,
            code="invalid_input",
            message="FAHP weight vector must be finite and non-negative.",
        )
    weight_sum = float(weights.sum())
    if not np.isclose(weight_sum, 1.0, atol=1e-4):
        raise ApiError(
            status_code=400,
            code="weights_not_normalized",
            message=(
                f"FAHP weights sum to {weight_sum:.6f}, expected 1.0. "
                f"Re-run POST /api/fahp/calculate-hierarchy."
            ),
        )

    # -- optional overrides ------------------------------------------------
    using_default_decision_matrix = not (payload and payload.decision_matrix)

    cached_labels = list(fahp_result.get("criteria_labels") or [])
    if len(cached_labels) != len(fahp_result["vikor_weight_vector"]):
        raise ApiError(
            status_code=400,
            code="upstream_missing",
            message=(
                "Cached FAHP result is malformed: criteria_labels and "
                "vikor_weight_vector have different lengths. Re-run "
                "POST /api/fahp/calculate-hierarchy."
            ),
        )
    if using_default_decision_matrix and cached_labels != expected_labels:
        # The literature decision matrix columns are in VIKOR_CRITERIA_LABELS
        # order. A custom hierarchy with renamed/reordered leaves produces a
        # weight vector in a different order; pairing it with the default
        # matrix would attach every weight to the wrong column without any
        # error. Force the caller to supply a matching decision matrix.
        raise ApiError(
            status_code=400,
            code="upstream_missing",
            message=(
                f"Cached FAHP leaf order {cached_labels} does not match the "
                f"order of the default VIKOR decision matrix {expected_labels}. "
                f"Either re-run POST /api/fahp/calculate-hierarchy with the "
                f"default hierarchy, or pass a custom decision_matrix whose "
                f"columns follow the cached FAHP order."
            ),
        )

    if payload and payload.decision_matrix:
        decision_matrix = _as_numeric_matrix(
            payload.decision_matrix, "decision_matrix"
        )
    else:
        decision_matrix = np.asarray(metadata_repo.VIKOR_DECISION_MATRIX, dtype=float)

    m_alternatives = decision_matrix.shape[0]
    if m_alternatives < 2:
        raise ApiError(
            status_code=400,
            code="invalid_input",
            message="decision_matrix needs at least two alternatives.",
        )
    if decision_matrix.min() < 1.0 or decision_matrix.max() > m_alternatives:
        raise ApiError(
            status_code=400,
            code="invalid_scale",
            message=(
                f"decision_matrix must be in RANK scale: integers from 1 to "
                f"{m_alternatives} (1 = most favourable for 'benefit', "
                f"1 = most dangerous for 'cost'). Got range "
                f"[{decision_matrix.min():g}, {decision_matrix.max():g}]. "
                f"Raw performance scores would invert the ranking."
            ),
        )

    if payload and payload.criteria_types:
        criteria_types = list(payload.criteria_types)
    else:
        criteria_types = list(metadata_repo.VIKOR_CRITERIA_TYPES)

    if payload and payload.target_vectors:
        target_vectors = _as_numeric_matrix(
            payload.target_vectors, "target_vectors"
        )
    else:
        try:
            target_vectors = np.asarray(
                metadata_repo.get_target_vectors_matrix(winning_model), dtype=float
            )
        except ValueError as exc:
            raise ApiError(
                status_code=400,
                code="upstream_missing",
                message=str(exc),
            ) from exc

    alternative_labels = (
        list(payload.alternative_labels)
        if payload and payload.alternative_labels
        else list(metadata_repo.VIKOR_STRATEGY_LABELS)
    )

    # -- cross-dimension checks -------------------------------------------
    n_criteria = weights.size

    if decision_matrix.shape[1] != n_criteria:
        raise ApiError(
            status_code=400,
            code="dimension_mismatch",
            message=(
                f"decision_matrix has {decision_matrix.shape[1]} columns but "
                f"FAHP produced {n_criteria} criteria weights."
            ),
        )
    if len(criteria_types) != n_criteria:
        raise ApiError(
            status_code=400,
            code="dimension_mismatch",
            message=(
                f"criteria_types has {len(criteria_types)} entries but there "
                f"are {n_criteria} criteria."
            ),
        )
    invalid_types = sorted(set(criteria_types) - {"benefit", "cost"})
    if invalid_types:
        raise ApiError(
            status_code=400,
            code="invalid_input",
            message=(
                f"criteria_types contains {invalid_types}; only 'benefit' and "
                f"'cost' are allowed."
            ),
        )
    if target_vectors.shape[0] != m_alternatives:
        raise ApiError(
            status_code=400,
            code="dimension_mismatch",
            message=(
                f"target_vectors has {target_vectors.shape[0]} rows but there "
                f"are {m_alternatives} alternative strategies."
            ),
        )
    if target_vectors.shape[1] != n_features:
        raise ApiError(
            status_code=400,
            code="dimension_mismatch",
            message=(
                f"target_vectors has {target_vectors.shape[1]} dimensions but "
                f"the {winning_model} centroids have {n_features}."
            ),
        )
    if len(alternative_labels) != m_alternatives:
        raise ApiError(
            status_code=400,
            code="dimension_mismatch",
            message=(
                f"alternative_labels has {len(alternative_labels)} entries but "
                f"the decision matrix has {m_alternatives} alternatives."
            ),
        )

    # -- run ---------------------------------------------------------------
    try:
        result = VikorService.execute_pipeline(
            session_id=session_id,
            decision_matrix=decision_matrix,
            weights=weights,
            criteria_types=criteria_types,
            centroids_raw=centroids_raw,
            target_vectors=target_vectors,
            data_min=data_min,
            data_max=data_max,
            data_distribution=data_distribution,
            alternative_labels=alternative_labels,
            beta=beta,
        )
    except ValueError as exc:
        # Shape/weight problems the service catches that we did not.
        raise ApiError(
            status_code=400,
            code="invalid_input",
            message=str(exc),
        ) from exc
    except Exception as exc:  # noqa: BLE001 - converted to a stable contract
        logger.exception("VIKOR pipeline failed for session %s", session_id)
        raise ApiError(
            status_code=500,
            code="internal_error",
            message=(
                "VIKOR failed while ranking the alternatives. This is a "
                "server-side failure; check the server log for the traceback."
            ),
        ) from exc

    session_store.set(session_id, "vikor_result", result)
    return result


@router.get("/result")
def get_vikor_result(
    session_id: str = Query(..., description="Session ID returned by /api/upload."),
    user=Depends(get_current_user),
):
    """Return the cached VIKOR ranking without re-running 121 x k scenarios."""
    assert_session_access(session_id, user)

    cached = session_store.get(session_id, "vikor_result")
    if cached is None:
        raise ApiError(
            status_code=404,
            code="result_not_ready",
            message=(
                f"No VIKOR result cached for session '{session_id}'. "
                f"Run POST /api/vikor/calculate first."
            ),
        )

    return cached


@router.get("/scenario")
def get_vikor_scenario(
    session_id: str = Query(...),
    cluster_index: int = Query(..., ge=0),
    v: float = Query(BASE_V, ge=0.0, le=1.0),
    beta: float = Query(BASE_BETA, ge=0.0, le=1.0),
    user=Depends(get_current_user),
):
    """Return ranking for ONE specific (v, beta) scenario, from cached sensitivity sweep."""
    assert_session_access(session_id, user)
    v = _snap_scenario_value(v, "v")
    beta = _snap_scenario_value(beta, "beta")
    report = session_store.get(session_id, f"stability_report:cluster_{cluster_index}")
    if report is None:
        raise ApiError(404, "result_not_ready", "Run VIKOR first.")
    try:
        result = find_scenario(report, v=v, beta=beta)
    except KeyError as exc:
        raise ApiError(400, "invalid_scenario", str(exc)) from exc
    return _jsonable_scenario(result)


@router.get("/scenario/all")
def get_all_clusters_scenario(
    session_id: str = Query(...),
    v: float = Query(BASE_V, ge=0.0, le=1.0),
    beta: float = Query(BASE_BETA, ge=0.0, le=1.0),
    user=Depends(get_current_user),
):
    """Return ranking for one (v, beta) scenario across ALL clusters.
    Used by frontend slider; purely a cache read, no recompute."""
    assert_session_access(session_id, user)
    v = _snap_scenario_value(v, "v")
    beta = _snap_scenario_value(beta, "beta")

    vikor = session_store.get(session_id, "vikor_result")
    if vikor is None:
        raise ApiError(404, "result_not_ready", "Run POST /api/vikor/calculate first.")

    n_clusters = vikor["total_clusters"]
    evaluations = []

    for c_idx in range(n_clusters):
        report = session_store.get(session_id, f"stability_report:cluster_{c_idx}")
        if report is None:
            raise ApiError(404, "result_not_ready",
                           f"No sweep cached for cluster {c_idx}.")
        try:
            result = find_scenario(report, v=v, beta=beta)
        except KeyError as exc:
            raise ApiError(400, "invalid_scenario", str(exc)) from exc

        original = next(
            (e for e in vikor["cluster_evaluations"] if e["cluster_index"] == c_idx),
            None,
        )
        if original is None:
            raise ApiError(
                status_code=500,
                code="invalid_cache",
                message=(
                    f"Cached VIKOR result is missing cluster {c_idx}. "
                    f"Re-run POST /api/vikor/calculate."
                ),
            )

        evaluations.append({
            "cluster_index": c_idx,
            "v": v,
            "beta": beta,
            "strategy_distances": original["strategy_distances"],
            "top_1_alternative_index": result["ranking"][0]["alternative_index"],
            "top_1_alternative_label": next(
                (item.get("alternative_label") for item in original["recommended_ranking"]
                 if item["alternative_index"] == result["ranking"][0]["alternative_index"]),
                None,
            ),
            "full_ranking": result["ranking"],
            "compromise_solutions": result["compromise_solutions"],
        })

    return {
        "v": v,
        "beta": beta,
        "total_clusters": len(evaluations),
        "cluster_evaluations": evaluations,
    }
