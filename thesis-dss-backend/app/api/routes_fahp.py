import logging
from typing import Optional

from fastapi import APIRouter, Body, Depends, Query

from app.api.errors import ApiError, assert_session_access
from app.db.session_store import session_store
from app.dependencies.auth import get_current_user
from app.schemas.fahp_schema import (
    CriteriaNode,
    FAHPFullResponse,
    FAHPRequest,
    FAHPResponse,
)
from app.services.fahp_service import FAHPService
from app.services.vikor_service import invalidate_vikor_cache

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/fahp", tags=["FAHP Weighting"])


def _validate_hierarchy_labels(root: CriteriaNode) -> None:
    """
    Labels key the flattened weight vector, so duplicates would silently
    overwrite a weight in run_full_pipeline. The frontend checks this too, but
    the API is the contract: a direct client must not be able to submit a tree
    that loses a criterion.
    """
    labels: list[str] = []
    stack = [root]
    while stack:
        node = stack.pop()
        labels.append(node.label)
        stack.extend(node.children or [])

    seen: set[str] = set()
    duplicates: set[str] = set()
    for label in labels:
        if not label.strip():
            raise ApiError(
                status_code=400,
                code="invalid_hierarchy",
                message="Every criterion needs a non-empty label.",
            )
        if label in seen:
            duplicates.add(label)
        seen.add(label)

    if duplicates:
        raise ApiError(
            status_code=400,
            code="invalid_hierarchy",
            message=(
                "Duplicate criterion labels: "
                + ", ".join(sorted(duplicates))
                + ". Labels key the weight vector, so they must be unique."
            ),
        )


@router.post("/calculate", response_model=FAHPResponse)
def calculate_fahp_weights(
    request: FAHPRequest,
    session_id: str = Query(..., description="Session ID returned by /api/upload."),
    user=Depends(get_current_user),
):
    """
    Flat FAHP: weight an arbitrary list of criteria from one pairwise matrix.

    Scope note: this is a standalone calculator. It does NOT produce the
    weight vector VIKOR consumes -- that is `/calculate-hierarchy`, whose
    leaf labels must match metadata_repo.VIKOR_CRITERIA_LABELS. The result
    is cached under "fahp_result" only; /api/vikor/calculate deliberately
    ignores it unless its labels line up (it will say so instead of
    reporting a generic "missing upstream data").
    """
    assert_session_access(session_id, user)

    intensity_matrix = FAHPService.build_intensity_matrix_from_comparison(
        n_criteria=request.n_criteria,
        comparisons=request.comparisons,
    )
    
    try:
        result = FAHPService.execute_pipeline(
            intensity_matrix=intensity_matrix,
            criteria_labels=request.criteria_labels,
        )
    except ValueError as e:
        # CR > 0.1, non-positive entries, unsupported n, etc. All of these are
        # fixable by the expert editing the matrix, so 400 + a stable code.
        raise ApiError(
            status_code=400,
            code="inconsistent_matrix",
            message=str(e),
        ) from e
    except RuntimeError as e:
        # The optimizer failing is *our* problem, not the client's input.
        logger.exception("FAHP solver failed for session %s", session_id)
        raise ApiError(
            status_code=500,
            code="solver_failed",
            message=(
                "The FAHP optimizer did not converge. This is a server-side "
                "failure, not a problem with your pairwise comparisons. "
                "Re-run the request; if it keeps failing, report it."
            ),
        ) from e

    session_store.set(session_id, "fahp_result", result)
    # A standalone flat FAHP does not feed VIKOR (different label set), but if
    # anything downstream was cached it is still safer to drop it than serve a
    # stale ranking.
    invalidate_vikor_cache(session_id)
    return result


@router.post("/calculate-hierarchy", response_model=FAHPFullResponse)
def calculate_hierarchy(
    session_id: str = Query(..., description="Session ID returned by /api/upload"),
    root_node: Optional[CriteriaNode] = Body(
        default=None,
        description="Optional custom FAHP tree. Omit to use the configured default hierarchy.",
    ),
    user=Depends(get_current_user),
):
    """
    Hierarchical FAHP: weight the tree (main criteria + subcriteria) and
    flatten it to the 8 leaf criteria VIKOR expects.

    This is the endpoint the FAHP page uses. Its result is what
    /api/vikor/calculate reads.
    """
    assert_session_access(session_id, user)

    if root_node is not None:
        _validate_hierarchy_labels(root_node)
        if len(root_node.children or []) < 2:
            raise ApiError(
                status_code=400,
                code="invalid_hierarchy",
                message=(
                    "The hierarchy root needs at least two child criteria. A root "
                    "with zero children is a single leaf, and a root with one child "
                    "has no pairwise matrix to solve."
                ),
            )

    try:
        node_dict = root_node.model_dump() if root_node else None
        result = FAHPService.run_full_pipeline(node_dict)
    except ValueError as e:
        raise ApiError(
            status_code=400,
            code="inconsistent_matrix",
            message=str(e),
        ) from e
    except RuntimeError as e:
        logger.exception("FAHP hierarchy solver failed for session %s", session_id)
        raise ApiError(
            status_code=500,
            code="solver_failed",
            message=(
                "The FAHP optimizer did not converge on one of the hierarchy "
                "levels. This is a server-side failure; the pairwise matrices "
                "passed the consistency check but the solver still failed."
            ),
        ) from e

    session_store.set(session_id, "fahp_hierarchical_result", result)
    # VIKOR and the sensitivity sweeps were computed from the old weights.
    invalidate_vikor_cache(session_id)
    return result


@router.get("/result", response_model=FAHPFullResponse)
def get_fahp_result(
    session_id: str = Query(..., description="Session ID returned by /api/upload."),
    user=Depends(get_current_user),
):
    """
    Return the cached hierarchical FAHP result without re-solving.

    Needed because the optimizer is deterministic but not free, and a page
    reload must not silently re-run it or lose the weights the VIKOR step
    depends on.
    """
    assert_session_access(session_id, user)

    cached = session_store.get(session_id, "fahp_hierarchical_result")
    if cached is None:
        raise ApiError(
            status_code=404,
            code="result_not_ready",
            message=(
                f"No FAHP result cached for session '{session_id}'. "
                f"Run POST /api/fahp/calculate-hierarchy first."
            ),
        )

    return cached