from fastapi import APIRouter, Depends, HTTPException, Query, Body
import numpy as np

from app.schemas.vikor_schema import VikorDynamicRequest
from app.services.vikor_service import VikorService
from app.db.session_store import session_store
from app.db import metadata_repo
from app.dependencies.auth import get_current_user

router = APIRouter(
    prefix="/api/vikor",
    tags=["VIKOR Compromise Ranking"]
)

@router.post("/calculate")
def calculate_vikor_ranking(
	session_id: str = Query(..., description="Session ID returned by /api/upload."),
	payload: VikorDynamicRequest = Body(default=None, description="Optional custom VIKOR parameters."),
    user = Depends(get_current_user)
):
    # 1. Verify session and retrieve upstream pipeline results
    if not session_store.session_exists(session_id):
        raise HTTPException(status_code=404, detail="Session not found or expired. Call /api/upload first.")
    
    if not session_store.verify_ownership(session_id, user["company_id"]):
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found or expired. Call /api/upload first."
        )
            
    clustering_result = session_store.get(session_id, "clustering_result")
    fahp_result = session_store.get(session_id, "fahp_hierarchical_result")
    
    if not clustering_result or not fahp_result:
        raise HTTPException(
			status_code=400,
			detail="Missing upstream data. You must run POST /api/clustering/compare and POST /api/fahp/calculate-hierarchy first."
		)
    
    # 2. Extract dynamic inputs from previous steps
    try:
        weights = np.array(fahp_result["vikor_weight_vector"])
        centroids_raw = np.array(clustering_result["centroids_raw"])
        data_min = np.array(clustering_result["data_min"])
        data_max = np.array(clustering_result["data_max"])
        winning_model = clustering_result["winning_model"]
    except KeyError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Cached session data is missing expected field {e}. Try re-running /api/clustering/compare and /api/fahp/calculate-hierarchy for this session."
        )

    # 3. Resolve Payload vs Defaults (fallback logic)
    using_default_decision_matrix = not (payload and payload.decision_matrix)
    
    if payload and payload.decision_matrix:
        decision_matrix = np.array(payload.decision_matrix)
    else:
        decision_matrix = np.array(metadata_repo.VIKOR_DECISION_MATRIX)
    
    if payload and payload.criteria_types:
        criteria_types = payload.criteria_types
    else:
        criteria_types = metadata_repo.VIKOR_CRITERIA_TYPES
    
    if payload and payload.target_vectors:
        target_vectors = np.array(payload.target_vectors)
    else:
        # dynamically fetch the correct target vectors based on the winning clustering
        target_vectors = np.array(metadata_repo.get_target_vectors_matrix(winning_model))
        
    if payload and payload.alternative_labels:
        alternative_labels = payload.alternative_labels
    else:
        alternative_labels = metadata_repo.VIKOR_STRATEGY_LABELS
        
    # 4. Criteria label alignment check (conditional)
    if using_default_decision_matrix:
        fahp_labels = list(fahp_result.get("criteria_labels", []))
        expected_labels = list(metadata_repo.VIKOR_CRITERIA_LABELS)

        if not fahp_labels:
            raise HTTPException(
                status_code=400,
                detail="FAHP result is missing 'criteria_labels'. Re-run "
                       "POST /api/fahp/calculate-hierarchy."
            )

        if fahp_labels != expected_labels:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Criteria label mismatch. FAHP produced weights ordered "
                    f"as {fahp_labels}, but the default VIKOR decision matrix "
                    f"expects criteria in the order {expected_labels}. "
                    f"Either re-run FAHP with the default hierarchy, or "
                    f"supply a custom decision_matrix whose column order "
                    f"matches the FAHP weight vector."
                )
            )
            
    # 5. Dimension alignment validation
    n_criteria_fahp = len(weights)
    
    if decision_matrix.shape[1] != n_criteria_fahp:
        raise HTTPException(
			status_code=400,
			detail=f"Dimension mismatch: The decision matrix has {decision_matrix.shape[1]} columns, but the FAHP pipeline produced {n_criteria_fahp} criteria weights."
		)
        
    if len(criteria_types) != n_criteria_fahp:
        raise HTTPException(
			status_code=400,
			detail=f"Dimension mismatch: You provided {len(criteria_types)} criteria types, but there are {n_criteria_fahp} criteria."
		)
        
    if target_vectors.shape[0] != decision_matrix.shape[0]:
        raise HTTPException(
			status_code=400,
			detail=f"Dimension mismatch: You provided {target_vectors.shape[0]} target vectors, but there are {decision_matrix.shape[0]} alternative strategies."
		)
        
    if target_vectors.shape[1] != centroids_raw.shape[1]:
        raise HTTPException(
			status_code=400,
			detail=f"Dimension mismatch: Target vectors have {target_vectors.shape[1]} dimensions, but the clustering centroids have {centroids_raw.shape[1]} dimensions ({winning_model})."
		)
        
    if len(alternative_labels) != decision_matrix.shape[0]:
        raise HTTPException(
            status_code=400,
            detail=f"alternative_labels has {len(alternative_labels)} entries, "
                f"but decision matrix has {decision_matrix.shape[0]} alternatives."
        )

    # 6. Execute the core VIKOR service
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
            alternative_labels=alternative_labels
        )
        
        # cache the final result in the session
        session_store.set(session_id, "vikor_result", result)
        
        return result
    
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {str(e)}")