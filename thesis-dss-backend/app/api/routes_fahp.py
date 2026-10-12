from fastapi import APIRouter, Depends, HTTPException, Query, Body
from typing import Optional

# Import your newly created schemas
from app.schemas.fahp_schema import FAHPRequest, FAHPResponse, CriteriaNode, FAHPFullResponse
from app.services.fahp_service import FAHPService
from app.db.session_store import session_store
from app.dependencies.auth import get_current_user

# Create the router instance
router = APIRouter(
    prefix="/api/fahp",
    tags=["FAHP Weighting"]
)

@router.post("/calculate", response_model=FAHPResponse)
def calculate_fahp_weights(
    request: FAHPRequest,
        session_id: str = Query(..., description="Session ID returned by /api/upload."),
        user = Depends(get_current_user)
):    
    """
    Receives an expert's pairwise comparison matrix, checks consistency,
    and extracts the optimal crisp weights using Modified Fuzzy LLSM,
    solved by the from-scratch SLSQP implementation (app/core/fahp/slsqp/).
    
    Result is cached in session_store under "fahp_result" so
    routes_vikor.py can pull `weights` straight from the session
    (per backend_roadmap_implementation.md A2.4) instead of requiring
    the frontend to re-send the full weight vector on every later call.
    """
    if not session_store.session_exists(session_id):
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found or expired. Call /api/upload first."
        )
    
    if not session_store.verify_ownership(session_id, user["company_id"]):
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found or expired. Call /api/upload first."
        )
            
    intensity_matrix = FAHPService.build_intensity_matrix_from_comparison(
        n_criteria=request.n_criteria,
        comparisons=request.comparisons,
    )
    
    try:
        # Pass the validated data directly into your Service Layer
        result = FAHPService.execute_pipeline(
            intensity_matrix=intensity_matrix,
            criteria_labels=request.criteria_labels
        )
        
        session_store.set(session_id, "fahp_result", result)

        # Return the result, which FastAPI automatically validates against FAHPResponse
        return result

    except ValueError as e:
        # Catch mathematical inconsistencies (e.g., CR >= 0.1) and return a 400 Bad Request
        raise HTTPException(status_code=400, detail=str(e))

    except RuntimeError as e:
        # Catch non-convergence from the from-scratch SLSQP solver and return a 500
        raise HTTPException(status_code=500, detail=str(e))

    except Exception as e:
        # Catch any unexpected errors
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {str(e)}")
    
@router.post("/calculate-hierarchy", response_model=FAHPFullResponse)
def calculate_hierarchy(
    session_id: str = Query(..., description="Session ID returned by /api/upload"),
    root_node: Optional[CriteriaNode] = Body(default=None, description="Optional custom FAHP Tree"),
    user = Depends(get_current_user)
):
    if not session_store.session_exists(session_id):
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found or expired. Call /api/upload first."
        )
        
    if not session_store.verify_ownership(session_id, user["company_id"]):
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found or expired. Call /api/upload first."
        )
               
    try:
        # Pydantic's model_dump() converts the recursive object into a pure dictionary
        node_dict = root_node.model_dump() if root_node else None
        
        # Execute the pipeline with the provided or default hierarchy
        result = FAHPService.run_full_pipeline(node_dict)
        
        # Cache the resulting weights and label order for VIKOR
        session_store.set(session_id, "fahp_hierarchical_result", result)
        
        return result
    
    except ValueError as e:
        # Catch mathematical inconsistencies (e.g., CR >= 0.1) and return a 400 Bad Request
        raise HTTPException(status_code=400, detail=str(e))

    except RuntimeError as e:
        # Catch non-convergence from the from-scratch SLSQP solver and return a 500
        raise HTTPException(status_code=500, detail=str(e))

    except Exception as e:
        # Catch any unexpected errors
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {str(e)}")