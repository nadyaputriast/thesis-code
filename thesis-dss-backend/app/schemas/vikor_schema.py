from pydantic import BaseModel, Field
from typing import List, Optional


class VikorGlobalAlternative(BaseModel):
    alternative_index: int
    alternative_label: str
    S: float = Field(..., description="Utility measure S_i.")
    R: float = Field(..., description="Regret measure R_i.")
    Q: float = Field(..., description="Compromise index Q_i (Q_base, no cluster distance).")
    rank: int = Field(..., ge=1, description="1 = best Q_i.")
    is_valid_compromise: bool


class VikorGlobalResponse(BaseModel):
    """
    Pure global VIKOR result: one decision matrix, one ranking.

    `v` is fixed at 0.5 and `beta` is always 0.0. There is no cluster
    distance, no per-cluster normalization, and no 121-scenario sweep.
    """
    v: float = Field(..., description="Compromise weight v; fixed at 0.5.")
    beta: float = Field(..., description="Always 0.0: global VIKOR ignores cluster distance.")
    criteria_labels: List[str]
    weights: List[float]
    alternatives: List[VikorGlobalAlternative]
    S: List[float] = Field(..., description="S_i aligned with alternative_index.")
    R: List[float] = Field(..., description="R_i aligned with alternative_index.")
    Q: List[float] = Field(..., description="Q_i aligned with alternative_index.")
    compromise_solutions: List[int]


class VikorDynamicRequest(BaseModel):
    """
    Optional dynamic payload for VIKOR. If omitted or partially omitted, 
    the system will automatically fall back to the literature defaults in metadata_repo.py.
    """
    decision_matrix: Optional[List[List[float]]] = Field(
        default=None, 
        description=(
            "Custom performance matrix (m alternatives x n criteria) in RANK scale (1..6): rank 1 = best for 'benefit', rank 1 = worst/most "
            "dangerous for 'cost'. Do NOT send raw scores -- they will be silently misinterpreted and the ranking will invert."
        )
    )
    criteria_types: Optional[List[str]] = Field(
        default=None, 
        description="List of 'benefit' or 'cost' string identifiers matching the n criteria."
    )
    target_vectors: Optional[List[List[float]]] = Field(
        default=None, 
        description="Custom ideal profile target vectors for each alternative strategy."
    )
    alternative_labels: Optional[List[str]] = Field(
        default=None,
        description="List of names for the alternatives/strategies."
    )