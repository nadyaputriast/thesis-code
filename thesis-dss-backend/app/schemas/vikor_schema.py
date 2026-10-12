from pydantic import BaseModel, Field
from typing import List, Optional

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