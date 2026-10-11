from pydantic import BaseModel, Field
from typing import List, Optional

class VikorDynamicRequest(BaseModel):
    """
    Optional dynamic payload for VIKOR. If omitted or partially omitted, 
    the system will automatically fall back to the literature defaults in metadata_repo.py.
    """
    decision_matrix: Optional[List[List[float]]] = Field(
        default=None, 
        description="Custom performance matrix (m alternatives x n criteria)."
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