from pydantic import BaseModel, Field, field_validator, model_validator
from typing import List, Optional

class PairwiseComparison(BaseModel):
    i: int = Field(..., ge=0, description="Index of the first criterion (0-based).")
    j: int = Field(..., ge=0, description="Index of the second criterion (0-based).")
    intensity: int = Field(
        ..., ge=1, le=9,
        description="Saaty 1-9 scale: how much more importand criterion i is than criterion j. "
                    "1 = equally important, 9 = extremely more important."
    )
    
    @field_validator('j')
    def validate_i_less_than_j(cls, j, info):
        i = info.data.get('i')
        if i is not None and j <= i:
            raise ValueError(
                f"Every comparison must have i < j (got i={i}, j={j}). "
                f"Only the upper triangle is ever collected from the expert -- "
                f"if you have a 'j vs i' judgment, submit it as (i=j_here, j=i_here) instead, "
                f"or check that your form isn't asking the same pair twice."
            )
        return j
    
# What is send to the API
class FAHPRequest(BaseModel):
    """
    The incoming request containing the expert's pairwise comparison matrix.
    """
    n_criteria: int = Field(..., ge=2, description="Number of criteria/subcriteria being compared(n).")
    criteria_labels: Optional[List[str]] = Field(
        default=None,
        description="Optional display names for the criteria, in index order (labels[0] = criterion 0, etc). "
                    "Length must equal n_criteria if provided."
    )
    comparisons: List[PairwiseComparison] = Field(
        ...,
        description="Exactly n_criteria*(n_criteria-1)/2 comparisons, one per (i,j) pair with i<j, no duplicates, none missing"
    )
    
    @field_validator('criteria_labels')
    def validate_labels_length(cls, labels, info):
        n = info.data.get('n_criteria')
        if labels is not None and n is not None and len(labels) != n:
            raise ValueError(
                 f"criteria_labels has {len(labels)} entries but n_criteria={n} -- "
                f"these must match exactly (one label per criterion index)."
            )
        return labels
    
    @model_validator(mode='after')
    def validate_comparisons_complete_and_unique(self):
        n = self.n_criteria
        expected_count = n * (n - 1) // 2
        
        seen = set()
        out_of_range = []
        for c in self.comparisons:
            if c.i >= n or c.j >=n:
                out_of_range.append((c.i, c.j))
                continue
            key = (c.i, c.j)
            if key in seen:
                raise ValueError(
                    f"Pair (i={c.i}, j={c.j}) was submitted more than once. "
                    f"Each pair must appear exactly once."
                )
            seen.add(key)
        if out_of_range:
            raise ValueError(
                f"Comparison(s) {out_of_range} reference a criterion index outside "
                f"the valid range for n_criteria={n} (valid indices: 0..{n - 1})."
            )
        
        if len(self.comparisons) != expected_count:
            raise ValueError(
                f"n_criteria={n} requires exactly {expected_count} comparisons "
                f"(n*(n-1)/2), but {len(self.comparisons)} were submitted."
            )
        
        missing = [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in seen]
        if missing:
            raise ValueError(
                f"Missing comparison(s) for pair(s): {missing}. Every (i,j) with i<j must be answered exactly once."
            )
        
        return self
        

# What API sends back to the FE
class FAHPWeightResult(BaseModel):
    """
    The detailed weight output for a single criterion.
    """
    rank: int
    label: str
    wL: float
    wM: float
    wU: float
    crisp: float
    normalized: float

class FAHPResponse(BaseModel):
    """
    The final output payload returned to the frontend.

    Field names here must match the keys returned by
    FAHPService.execute_pipeline() exactly (app/services/fahp_service.py).
    response_model validation is strict on required fields -- a mismatch
    causes every successful request to fail with a 500 from FastAPI
    itself, before the route's own try/except blocks ever run.
    """
    consistency_ratio: float = Field(..., description="The calculated Saaty CR.")
    is_consistent: bool = Field(..., description="True if CR <= 0.1.")
    optimization_converged: bool = Field(
        ..., description="True if the from-scratch SLSQP solver converged within max_iter. "
            "If False, the weights should NOT be trusted -- see fahp_service.py."
    )
    n_iterations: int = Field(..., description="Number of outer SLSQP iterations completed.")
    J_final: float = Field(..., description="Final objective value J(w*) at the solution (Eq. 6.13).")
    weights: List[FAHPWeightResult] = Field(..., description="The ranked list of criteria weights.")