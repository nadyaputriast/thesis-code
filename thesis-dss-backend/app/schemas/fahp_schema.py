from pydantic import BaseModel, Field, field_validator, model_validator
from typing import List, Literal, Optional, Dict

def _validate_pairwise_comparisons_complete(n: int, comparisons: list, context: str) -> None:
    expected_count = n * (n - 1) // 2
    seen = set()
    out_of_range = []
    for c in comparisons:
        if c.i >= n or c.j >= n:
            out_of_range.append((c.i, c.j))
            continue
        key = (c.i, c.j)
        if key in seen:
            raise ValueError(
                f"{context}: pair(i={c.i}, j={c.j}) was submitted more than once."
            )
        seen.add(key)
    
    if out_of_range:
        raise ValueError(
            f"{context}: comparison(s) {out_of_range} reference an index outside the valid range (0..{n - 1} for {n} items at this level)."
        )
    
    if len(comparisons) != expected_count:
        raise ValueError(
            f"{context}: {n} items require exactly {expected_count} comparisons (n*(n-1)/2), but {len(comparisons)} were submitted."
        )
    
    missing = [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in seen]
    if missing:
        raise ValueError(
             f"{context}: missing comparison(s) for pair(s): {missing}."
        )
    
class PairwiseComparison(BaseModel):
    i: int = Field(..., ge=0, description="Index of the first criterion (0-based).")
    j: int = Field(..., ge=0, description="Index of the second criterion (0-based).")
    intensity: int = Field(
        ..., ge=1, le=9,
        description="Saaty 1-9 scale: how much more important the preferred criterion is than the other one. 1 = equally important, 9 = extremely more important."
    )
    preferred: Literal["i", "j"] = Field(
        default="i",
        description=(
            "Which side the intensity favours. 'i' (default) means criterion i "
            "is `intensity` times more important than criterion j, so a_ij = "
            "intensity. 'j' means j is `intensity` times more important than i, "
            "so a_ij = 1/intensity. Without this, a form that enforces i < j "
            "could never express the 1/3, 1/5, 1/7 judgments that pairwise "
            "matrices are full of."
        ),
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
    n_criteria: int = Field(
        ...,
        ge=2,
        le=10,
        description=(
            "Number of criteria/subcriteria being compared (n). Capped at 10 "
            "because the Saaty random-index table only defines RI for n <= 10; "
            "beyond that CR is undefined and the request must be split."
        ),
    )
    criteria_labels: Optional[List[str]] = Field(
        default=None,
        description="Optional display names for the criteria, in index order (labels[0] = criterion 0, etc). Length must equal n_criteria if provided."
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
                f"criteria_labels has {len(labels)} entries but n_criteria={n} -- these must match exactly (one label per criterion index)."
            )
        return labels
    
    @model_validator(mode='after')
    def validate_comparisons_complete_and_unique(self):
        _validate_pairwise_comparisons_complete(
            self.n_criteria, self.comparisons, context=f"FAHPRequest (n_cirteria={self.n_criteria})",
        )
        
        return self
        

# What API sends back to the FE
class FAHPWeightResult(BaseModel):
    """
    The detailed weight output for a single criterion.
    """
    rank: int
    label: str
    criteria_index: int = Field(
        ...,
        description=(
            "0-based index of this criterion in the submitted criteria order. "
            "The list itself is sorted by normalized weight descending, so this "
            "field is the only safe way to map a weight back to its input row."
        ),
    )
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
    
class CriteriaNode(BaseModel):
    """
    Recursive schema to accept dynamic FAHP hierarchy trees from the frontend.
    """
    label: str = Field(..., description="Name of the name or subcriterion")
    comparisons: Optional[List[PairwiseComparison]] = Field(
        default=None,
        description="Pairwise comparisons among this node's own children (indices are positions within THIS node's children list, 0-based). Use this for any input coming from a live frotend form."
    )
    matrix: Optional[List[List[float]]] = Field(
        default=None,
        description="A pre-assembled crisp Saaty matrix, sized (len(children) x len(children)). Internal/literature-data use only -- a live frontend form should use `comparisons` instead."
    )
    children: Optional[List['CriteriaNode']] = Field(
        default_factory=list,
        description="Child criteria (recursive). Empty list = leaf node"
    )
    
    @model_validator(mode='after')
    def validate_matrix_xor_comparisons(self):
        n_children = len(self.children) if self.children else 0
        has_matrix = self.matrix is not None
        has_comparisons = self.comparisons is not None
        
        if n_children == 0:
            if has_matrix or has_comparisons:
                raise ValueError(
                    f"Leaf node '{self.label}' (no children) must not supply 'matrix' or 'comparisons' -- there is nothing to compare."
                )
            return self

        if n_children == 1:
            raise ValueError(
                f"Node '{self.label}' has only one child. A hierarchy level needs at least two criteria; add another child or make this node a leaf."
            )

        if n_children > 10:
            raise ValueError(
                f"Node '{self.label}' has {n_children} children. The Saaty RI table "
                "only defines RI for n <= 10; split this level into subcriteria."
            )
        
        if has_matrix and has_comparisons:
            raise ValueError(
                f"Node '{self.label}' supplied BOTH 'matrix' and 'comparisons' -- provide exactly one, not both."
            )
            
        if not has_matrix and not has_comparisons:
            raise ValueError(
                f"Node '{self.label}' has {n_children} children but supplied neither 'matrix' nor 'comparisons' -- exactly one is required to compare them."
            )
        
        if has_matrix:
            if len(self.matrix) != n_children or any(len(row) != n_children for row in self.matrix):
                raise ValueError(
                    f"Node '{self.label}' has {n_children} children but 'matrix' is not {n_children}x{n_children} (got {len(self.matrix)} rows)."
                )
        
        else:
            _validate_pairwise_comparisons_complete(
                n_children,
                self.comparisons,
                context=f"Node '{self.label}' ({n_children} children)",
            )
        
        return self
    
class FAHPFullResponse(BaseModel):
    """
    Final response for the FAHP pipeline, ready to be consumed by VIKOR.
    """
    weights_dict: Dict[str, float] = Field(..., description="Global weights mapping {label: weight}.")
    vikor_weight_vector: List[float] = Field(..., description="Ordered weight array for VIKOR input.")
    criteria_labels: List[str] = Field(..., description="The exact column order generated for VIKOR.")
    consistency_log: Dict[str, Dict] = Field(
        default_factory=dict,
        description="CR dan status konsistensi per level hierarki FAHP. "
                    "Format: {level_label: {n, CR, is_consistent, "
                    "n_iterations, J_final}}."
    )