from pydantic import BaseModel, Field
from typing import List

class SensitivityCell(BaseModel):
    v: float
    beta: float
    top_rank_alternative: int
    spearman_rho: float
    top_stable: bool

class SensitivityResponse(BaseModel):
    trs_full_percent: float
    trs_unique_percent: float
    baseline_v: float
    baseline_beta: float
    v_values: List[float]
    beta_values: List[float]
    cells: List[SensitivityCell] = Field(
        ...,
        description="Flat list of (v, beta) results. Frontend filters/pivots "
                    "as needed. Flat design avoids JSON float-key stringification "
                    "(e.g. 0.5 -> '0.5') that breaks direct grid[0.5][0.2] indexing."
    )