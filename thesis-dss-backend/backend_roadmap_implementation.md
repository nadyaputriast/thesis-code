# Post-SLSQP Roadmap — Backend Integration → Frontend

**Milestone trigger:** SLSQP solver (linalg_core, gradient, bfgs, qp_subproblem, line_search, solver) is fully implemented and validated.

**Next focus:** Complete Backend (FastAPI) integration, then Frontend (Next.js) development.

---

## Phase A: Backend Integration (Core Algorithms → Services/API)

After SLSQP is done, all algorithm modules (`core/`) are either complete or ready to be refined. Phase A focuses on **orchestrating** these modules via the **Services Layer** and exposing them via **API Routes**.

### A1. Service Layer Implementation

Service files are thin wrappers that:
- Call core algorithm modules
- Manage session/in-memory state
- Handle error cases gracefully
- Return structured data ready for API responses

**Files to implement (in order):**

#### A1.1 `app/services/clustering_service.py`
```python
def run_clustering_comparison(session_id: str, df_transactions: pd.DataFrame) -> dict:
    """
    Input: Transaction DataFrame
    Output: {
      'status': 'success' | 'error',
      'rfm': {
        'centroids': np.ndarray,
        'labels': np.ndarray,
        'silhouette_score': float,
        'optimal_k': int
      },
      'lrfm': {
        'centroids': np.ndarray,
        'labels': np.ndarray,
        'silhouette_score': float,
        'optimal_k': int
      },
      'winner': 'rfm' | 'lrfm',
      'selected_centroids': np.ndarray,
      'selected_labels': np.ndarray,
      'normalization_params': {...}  # Z-score mean/std for later inverse transforms
    }
    """
    # 1. Clean and preprocess data
    # 2. Extract RFM features (normalized)
    # 3. Run K-Means++ + Elbow + Silhouette for RFM
    # 4. Extract LRFM features (normalized)
    # 5. Run K-Means++ + Elbow + Silhouette for LRFM
    # 6. Compare silhouette scores, select winner
    # 7. Store result in session_store with session_id
    # 8. Return structured output
```

**Validation:** Test end-to-end with sample CSV data. Verify output structure matches.

---

#### A1.2 `app/services/fahp_service.py`
```python
def run_fahp_optimization(session_id: str, expert_judgments_matrix: np.ndarray, 
                          n_criteria: int, n_subcriteria: int) -> dict:
    """
    Input: 
      - expert_judgments_matrix (n_criteria × n_criteria): intensity values 1-9
      - n_criteria, n_subcriteria: dimensions
    Output: {
      'status': 'success' | 'error',
      'cr': float,  # Consistency Ratio
      'cr_valid': bool,  # True if CR <= 0.1
      'weights': np.ndarray,  # (n_criteria + n_subcriteria vector)
      'weights_fuzzy': list,  # For debugging: fuzzy TFN before defuzzification
      'slsqp_iterations': int,
      'slsqp_converged': bool,
      'objective_final': float
    }
    """
    # 1. Convert expert judgments to fuzzy pairwise comparison matrix
    # 2. Check CR (consistency ratio)
    # 3. If CR > 0.1, return error status (ask expert to re-judge)
    # 4. Extract defuzzified crisp matrix
    # 5. Call solve_slsqp (objective function + 5 constraints)
    # 6. If SLSQP fails to converge, attempt fallback or return error
    # 7. Defuzzify optimized weights via CoA
    # 8. Normalize weights (sum = 1)
    # 9. Store in session, return structured output
```

**Validation:** Test with sample expert questionnaire data. Verify CR check works (reject if CR > 0.1).

---

#### A1.3 `app/services/vikor_service.py`
```python
def run_vikor_ranking(session_id: str, expert_ratings: np.ndarray, 
                      weights: np.ndarray, cluster_centroids: np.ndarray,
                      selected_feature_type: str,  # 'rfm' or 'lrfm'
                      target_vectors: dict,  # strategy target vectors
                      v: float = 0.5, beta: float = 0.5) -> dict:
    """
    Per cluster, rank marketing strategies via modified VIKOR.
    
    Input:
      - expert_ratings (n_criteria_subcriteria × n_strategies): rankings 1-6
      - weights: from FAHP (n_criteria_subcriteria vector)
      - cluster_centroids: from clustering (n_clusters × n_features)
      - target_vectors: heuristic ideals per strategy
      - v, beta: VIKOR parameters
    
    Output: {
      'status': 'success' | 'error',
      'results_per_cluster': [
        {
          'cluster_id': int,
          'cluster_size': int,
          'rankings': [...],  # sorted strategies with Q' values
          'best_strategy': str,
          'is_valid_compromise': bool,
          'acceptable_advantage': bool,
          'acceptable_stability': bool,
          'fitness_values': {...}
        },
        ...
      ],
      'global_rankings': {...}  # If needed, aggregate across clusters
    }
    """
    # Per cluster:
    # 1. Compute decision matrix X (n_criteria × n_strategies)
    # 2. Extract f*, f- (ideal values)
    # 3. Compute S_i, R_i, Q_i (standard VIKOR)
    # 4. Compute cluster fitness via cosine similarity
    # 5. Compute Q'_i (modified VIKOR with fitness)
    # 6. Rank strategies (ascending Q')
    # 7. Validate compromise solution
    # 8. Store results
```

**Validation:** Test with sample cluster data. Verify rankings differ between clusters (fitness-aware).

---

#### A1.4 `app/services/sensitivity_service.py`
```python
def run_sensitivity_analysis(session_id: str, expert_ratings: np.ndarray, 
                             weights: np.ndarray, vikor_results_baseline: dict,
                             v_range: list = None, beta_range: list = None) -> dict:
    """
    Sweep 121 combinations of (v, β), compute TRS and Spearman's ρ.
    
    Input:
      - VIKOR baseline results (for v=0.5, β=0.5)
      - v_range, beta_range: parameter ranges (default: 0 to 1 step 0.1)
    
    Output: {
      'status': 'success' | 'error',
      'trs_per_cluster': [...],  # Top Rank Stability percentage per cluster
      'mean_trs': float,
      'spearman_per_cluster': [...],  # Avg Spearman's ρ per cluster
      'mean_spearman': float,
      'detailed_matrix': {  # Optional: 11x11 matrix of TRS/Spearman values
        'v_values': [...],
        'beta_values': [...],
        'trs_matrix': np.ndarray,  # 11x11
        'spearman_matrix': np.ndarray  # 11x11
      }
    }
    """
    # 1. Loop over all (v, β) combinations
    # 2. For each combo, recompute VIKOR rankings
    # 3. Compare against baseline:
    #    - TRS: % of (v,β) where top-ranked strategy unchanged
    #    - Spearman: rank correlation of full ranking vs baseline
    # 4. Aggregate results
    # 5. Return summary + detailed heatmap data for visualization
```

**Validation:** Test with baseline results. Verify TRS and Spearman are computed correctly.

---

#### A1.5 `app/services/export_service.py`
```python
def export_results_csv(session_id: str, format: str = 'csv') -> str:
    """
    Export full analysis results (clustering, FAHP, VIKOR, sensitivity).
    
    Output formats:
      - 'csv': Multiple CSV files (one per analysis component)
      - 'json': Single JSON file with all results
      - 'excel': Single Excel workbook with multiple sheets
    
    Returns: file path or bytes (depending on deployment model)
    """

def export_report_pdf(session_id: str) -> bytes:
    """Generate PDF report summarizing all analyses."""
```

---

### A2. API Layer (Routes)

Once services are ready, expose them via FastAPI endpoints.

#### A2.1 `app/api/routes_upload.py`
```python
@router.post("/upload")
async def upload_transaction_data(
    file: UploadFile = File(...),
    session_id: str = Query(...)
) -> dict:
    """
    Endpoint: POST /api/upload
    
    Request: 
      - file: CSV with columns [Customer_ID, Transaction_Date, Transaction_Amount, ...]
      - session_id: unique session identifier
    
    Response: {
      'status': 'success' | 'error',
      'message': str,
      'data_summary': {
        'n_customers': int,
        'n_transactions': int,
        'date_range': {...},
        'preprocessing_status': 'completed' | 'error'
      }
    }
    """
    try:
        # 1. Validate file format
        # 2. Load CSV
        # 3. Call data_cleaning pipeline (from core)
        # 4. Store in session_store[session_id]
        # 5. Return summary
    except Exception as e:
        return {'status': 'error', 'message': str(e)}
```

---

#### A2.2 `app/api/routes_clustering.py`
```python
@router.post("/clustering/compare")
async def compare_clustering(
    session_id: str = Query(...)
) -> dict:
    """
    Endpoint: POST /api/clustering/compare
    
    Trigger RFM vs LRFM comparison using uploaded data.
    
    Response: {
      'status': 'success' | 'error',
      'rfm_silhouette': float,
      'lrfm_silhouette': float,
      'winner': 'rfm' | 'lrfm',
      'optimal_k': int,
      'summary': str
    }
    """
    try:
        df = session_store[session_id]['raw_data']
        result = clustering_service.run_clustering_comparison(session_id, df)
        session_store[session_id]['clustering_result'] = result
        return result
    except Exception as e:
        return {'status': 'error', 'message': str(e)}

@router.get("/clustering/result")
async def get_clustering_result(session_id: str = Query(...)) -> dict:
    """Retrieve cached clustering result."""
    return session_store[session_id]['clustering_result']
```

---

#### A2.3 `app/api/routes_fahp.py`
```python
@router.post("/fahp/submit-questionnaire")
async def submit_fahp_questionnaire(
    session_id: str = Query(...),
    request: FahpQuestionnaireRequest  # Pydantic schema with expert judgments
) -> dict:
    """
    Endpoint: POST /api/fahp/submit-questionnaire
    
    Input: Expert pairwise comparison judgments (intensity 1-9 per pair).
    
    Response: {
      'status': 'success' | 'error',
      'cr': float,
      'cr_valid': bool,
      'message': str,
      'weights': [...] if success
    }
    """
    try:
        result = fahp_service.run_fahp_optimization(
            session_id, 
            request.judgments_matrix, 
            request.n_criteria, 
            request.n_subcriteria
        )
        session_store[session_id]['fahp_result'] = result
        return result
    except Exception as e:
        return {'status': 'error', 'message': str(e)}

@router.get("/fahp/result")
async def get_fahp_result(session_id: str = Query(...)) -> dict:
    """Retrieve FAHP weights and CR validation."""
    return session_store[session_id]['fahp_result']
```

---

#### A2.4 `app/api/routes_vikor.py`
```python
@router.post("/vikor/compute-rankings")
async def compute_vikor_rankings(
    session_id: str = Query(...),
    request: VikorRequest  # Pydantic schema with expert strategy ratings, v, beta
) -> dict:
    """
    Endpoint: POST /api/vikor/compute-rankings
    
    Compute strategy rankings per cluster via modified VIKOR.
    
    Response: {
      'status': 'success' | 'error',
      'results_per_cluster': [
        {
          'cluster_id': int,
          'best_strategy': str,
          'ranking': [...],
          'is_valid': bool
        },
        ...
      ]
    }
    """
    try:
        weights = session_store[session_id]['fahp_result']['weights']
        centroids = session_store[session_id]['clustering_result']['selected_centroids']
        result = vikor_service.run_vikor_ranking(
            session_id, 
            request.expert_ratings,
            weights,
            centroids,
            request.feature_type,
            request.target_vectors,
            request.v,
            request.beta
        )
        session_store[session_id]['vikor_result'] = result
        return result
    except Exception as e:
        return {'status': 'error', 'message': str(e)}

@router.get("/vikor/result")
async def get_vikor_result(session_id: str = Query(...)) -> dict:
    """Retrieve VIKOR rankings."""
    return session_store[session_id]['vikor_result']
```

---

#### A2.5 `app/api/routes_sensitivity.py`
```python
@router.post("/sensitivity/analyze")
async def run_sensitivity_analysis(
    session_id: str = Query(...),
    request: SensitivityRequest = None  # Optional: custom v/beta ranges
) -> dict:
    """
    Endpoint: POST /api/sensitivity/analyze
    
    Sweep 121 combinations of (v, β), compute robustness metrics.
    
    Response: {
      'status': 'success' | 'error',
      'mean_trs': float,  # Top Rank Stability
      'mean_spearman': float,  # Rank Correlation
      'detailed_matrix': {...}  # For heatmap visualization
    }
    """
    try:
        weights = session_store[session_id]['fahp_result']['weights']
        vikor_baseline = session_store[session_id]['vikor_result']
        result = sensitivity_service.run_sensitivity_analysis(
            session_id, 
            request.expert_ratings if request else None,
            weights,
            vikor_baseline
        )
        session_store[session_id]['sensitivity_result'] = result
        return result
    except Exception as e:
        return {'status': 'error', 'message': str(e)}

@router.get("/sensitivity/result")
async def get_sensitivity_result(session_id: str = Query(...)) -> dict:
    """Retrieve sensitivity analysis results."""
    return session_store[session_id]['sensitivity_result']
```

---

#### A2.6 `app/api/routes_export.py`
```python
@router.get("/export/download")
async def download_results(
    session_id: str = Query(...),
    format: str = Query('json', regex='^(csv|json|excel)$')
) -> FileResponse:
    """
    Endpoint: GET /api/export/download?session_id=...&format=json
    
    Download full analysis results in specified format.
    """
    try:
        file_path = export_service.export_results_csv(session_id, format)
        return FileResponse(file_path, media_type='...')
    except Exception as e:
        return {'status': 'error', 'message': str(e)}
```

---

### A3. Session Management & Error Handling

#### A3.1 `app/db/session_store.py`
```python
class SessionStore:
    """In-memory session storage with auto-cleanup."""
    
    def __init__(self, timeout_minutes: int = 30):
        self.sessions = {}
        self.timeout = timeout_minutes
    
    def create_session(self, session_id: str) -> dict:
        """Initialize new session."""
        self.sessions[session_id] = {
            'created_at': datetime.now(),
            'raw_data': None,
            'clustering_result': None,
            'fahp_result': None,
            'vikor_result': None,
            'sensitivity_result': None
        }
    
    def cleanup_expired_sessions(self):
        """Remove sessions older than timeout."""
        now = datetime.now()
        expired = [
            sid for sid, data in self.sessions.items()
            if (now - data['created_at']).total_seconds() > self.timeout * 60
        ]
        for sid in expired:
            del self.sessions[sid]
```

---

### A4. Testing Phase A (Backend Validation)

Create integration tests that verify the full pipeline:

```python
# tests/integration/test_full_backend_pipeline.py

def test_end_to_end_backend():
    """
    1. Create session
    2. Upload sample CSV
    3. Run clustering comparison
    4. Submit FAHP questionnaire
    5. Compute VIKOR rankings
    6. Run sensitivity analysis
    7. Export results
    
    Verify each step succeeds and outputs are well-formed.
    """
```

**Estimated effort for Phase A:** 80-100 hours
- Service layer: 30-40 hours (orchestration + integration of core modules)
- API routes: 20-25 hours (endpoint definitions + error handling)
- Session management: 10-15 hours
- Testing: 20-25 hours

---

## Phase B: Frontend Development (Next.js)

**Prerequisite:** All Phase A (Backend) is complete and tested.

Frontend mirrors the backend flow: upload → clustering → FAHP → VIKOR → sensitivity → export.

### B1. Components (Reusable UI pieces)

#### B1.1 `components/forms/UploadForm.tsx`
```typescript
export default function UploadForm({ onUploadSuccess }: Props) {
  // File picker
  // CSV validation preview
  // Upload button
  // Calls POST /api/upload
  // On success: show data summary (n_customers, n_transactions, date range)
}
```

---

#### B1.2 `components/forms/ExpertQuestionnaireForm.tsx`
```typescript
export default function ExpertQuestionnaireForm({ n_criteria, onSubmit }: Props) {
  // Matrix of pairwise comparison inputs (1-9 Saaty scale)
  // Slider or dropdown per pair
  // Submit button
  // On submit: POST /api/fahp/submit-questionnaire
  // Display CR result (valid/invalid)
}
```

---

#### B1.3 `components/forms/VikorParametersForm.tsx`
```typescript
export default function VikorParametersForm({ onCompute }: Props) {
  // Sliders for v (0-1, default 0.5)
  // Sliders for β (0-1, default 0.5)
  // Radio buttons for v and β values (preset: 0.1, 0.5, 0.9)
  // Submit button
  // Calls POST /api/vikor/compute-rankings
}
```

---

#### B1.4 `components/charts/SilhouetteChart.tsx`
```typescript
export default function SilhouetteChart({ rfmScore, lrfmScore }: Props) {
  // Bar chart: RFM vs LRFM silhouette scores
  // Highlight winner
  // Use Recharts or Chart.js
}
```

---

#### B1.5 `components/charts/ClusterScatterPlot.tsx`
```typescript
export default function ClusterScatterPlot({ centroids, labels }: Props) {
  // 2D or 3D scatter plot of cluster data
  // Color by cluster
  // Show centroids as larger points
  // Only feasible for 2D/3D features (project if > 3)
}
```

---

#### B1.6 `components/charts/RankingBarChart.tsx`
```typescript
export default function RankingBarChart({ rankings, clusterID }: Props) {
  // Horizontal bar chart: strategies ranked by Q' value
  // Color-code best strategy (green), worst (red)
  // Show Q' values + validation status
}
```

---

#### B1.7 `components/charts/SensitivityHeatmap.tsx`
```typescript
export default function SensitivityHeatmap({ trsMatrix, spearmanMatrix }: Props) {
  // 11x11 heatmap: v values (rows) × β values (columns)
  // Color intensity = TRS or Spearman value
  // Tooltip on hover shows exact value
  // Allow toggle between TRS and Spearman view
}
```

---

#### B1.8 `components/ui/` (Generic UI)
```
Button.tsx, Card.tsx, Modal.tsx, Table.tsx, Select.tsx, ...
(Use Tailwind CSS for styling, optional: shadcn/ui library)
```

---

### B2. Pages (Full-page views)

#### B2.1 `app/page.tsx` (Landing/Dashboard)
```typescript
export default function Home() {
  // Welcome message
  // List of steps: Upload → Clustering → FAHP → VIKOR → Sensitivity → Export
  // Links to each step
  // Session ID display (or auto-generate)
  // Progress indicator
}
```

---

#### B2.2 `app/upload/page.tsx`
```typescript
export default function UploadPage() {
  // UploadForm component
  // On success:
  //   - Show data summary
  //   - Enable "Next: Clustering" button
  //   - Display file preview (first 5 rows)
}
```

---

#### B2.3 `app/clustering/page.tsx`
```typescript
export default function ClusteringPage() {
  // Load previous clustering result from session (GET /api/clustering/result)
  // Display:
  //   - SilhouetteChart (RFM vs LRFM)
  //   - Winner announcement
  //   - ClusterScatterPlot (if feasible)
  //   - Optimal k value
  //   - Button to continue
  
  // If not yet run: show "Run Clustering" button
  // Button calls POST /api/clustering/compare
}
```

---

#### B2.4 `app/fahp/page.tsx`
```typescript
export default function FahpPage() {
  // ExpertQuestionnaireForm with n_criteria pairwise comparisons
  // On submit: show CR result
  //   - If CR ≤ 0.1: show weights in table + proceed
  //   - If CR > 0.1: show error, ask to re-judge
  // Display weights as bar chart + table
}
```

---

#### B2.5 `app/vikor/page.tsx`
```typescript
export default function VikorPage() {
  // Dropdown/tabs to select cluster (if multiple)
  // VikorParametersForm (v and β sliders)
  // On submit: run VIKOR, display results
  //   - RankingBarChart per cluster
  //   - Validation status (acceptable advantage? stability?)
  //   - Best strategy highlighted
  // Table: full ranking per cluster with Q', S, R values
}
```

---

#### B2.6 `app/sensitivity/page.tsx`
```typescript
export default function SensitivityPage() {
  // Run sensitivity analysis button (POST /api/sensitivity/analyze)
  // Loading state while computing (121 combinations)
  // Results:
  //   - Mean TRS percentage
  //   - Mean Spearman ρ
  //   - SensitivityHeatmap (TRS matrix 11x11)
  //   - SensitivityHeatmap (Spearman matrix 11x11)
  //   - Summary text: "Ranking is robust / unstable"
}
```

---

#### B2.7 `app/export/page.tsx`
```typescript
export default function ExportPage() {
  // Download buttons:
  //   - Export as CSV (GET /api/export/download?format=csv)
  //   - Export as JSON (GET /api/export/download?format=json)
  //   - Export as Excel (GET /api/export/download?format=excel)
  // Display summary of what's included in export
  // Optional: Generate PDF report button
}
```

---

### B3. API Integration Layer

#### B3.1 `lib/api.ts`
```typescript
const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL;

export async function uploadTransactionData(file: File, sessionId: string) {
  const formData = new FormData();
  formData.append('file', file);
  const response = await fetch(`${API_BASE_URL}/upload?session_id=${sessionId}`, {
    method: 'POST',
    body: formData
  });
  return response.json();
}

export async function compareClusteringAsync(sessionId: string) {
  const response = await fetch(`${API_BASE_URL}/clustering/compare?session_id=${sessionId}`, {
    method: 'POST'
  });
  return response.json();
}

export async function getClusteringResult(sessionId: string) {
  const response = await fetch(`${API_BASE_URL}/clustering/result?session_id=${sessionId}`);
  return response.json();
}

export async function submitFahpQuestionnaire(sessionId: string, judgments: any) {
  const response = await fetch(`${API_BASE_URL}/fahp/submit-questionnaire?session_id=${sessionId}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ judgments_matrix: judgments, n_criteria: 5, n_subcriteria: 5 })
  });
  return response.json();
}

export async function computeVikorRankings(sessionId: string, ratings: any, v: number, beta: number) {
  const response = await fetch(`${API_BASE_URL}/vikor/compute-rankings?session_id=${sessionId}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ expert_ratings: ratings, v, beta })
  });
  return response.json();
}

export async function runSensitivityAnalysis(sessionId: string) {
  const response = await fetch(`${API_BASE_URL}/sensitivity/analyze?session_id=${sessionId}`, {
    method: 'POST'
  });
  return response.json();
}

export async function downloadResults(sessionId: string, format: 'json' | 'csv' | 'excel') {
  window.location.href = `${API_BASE_URL}/export/download?session_id=${sessionId}&format=${format}`;
}
```

---

### B4. State Management

Option A (Simple): Use React Context + useState hooks per page.
Option B (Recommended): Use Zustand or Redux for global session state.

```typescript
// store/useSessionStore.ts (Zustand example)

interface SessionState {
  sessionId: string;
  currentStep: 'upload' | 'clustering' | 'fahp' | 'vikor' | 'sensitivity' | 'export';
  data: {
    rawData: any;
    clusteringResult: any;
    fahpResult: any;
    vikorResult: any;
    sensitivityResult: any;
  };
  actions: {
    setSessionId: (id: string) => void;
    setStep: (step: string) => void;
    setClustering: (result: any) => void;
    setFahp: (result: any) => void;
    setVikor: (result: any) => void;
    setSensitivity: (result: any) => void;
  };
}

export const useSessionStore = create<SessionState>((set) => ({
  sessionId: '',
  currentStep: 'upload',
  data: { ... },
  actions: {
    setSessionId: (id) => set({ sessionId: id }),
    ...
  }
}));
```

---

### B5. Testing Phase B (Frontend Validation)

```typescript
// tests/integration/test_frontend_backend_integration.ts

describe('Frontend-Backend Integration', () => {
  it('should upload CSV, run clustering, display results', async () => {
    // 1. Render upload page
    // 2. Upload sample CSV file
    // 3. Wait for clustering results
    // 4. Verify silhouette chart is displayed
    // 5. Verify RFM vs LRFM comparison is shown
  });
  
  it('should submit FAHP questionnaire and validate CR', async () => {
    // 1. Render FAHP page
    // 2. Fill in pairwise comparisons
    // 3. Submit form
    // 4. Wait for CR result
    // 5. Verify: if CR ≤ 0.1, show weights; if CR > 0.1, show error
  });
  
  it('should compute VIKOR rankings and display per cluster', async () => {
    // Similar flow for VIKOR
  });
});
```

**Estimated effort for Phase B:** 60-80 hours
- Components: 20-25 hours
- Pages/routing: 15-20 hours
- API integration: 10-15 hours
- State management: 10-15 hours
- Testing & polish: 10-15 hours

---

## Timeline Summary (Post-SLSQP)

| Phase | Components | Effort (hours) | Duration (weeks) |
|---|---|---|---|
| **Phase A** | Services + API + Sessions | 80-100 | 3-4 weeks (20 hrs/week) |
| **Phase B** | Frontend Components + Pages | 60-80 | 2.5-3 weeks (20 hrs/week) |
| **Integration/Polish** | End-to-end testing, bug fixes, UI refinements | 30-40 | 1.5-2 weeks |
| **Total (Post-SLSQP)** | | 170-220 | 7-9 weeks |

**Note:** This assumes SLSQP + all core algorithm modules are already complete. If they're not, Phase A can start in parallel (services can call placeholder functions while core modules are being finished).

---

## Detailed Dependencies

**Phase A depends on:**
- Core modules (preprocessing, clustering, FAHP-nonSolver, VIKOR)
  - SLSQP can be finalized in parallel with early Phase A work

**Phase B depends on:**
- Phase A completely (all endpoints must be working)
- Pydantic schemas defined for request/response validation

---

## Key Checkpoints Before Moving to Phase B

1. ✅ All service functions return expected output structure
2. ✅ All API endpoints tested with curl/Postman
3. ✅ Session management works (create, retrieve, cleanup)
4. ✅ Error handling is graceful (no 500 errors, proper error messages)
5. ✅ CORS configured for FE to call BE
6. ✅ Environment variables (API_URL) documented

Once these are met, Phase B can begin with confidence that the backend is solid.