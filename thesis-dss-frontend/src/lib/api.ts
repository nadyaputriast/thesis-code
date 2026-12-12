import { clearToken, getToken } from '@/lib/auth'

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '')

export class ApiError extends Error {
  readonly status: number
  /** Machine-readable code from the backend, e.g. "session_expired". */
  readonly code: string | null

  constructor(message: string, status: number, code: string | null = null) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
  }
}

type ParsedError = { message: string; code: string | null }

/**
 * The backend returns `{ detail: string, code?: string }`. `detail` can also
 * be a string array (FastAPI validation) or an object with `message`.
 */
async function parseErrorResponse(response: Response): Promise<ParsedError> {
  const body: unknown = await response.json().catch(() => null)
  let message = `Permintaan gagal (${response.status}).`
  let code: string | null = null

  if (typeof body === 'object' && body !== null) {
    if ('code' in body && typeof body.code === 'string') code = body.code
    if ('detail' in body) {
      const detail = body.detail
      if (typeof detail === 'string') {
        message = detail
      } else if (Array.isArray(detail)) {
        const messages = detail.flatMap((item: unknown) =>
          typeof item === 'object' && item !== null && 'msg' in item &&
          typeof item.msg === 'string' ? [item.msg] : [],
        )
        if (messages.length) message = messages.join(' ')
      } else if (
        typeof detail === 'object' && detail !== null &&
        'message' in detail && typeof detail.message === 'string'
      ) {
        message = detail.message
      }
    }
  }

  return { message, code }
}

/**
 * Safety net for the global busy lock: a hung request must not disable the
 * navigation forever. Long pipeline runs on this dataset finish well under
 * this; the timeout exists to turn a dead socket into a releasable error.
 */
const REQUEST_TIMEOUT_MS = 10 * 60 * 1000

async function send(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers)
  const token = getToken()
  if (token) headers.set('Authorization', `Bearer ${token}`)
  if (init.body !== undefined && !(init.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }

  const controller = new AbortController()
  let timedOut = false
  const abortFromCaller = () => controller.abort()
  if (init.signal) {
    if (init.signal.aborted) controller.abort()
    else init.signal.addEventListener('abort', abortFromCaller)
  }
  const timeout = window.setTimeout(() => {
    timedOut = true
    controller.abort()
  }, REQUEST_TIMEOUT_MS)

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers,
      signal: controller.signal,
    })
    if (response.status === 401) {
      clearToken()
      localStorage.removeItem('user')
      localStorage.removeItem('session_id')
      window.location.assign('/login')
    }
    return response
  } catch (error) {
    if (timedOut) {
      throw new ApiError(
        'Permintaan melewati batas waktu 10 menit. Periksa backend lalu coba lagi.',
        0,
        'request_timeout',
      )
    }
    throw error
  } finally {
    window.clearTimeout(timeout)
    init.signal?.removeEventListener('abort', abortFromCaller)
  }
}

export async function apiRequest<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await send(path, init)
  if (!response.ok) {
    const { message, code } = await parseErrorResponse(response)
    throw new ApiError(message, response.status, code)
  }
  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

export async function apiDownload(path: string): Promise<Blob> {
  const response = await send(path)
  if (!response.ok) {
    const { message, code } = await parseErrorResponse(response)
    throw new ApiError(message, response.status, code)
  }
  return response.blob()
}

// ---------------------------------------------------------------------------
// Upload / ingestion
// ---------------------------------------------------------------------------

export type ColumnProfile = {
  name: string
  dtype: string
  sample_size: number
  non_null: number
  null_percent: number
  unique: number
  looks_like: 'date' | 'number' | 'text'
  parse_rate: number
  sample_values: string[]
}

export type SuggestedMapping = {
  customer_id_field: string | null
  date_field: string | null
  amount_field: string | null
  transaction_id_field: string | null
  /** Column holding the transaction type (e.g. Purchase / Refund / Withdrawal). */
  transaction_type_field?: string | null
}

export type UploadPreviewResult = {
  n_rows: number
  n_columns: number
  columns: string[]
  preview: Record<string, unknown>[]
}

export type UploadInspectResult = UploadPreviewResult & {
  staging_id: string
  filename: string
  column_profiles: ColumnProfile[]
  suggested_mapping: SuggestedMapping
  /** Distinct values of the suggested transaction-type column, offered as filter choices. */
  transaction_type_values?: string[]
  date_format_detected: string | null
  date_format_ambiguous: boolean
  supported_date_formats: string[]
  warnings: string[]
}

export type UploadQuality = {
  date_parse_rate: number
  amount_valid_rate: number
  distinct_customers_in_sample: number
  sample_rows: number
  kept_columns: string[]
}

export type UploadResult = UploadPreviewResult & {
  status: string
  session_id: string
  filename: string
  field_mapping: Record<string, unknown>
  quality: UploadQuality
  warnings: string[]
}

export type SessionInfo = {
  session_id: string
  valid: boolean
  created_at: number
  last_activity: number
  expires_in_seconds: number
  stages: {
    upload: boolean
    clustering: boolean
    fahp: boolean
    vikor: boolean
    sensitivity: boolean
  }
  upload: UploadResult | null
}

// ---------------------------------------------------------------------------
// Clustering / preprocessing
// ---------------------------------------------------------------------------

export type HistogramSummary = {
  bin_edges: number[]
  counts: number[]
  mean: number
  std: number
  n: number
}

export type FeaturePreprocessingTrace = {
  feature: string
  skewness_before: number
  log1p_applied: boolean
  skewness_after: number
  iqr_lower: number | null
  iqr_upper: number | null
  capped_count: number
  capped_percent: number
  mean_before_zscore: number
  std_before_zscore: number
  raw_min: number
  raw_max: number
  raw_mean: number
  histogram_before?: HistogramSummary
  histogram_after?: HistogramSummary
}

export type PreprocessingTrace = {
  log_method: string
  skewness_threshold: number
  skewness_rule: string
  iqr_factor: number
  features: FeaturePreprocessingTrace[]
}

export type ElbowPoint = {
  k: number
  wcss: number
}

export type SilhouettePoint = {
  k: number
  silhouette: number
  /** True when the score was estimated on a stratified sample. */
  sampled?: boolean
}

export type DateRange = {
  min: string | null
  max: string | null
  /** max - min in days; zero means every transaction falls on one day. */
  span_days: number | null
}

export type FeatureCorrelation = {
  features: string[]
  /** matrix[i][j] is Pearson r for features[i] vs features[j]; null = undefined. */
  matrix: (number | null)[][]
}

export type FeatureSetDetail = {
  /**
   * k actually used by this feature set. The default rule is the silhouette
   * maximum (CLUSTERING_K_SELECTION), not the elbow -- both are reported.
   */
  optimal_k: number
  /** k chosen by the chord-distance elbow detector (reported, not necessarily used). */
  elbow_k?: number | null
  /** k with the highest mean silhouette across the searched range. */
  k_best_silhouette?: number | null
  /** 'silhouette' or 'elbow' -- which rule produced optimal_k. */
  k_selection_rule?: string | null
  /** Mean silhouette per k, so elbow and silhouette can be compared side by side. */
  silhouette_curve?: SilhouettePoint[]
  silhouette_score: number
  silhouette_sampled: boolean
  silhouette_sample_size: number | null
  wcss: number
  centroids_raw: number[][]
  labels: number[]
  cluster_sizes: number[]
  data_min: number[]
  data_max: number[]
  k_range: { min: number; max: number }
  elbow_curve: ElbowPoint[]
  preprocessing_trace: PreprocessingTrace
  /** Optional for cached results produced before the Data profile existed. */
  feature_correlation?: FeatureCorrelation | null
}

export type CleaningReport = {
  missing_required: number
  invalid_date: number
  non_numeric: number
  non_positive: number
  duplicates: number
  total_rows: number
  kept_rows: number
  dropped_rows: number
  dedupe_key: string
}

export type StageMetric = {
  label: string
  value: string | number | boolean | null
}

export type StageReport = {
  key: string
  title: string
  applied: boolean
  summary: string
  rows_before: number | null
  rows_after: number | null
  metrics: StageMetric[]
  models?: Record<string, {
    k_range: { min: number; max: number }
    silhouette_sampled: boolean
    silhouette_sample_size: number | null
    features: FeaturePreprocessingTrace[]
  }>
}

export type PreprocessingSummary = {
  input_transaction_count: number
  valid_transaction_count: number
  duplicate_transaction_count: number
  unique_transaction_count: number
  transaction_count_after_deduplication: number
  customer_count: number
  /** Anchor date for Recency: the latest transaction date in the file. */
  reference_date: string | null
  reference_date_source: string | null
  /** Optional for cached results produced before the Data profile existed. */
  date_range?: DateRange | null
  reduction: {
    input_transaction_rows: number
    analysis_ready_transaction_rows: number
    customer_feature_rows: number
    rfm_feature_count: number
    lrfm_feature_count: number
    row_reduction_percent: number
  }
  feature_preview: {
    customer_id: string | null
    rfm: number[]
    lrfm: number[]
  }[]
  stages: StageReport[]
  timings: Record<string, number>
}

export type ClusteringResult = {
  status?: string
  winning_model: string
  winning_k: number
  winning_silhouette_score: number
  centroids_raw: number[][]
  data_min: number[]
  data_max: number[]
  cleaning_report: CleaningReport
  preprocessing: PreprocessingSummary
  rfm_details: FeatureSetDetail
  lrfm_details: FeatureSetDetail
}

export type ClusteringJobState = 'pending' | 'running' | 'completed' | 'failed'

/** Immediate response from POST /api/clustering/compare. */
export type ClusteringJobStart = {
  job_id: string
  session_id: string
  status: ClusteringJobState
  /** queued | selection | cleaning | reduction | clustering | finalizing | completed | failed */
  step: string
  progress_percent: number
  message: string
  created_at: number
  updated_at: number
}

/** Polled response from GET /api/clustering/status/{job_id}. */
export type ClusteringJobStatus = ClusteringJobStart & {
  error: string | null
  result: ClusteringResult | null
  finished_at: number | null
}

/**
 * Start clustering in the background. The backend returns a job handle in
 * well under Cloudflare's 524 threshold; the caller must poll the status
 * endpoint until the job reaches a terminal state.
 */
export function startClusteringJob(sessionId: string): Promise<ClusteringJobStart> {
  return apiRequest<ClusteringJobStart>(
    `/api/clustering/compare?session_id=${encodeURIComponent(sessionId)}`,
    { method: 'POST' },
  )
}

export function fetchClusteringJobStatus(
  sessionId: string,
  jobId: string,
): Promise<ClusteringJobStatus> {
  return apiRequest<ClusteringJobStatus>(
    `/api/clustering/status/${encodeURIComponent(jobId)}?session_id=${encodeURIComponent(sessionId)}`,
  )
}

/**
 * Resolve the pending/running job for a session without knowing its id.
 * Used when a new tab has no sessionStorage handle for the run.
 */
export function fetchActiveClusteringJob(sessionId: string): Promise<ClusteringJobStatus> {
  return apiRequest<ClusteringJobStatus>(
    `/api/clustering/active?session_id=${encodeURIComponent(sessionId)}`,
  )
}

export type FahpWeight = {
  rank: number
  label: string
  /**
   * 0-based position in the criteria order that was submitted for this level.
   * The list is sorted by normalized weight, so this is the only safe way to
   * map a weight back to the input row.
   */
  criteria_index: number
  wL: number
  wM: number
  wU: number
  crisp: number
  normalized: number
}

export type FahpConsistencyLevel = {
  n: number
  CR: number
  is_consistent: boolean
  n_iterations: number
  J_final: number
  weights: FahpWeight[]
}

export type FahpResult = {
  weights_dict: Record<string, number>
  /** Ordered exactly like criteria_labels; this is the VIKOR handoff. */
  vikor_weight_vector: number[]
  criteria_labels: string[]
  consistency_log: Record<string, FahpConsistencyLevel>
}

export type VikorRankingEntry = {
  alternative_index: number
  alternative_label: string | null
  /** 1 = lowest Q. */
  rank: number
  /** Modified Q at the scenario that produced this ranking. */
  Q: number
  is_valid_compromise: boolean
}

export type VikorClusterEvaluation = {
  cluster_index: number
  /** Min-max normalized centroid (raw population min/max, like the notebook). */
  centroid_norm: number[]
  /** Normalized Euclidean distance from each strategy target to this centroid. */
  strategy_distances: number[]
  /** Sorted by Q ascending. */
  recommended_ranking: VikorRankingEntry[]
  /** Alternative indices, not rank positions. Often 2-4 entries. */
  valid_compromise_solutions: number[]
  sensitivity_analysis: {
    trs_full_percent: number
    trs_unique_percent: number
    /**
     * The ranking TRS is measured against. It is the base VIKOR ranking at
     * v=0.5, beta=0.0 -- NOT the recommended_ranking in this same object.
     */
    baseline_v: number
    baseline_beta: number
  }
}

export type VikorResult = {
  status?: string
  /** Base scenario that produced recommended_ranking. Missing on old cached results. */
  v?: number
  beta?: number
  total_clusters: number
  cluster_evaluations: VikorClusterEvaluation[]
}

/** One row of a cached (v, beta) scenario; labels are resolved client-side. */
export type VikorScenarioRankingEntry = {
  alternative_index: number
  rank: number
  Q: number
  is_valid_compromise: boolean
}

export type VikorScenarioClusterEvaluation = {
  cluster_index: number
  v: number
  beta: number
  strategy_distances: number[]
  top_1_alternative_index: number
  top_1_alternative_label: string | null
  full_ranking: VikorScenarioRankingEntry[]
  compromise_solutions: number[]
}

export type VikorScenarioResult = {
  v: number
  beta: number
  total_clusters: number
  cluster_evaluations: VikorScenarioClusterEvaluation[]
}

export type SensitivityResult = {
  trs_full_percent: number
  trs_unique_percent: number
  baseline_v: number
  baseline_beta: number
  v_values: number[]
  beta_values: number[]
  cells: {
    v: number
    beta: number
    top_rank_alternative: number
    spearman_rho: number
    top_stable: boolean
  }[]
}

export type CompanyProfile = {
  company_id: number
  company_name: string
  join_code: string | null
  members: {
    user_id: number
    email: string
    display_name: string | null
    created_at: string
    is_you: boolean
  }[]
}

// ---------------------------------------------------------------------------
// Session helpers
// ---------------------------------------------------------------------------

export function getCurrentSessionId(): string | null {
  return localStorage.getItem('session_id')
}

export function setSessionId(sessionId: string) {
  localStorage.setItem('session_id', sessionId)
  window.dispatchEvent(new Event('session-updated'))
}

/**
 * Drop a session id the backend has rejected. Without this the UI kept
 * asking the API for a session the server had already forgotten (process
 * reload, 30-minute inactivity), producing a stream of 404s.
 */
export function clearSessionId() {
  localStorage.removeItem('session_id')
  window.dispatchEvent(new Event('session-updated'))
}

export function requireSessionId(): string {
  const sessionId = getCurrentSessionId()
  if (!sessionId) throw new ApiError('Unggah file transaksi untuk memulai sesi pipeline.', 400, 'session_expired')
  return sessionId
}

/** Validate the session server-side and read its pipeline state. */
export function fetchSessionInfo(sessionId: string): Promise<SessionInfo> {
  return apiRequest<SessionInfo>(`/api/session/${encodeURIComponent(sessionId)}`)
}

export function updatePipelineStep(step: string, status: 'pending' | 'active' | 'done' | 'error') {
  let current: Record<string, string> = {}
  try {
    current = JSON.parse(localStorage.getItem('pipeline_status') ?? '{}') as Record<string, string>
  } catch {
    localStorage.removeItem('pipeline_status')
  }
  current[step] = status
  localStorage.setItem('pipeline_status', JSON.stringify(current))
  window.dispatchEvent(new Event('pipeline-progress'))
}

export function resetPipelineProgress() {
  localStorage.removeItem('pipeline_status')
  window.dispatchEvent(new Event('pipeline-progress'))
}
