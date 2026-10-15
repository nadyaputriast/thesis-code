import { clearToken, getToken } from '@/lib/auth'

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '')

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function responseError(response: Response): Promise<string> {
  const body: unknown = await response.json().catch(() => null)
  if (typeof body === 'object' && body !== null && 'detail' in body) {
    const detail = body.detail
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail)) {
      const messages = detail.flatMap((item: unknown) =>
        typeof item === 'object' && item !== null && 'msg' in item &&
        typeof item.msg === 'string' ? [item.msg] : [],
      )
      if (messages.length) return messages.join(' ')
    }
  }
  return `Request failed (${response.status}).`
}

async function send(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers)
  const token = getToken()
  if (token) headers.set('Authorization', `Bearer ${token}`)
  if (init.body !== undefined && !(init.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }

  const response = await fetch(`${API_BASE_URL}${path}`, { ...init, headers })
  if (response.status === 401) {
    clearToken()
    localStorage.removeItem('user')
    localStorage.removeItem('session_id')
    window.location.assign('/login')
  }
  return response
}

export async function apiRequest<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await send(path, init)
  if (!response.ok) throw new ApiError(await responseError(response), response.status)
  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

export async function apiDownload(path: string): Promise<Blob> {
  const response = await send(path)
  if (!response.ok) throw new ApiError(await responseError(response), response.status)
  return response.blob()
}

export type UploadResult = {
  status: string
  session_id: string
  n_rows: number
  n_columns: number
  columns: string[]
  preview: Record<string, unknown>[]
}

export type ClusteringResult = {
  winning_model: string
  winning_k: number
  winning_silhouette_score: number
  cleaning_report: Record<string, number>
  rfm_details: { optimal_k: number; silhouette_score: number; wcss: number }
  lrfm_details: { optimal_k: number; silhouette_score: number; wcss: number }
}

export type FahpResult = {
  weights_dict: Record<string, number>
  vikor_weight_vector: number[]
  criteria_labels: string[]
}

export type VikorResult = {
  total_clusters: number
  cluster_evaluations: {
    cluster_index: number
    recommended_ranking: {
      rank: number
      alternative_label: string | null
      Q: number
      is_valid_compromise?: boolean
    }[]
    valid_compromise_solutions: number[]
    sensitivity_analysis: {
      trs_full_percent: number
      trs_unique_percent: number
    }
  }[]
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

export function getCurrentSessionId(): string | null {
  return localStorage.getItem('session_id')
}

export function setSessionId(sessionId: string) {
  localStorage.setItem('session_id', sessionId)
  window.dispatchEvent(new Event('session-updated'))
}

export function requireSessionId(): string {
  const sessionId = getCurrentSessionId()
  if (!sessionId) throw new ApiError('Upload a transaction file to start a pipeline session.', 400)
  return sessionId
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
