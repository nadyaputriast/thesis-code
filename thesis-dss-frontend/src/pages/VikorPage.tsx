import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { AlertTriangle, ArrowRight, CheckCircle2, LoaderCircle } from 'lucide-react'

import {
  ApiError,
  apiRequest,
  clearSessionId,
  fetchSessionInfo,
  getCurrentSessionId,
  resetPipelineProgress,
  updatePipelineStep,
  type ClusteringResult,
  type FahpResult,
  type SessionInfo,
  type VikorClusterEvaluation,
  type VikorResult,
  type VikorScenarioResult,
} from '@/lib/api'
import { CollapsiblePanel, DataTable, ErrorNotice, InfoHint, PageHeading, Panel } from '@/components/common/WorkflowUI'
import { PipelineProgress } from '@/components/common/PipelineProgress'
import { criterionLabel, isVikorLeafSet } from '@/lib/criteria'
import { beginTask } from '@/lib/busy'

// ---------------------------------------------------------------------------
// Formatting / error helpers
// ---------------------------------------------------------------------------

function format(value: number, digits = 4): string {
  return value.toLocaleString('id-ID', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })
}

function formatInteger(value: number): string {
  return value.toLocaleString('id-ID')
}

function formatPercent(value: number, digits = 1): string {
  return `${format(value, digits)}%`
}

function clampPercent(value: number): number {
  if (!Number.isFinite(value)) return 0
  return Math.min(100, Math.max(0, value))
}

/**
 * Fallback for cached VIKOR results created before the backend recorded the
 * headline (v, beta). Keep in sync with BASE_V/BASE_BETA in
 * thesis-dss-backend/app/services/vikor_service.py. The warning in the result
 * header makes it explicit that these are assumptions, not stored values.
 */
const FALLBACK_BASE_V = 0.5
const FALLBACK_BASE_BETA = 0.8

type UiError = { message: string; code: string | null; status: number }

function toUiError(error: unknown): UiError {
  if (error instanceof ApiError) {
    return { message: error.message, code: error.code, status: error.status }
  }
  if (error instanceof Error) return { message: error.message, code: null, status: 0 }
  return { message: 'Terjadi kesalahan tak terduga. Coba lagi.', code: null, status: 0 }
}

function isSessionExpired(error: UiError): boolean {
  return error.code === 'session_expired' || error.status === 410
}

function scenarioErrorMessage(error: UiError): string {
  if (error.code === 'result_not_ready') {
    return 'Sapuan skenario belum tersedia untuk sesi ini. Hitung ulang VIKOR untuk membangun cache.'
  }
  if (error.code === 'invalid_scenario') {
    return 'Skenario v/β tidak valid. Gunakan kelipatan 0,1 antara 0 dan 1.'
  }
  if (error.code === 'invalid_cache') {
    return 'Cache VIKOR tidak konsisten. Hitung ulang VIKOR untuk memperbaikinya.'
  }
  return error.message
}

/**
 * Cache reads are optional: "result_not_ready" is the normal first-visit state.
 * Anything else (including an expired session) must surface, otherwise a 500
 * would silently look like "you have not run this step yet".
 */
async function loadOptional<T>(url: string): Promise<T | null> {
  try {
    return await apiRequest<T>(url)
  } catch (error: unknown) {
    const uiError = toUiError(error)
    if (isSessionExpired(uiError)) throw error
    if (uiError.code === 'result_not_ready' || uiError.status === 404) return null
    throw error
  }
}

// ---------------------------------------------------------------------------
// Presentational pieces
// ---------------------------------------------------------------------------

function Metric({ label, value }: { label: React.ReactNode; value: string | number }) {
  return (
    <div className="rounded-lg border border-border bg-card px-4 py-3">
      <p className="text-xs text-muted-foreground">{label}</p>
      <p className="mt-1 text-lg font-semibold text-foreground">{value}</p>
    </div>
  )
}

function PrerequisiteItem({
  ok,
  title,
  detail,
  to,
  action,
}: {
  ok: boolean
  title: string
  detail: string
  to: string
  action: string
}) {
  return (
    <div
      className={`rounded-md border px-3 py-3 ${
        ok ? 'border-success/30 bg-success/10' : 'border-warning/30 bg-warning/10'
      }`}
    >
      <div className="flex items-center gap-2">
        {ok
          ? <CheckCircle2 aria-hidden="true" className="size-4 text-success-foreground" />
          : <AlertTriangle aria-hidden="true" className="size-4 text-warning-foreground" />}
        <span className="text-sm font-medium text-foreground">{title}</span>
      </div>
      <p className="mt-1 text-xs leading-5 text-muted-foreground">{detail}</p>
      {!ok && (
        <Link className="mt-2 inline-flex text-xs font-medium text-primary-text hover:underline" to={to}>
          {action}
        </Link>
      )}
    </div>
  )
}

function RankingTable({ cluster }: { cluster: VikorClusterEvaluation }) {
  const labelFor = (index: number) => (
    cluster.recommended_ranking.find((entry) => entry.alternative_index === index)?.alternative_label
    ?? `Strategi ${index + 1}`
  )

  return (
    <div className="max-w-full overflow-x-auto overscroll-x-contain rounded-md border border-border">
      <table className="w-full min-w-[560px] border-collapse text-left text-sm">
        <thead className="bg-muted text-xs font-medium uppercase tracking-wide text-muted-foreground">
          <tr>
            <th className="px-2 py-2 sm:px-3 sm:py-2.5">Peringkat</th>
            <th className="px-2 py-2 sm:px-3 sm:py-2.5">Strategi pemasaran</th>
            <th className="px-2 py-2 sm:px-3 sm:py-2.5">
              <span className="inline-flex items-center gap-1">
                Q
                <InfoHint term="Q">
                  Skor kompromi VIKOR: gabungan jarak ke kondisi ideal. Makin kecil makin
                  baik, sehingga Q terendah menjadi peringkat #1.
                </InfoHint>
              </span>
              <span className="mt-0.5 block text-[11px] font-normal normal-case tracking-normal text-muted-foreground">
                Skor kompromi (lebih kecil lebih baik)
              </span>
            </th>
            <th className="px-2 py-2 sm:px-3 sm:py-2.5">
              d(strategi, centroid)
              <span className="mt-0.5 block text-[11px] font-normal normal-case tracking-normal text-muted-foreground">
                Jarak ke profil segmen (lebih kecil lebih sesuai)
              </span>
            </th>
            <th className="px-2 py-2 sm:px-3 sm:py-2.5">
              Kompromi
              <span className="mt-0.5 block text-[11px] font-normal normal-case tracking-normal text-muted-foreground">
                Lolos syarat VIKOR
              </span>
            </th>
          </tr>
        </thead>
        <tbody className="divide-y divide-border">
          {cluster.recommended_ranking.map((entry) => {
            const distance = cluster.strategy_distances[entry.alternative_index]
            const isTop = entry.rank === 1

            return (
              <tr className={isTop ? 'bg-accent' : 'text-foreground'} key={entry.alternative_index}>
                <td className="px-2 py-2 sm:px-3 sm:py-2.5">
                  <span className={isTop ? 'font-semibold text-accent-foreground' : 'font-mono'}>
                    {entry.rank}
                  </span>
                </td>
                <td className="px-2 py-2 sm:px-3 sm:py-2.5">
                  <span className="font-medium text-foreground">{labelFor(entry.alternative_index)}</span>
                  {isTop && (
                    <span className="ml-2 rounded-full bg-accent px-2 py-0.5 text-xs font-medium text-accent-foreground">
                      Q terendah
                    </span>
                  )}
                </td>
                <td className="px-2 py-2 font-mono sm:px-3 sm:py-2.5">{format(entry.Q)}</td>
                <td className="px-2 py-2 font-mono text-muted-foreground sm:px-3 sm:py-2.5">
                  {distance == null ? '—' : format(distance, 3)}
                </td>
                <td className="px-2 py-2 sm:px-3 sm:py-2.5">
                  {entry.is_valid_compromise ? (
                    <span className="rounded-full bg-success/10 px-2 py-0.5 text-xs font-medium text-success-foreground">
                      Valid
                    </span>
                  ) : (
                    <span className="text-muted-foreground">—</span>
                  )}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

function TopStrategyCard({ cluster }: { cluster: VikorClusterEvaluation }) {
  const top = cluster.recommended_ranking[0]
  if (!top) return null

  const label = top.alternative_label ?? `Strategi ${top.alternative_index + 1}`
  const validCount = cluster.valid_compromise_solutions.length
  const topIsValid = cluster.valid_compromise_solutions.includes(top.alternative_index)

  const validity = !topIsValid
    ? {
        tone: 'amber' as const,
        title: 'Belum tervalidasi sebagai solusi kompromi',
        detail:
          'Strategi #1 belum lolos syarat kompromi VIKOR. Tinjau himpunan kompromi di bawah sebelum memakai rekomendasi ini.',
      }
    : validCount === 1
      ? {
          tone: 'emerald' as const,
          title: 'Kompromi tervalidasi',
          detail:
            'Strategi ini unggul dengan selisih Q yang cukup dan stabil pada S atau R, sehingga layak menjadi satu rekomendasi utama.',
        }
      : {
          tone: 'amber' as const,
          title: `Kompromi valid, belum tunggal (${validCount} strategi)`,
          detail:
            'Strategi #1 dapat diprioritaskan, tetapi kandidat lain juga memenuhi syarat. Keputusan akhir perlu mempertimbangkan konteks bisnis.',
        }

  const toneClass = validity.tone === 'emerald'
    ? 'border-success/30 bg-success/10'
    : 'border-warning/30 bg-warning/10'

  return (
    <div className={`rounded-md border px-4 py-3 ${toneClass}`}>
      <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
        Rekomendasi strategi utama
      </p>
      <div className="mt-1 flex flex-wrap items-center gap-2">
        <p className="text-lg font-semibold text-foreground">{label}</p>
        <span className="rounded-full bg-accent px-2 py-0.5 text-xs font-medium text-accent-foreground">
          Peringkat #1 · Q terendah
        </span>
      </div>
      <p
        className={`mt-2 text-sm font-medium ${
          validity.tone === 'emerald' ? 'text-success-foreground' : 'text-warning-foreground'
        }`}
      >
        {validity.title}
      </p>
      <p
        className={`mt-0.5 text-xs leading-5 ${
          validity.tone === 'emerald' ? 'text-success-foreground' : 'text-warning-foreground'
        }`}
      >
        {validity.detail}
      </p>
    </div>
  )
}

function ClusterProfile({
  cluster,
  featureNames,
  size,
}: {
  cluster: VikorClusterEvaluation
  featureNames: string[]
  size: number | undefined
}) {
  return (
    <Panel title="Profil centroid cluster">
      <p className="mb-4 text-xs leading-5 text-muted-foreground">
        Setiap nilai adalah fraksi pelanggan dengan nilai fitur di bawah atau sama dengan
        centroid (0 = tidak ada, 1 = seluruh populasi). Ini adalah karakteristik segmen,
        bukan skor kualitas.
      </p>
      <div className="space-y-3">
        {cluster.centroid_norm.map((value, index) => (
          <div key={featureNames[index] ?? index}>
            <div className="flex items-baseline justify-between text-xs">
              <span className="text-muted-foreground">{featureNames[index] ?? `Fitur ${index + 1}`}</span>
              <span className="font-mono text-foreground">{format(value, 3)}</span>
            </div>
            <div className="mt-1 h-2 overflow-hidden rounded-full bg-muted">
              <div
                className="h-full rounded-full bg-primary"
                style={{ width: `${clampPercent(value * 100)}%` }}
              />
            </div>
          </div>
        ))}
      </div>
      {size != null && (
        <p className="mt-4 text-xs text-muted-foreground">
          {formatInteger(size)} pelanggan di segmen ini.
        </p>
      )}
    </Panel>
  )
}

function StabilityPanel({
  trsFull,
  trsUnique,
  baselineV,
  baselineBeta,
}: {
  trsFull: number
  trsUnique: number
  baselineV: number
  baselineBeta: number
}) {
  const changed = Math.max(0, Math.min(100, 100 - trsFull))

  return (
    <Panel title="Apakah strategi teratas akan berubah?">
      <p className="text-sm leading-6 text-muted-foreground">
        Sapuan ini memeringkatkan ulang keenam strategi untuk 121 kombinasi v dan β. Pada{' '}
        <span className="font-semibold text-foreground">{formatPercent(trsFull)}</span> di antaranya,
        strategi #1 sama dengan peringkat referensi pada v = {format(baselineV, 1)},
        β = {format(baselineBeta, 1)}. Pada{' '}
        <span className="font-semibold text-foreground">{formatPercent(changed)}</span> sisanya,
        strategi lain menempati posisi teratas.
      </p>

      <div className="mt-4 flex h-3 overflow-hidden rounded-full bg-muted">
              <div className="bg-success" style={{ width: `${clampPercent(trsFull)}%` }} />
        <div className="bg-warning" style={{ width: `${clampPercent(changed)}%` }} />
      </div>
      <div className="mt-2 flex flex-wrap justify-between gap-2 text-xs">
        <span className="text-success-foreground">{formatPercent(trsFull)} #1 tetap</span>
        <span className="text-warning-foreground">{formatPercent(changed)} #1 berubah</span>
      </div>

      <div className="mt-4">
        <CollapsiblePanel title="Cara pengukurannya">
          <div className="space-y-2 text-xs leading-5 text-muted-foreground">
            <p>
              Referensinya adalah <strong>peringkat VIKOR dasar</strong> pada v ={' '}
              {format(baselineV, 1)}, β = {format(baselineBeta, 1)}. Ini bukan peringkat skenario
              yang sedang ditampilkan di halaman ini, jadi perubahan posisi teratas di sini tidak
              berarti halaman ini tidak konsisten.
            </p>
            <p>
              Nama teknis:{' '}
              <span className="inline-flex items-center gap-1">
                TRS penuh = {formatPercent(trsFull)}
                <InfoHint term="TRS">
                  Top Rank Stability: persentase skenario v/β yang tetap menempatkan strategi
                  yang sama di peringkat #1. Versi unik menghitung skenario duplikat sekali.
                </InfoHint>
              </span>
              ; TRS unik = {formatPercent(trsUnique)}. Angka unik menghilangkan duplikasi pada
              baris β = 1, tempat Q hanya bergantung pada jarak centroid dan tidak pada v.
            </p>
            <p>
              Ini hanya mengukur stabilitas posisi teratas. Ini tidak memvalidasi matriks
              keputusan, bobot FAHP, atau vektor target: semuanya adalah input tetap.
            </p>
          </div>
        </CollapsiblePanel>
      </div>
    </Panel>
  )
}

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

type PageStatus = 'checking' | 'ready' | 'error'

function VikorWorkspace({
  sessionId,
  onExpired,
  onValidSession,
}: {
  sessionId: string
  onExpired: () => void
  onValidSession: () => void
}) {
  const [session, setSession] = useState<SessionInfo | null>(null)
  const [clustering, setClustering] = useState<ClusteringResult | null>(null)
  const [fahp, setFahp] = useState<FahpResult | null>(null)
  const [result, setResult] = useState<VikorResult | null>(null)
  const [resultSource, setResultSource] = useState<'cached' | 'fresh' | null>(null)
  const [selectedCluster, setSelectedCluster] = useState(0)
  const [status, setStatus] = useState<PageStatus>('checking')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const clusterDetailRef = useRef<HTMLDivElement | null>(null)
  const [scenarioV, setScenarioV] = useState(FALLBACK_BASE_V)
  const [scenarioBeta, setScenarioBeta] = useState(FALLBACK_BASE_BETA)
  const [scenarioResult, setScenarioResult] = useState<VikorScenarioResult | null>(null)
  const [scenarioLoading, setScenarioLoading] = useState(false)
  const [scenarioError, setScenarioError] = useState('')
  /** Base scenario of recommended_ranking; old cached results use the fallbacks. */
  const baseV = result?.v ?? FALLBACK_BASE_V
  const baseBeta = result?.beta ?? FALLBACK_BASE_BETA

  /**
   * Selecting a cluster from the "All clusters" table used to update state
   * without moving the viewport, so the detail panel above the table looked
   * inert. Scroll only for that action; the chip row at the top should not
   * jump the page.
   */
  const selectCluster = useCallback((clusterIndex: number, scroll = false) => {
    setSelectedCluster(clusterIndex)
    if (!scroll) return
    window.requestAnimationFrame(() => {
      clusterDetailRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    })
  }, [])

  useEffect(() => {
    let cancelled = false

    void (async () => {
      try {
        const info = await fetchSessionInfo(sessionId)
        if (cancelled) return

        setSession(info)
        onValidSession()

        const query = `session_id=${encodeURIComponent(sessionId)}`
        const [clusteringData, fahpData, vikorData] = await Promise.all([
          loadOptional<ClusteringResult>(`/api/clustering/result?${query}`),
          loadOptional<FahpResult>(`/api/fahp/result?${query}`),
          loadOptional<VikorResult>(`/api/vikor/result?${query}`),
        ])
        if (cancelled) return

        setClustering(clusteringData)
        setFahp(fahpData)

        if (vikorData) {
          setResult(vikorData)
          setResultSource('cached')
          setSelectedCluster(vikorData.cluster_evaluations[0]?.cluster_index ?? 0)
          setScenarioV(vikorData.v ?? FALLBACK_BASE_V)
          setScenarioBeta(vikorData.beta ?? FALLBACK_BASE_BETA)
        }

        setStatus('ready')
      } catch (loadError: unknown) {
        if (cancelled) return
        const uiError = toUiError(loadError)

        if (isSessionExpired(uiError)) {
          onExpired()
          return
        }

        setStatus('error')
        setError(uiError.message)
      }
    })()

    return () => {
      cancelled = true
    }
  }, [sessionId, onExpired, onValidSession])

  /**
   * The backend caches all 121 (v, beta) scenarios during the VIKOR run, so
   * moving the sliders is a cache read rather than a recalculation. Debounce
   * the request so a drag does not fire one call per pixel.
   */
  useEffect(() => {
    if (!result || (scenarioV === baseV && scenarioBeta === baseBeta)) return

    let cancelled = false
    const timer = window.setTimeout(() => {
      if (cancelled) return
      setScenarioLoading(true)
      setScenarioError('')
      void (async () => {
        try {
          const query = new URLSearchParams({
            session_id: sessionId,
            v: scenarioV.toFixed(1),
            beta: scenarioBeta.toFixed(1),
          })
          const data = await apiRequest<VikorScenarioResult>(
            `/api/vikor/scenario/all?${query.toString()}`,
          )
          if (!cancelled) setScenarioResult(data)
        } catch (loadError: unknown) {
          if (cancelled) return
          const uiError = toUiError(loadError)
          if (isSessionExpired(uiError)) {
            onExpired()
            return
          }
          setScenarioError(scenarioErrorMessage(uiError))
        } finally {
          if (!cancelled) setScenarioLoading(false)
        }
      })()
    }, 250)

    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [result, scenarioV, scenarioBeta, baseV, baseBeta, sessionId, onExpired])

  const updateScenarioV = useCallback((value: number) => {
    setScenarioV(value)
    if (value === baseV && scenarioBeta === baseBeta) {
      setScenarioResult(null)
      setScenarioLoading(false)
    } else {
      setScenarioLoading(true)
    }
    setScenarioError('')
  }, [baseV, baseBeta, scenarioBeta])

  const updateScenarioBeta = useCallback((value: number) => {
    setScenarioBeta(value)
    if (scenarioV === baseV && value === baseBeta) {
      setScenarioResult(null)
      setScenarioLoading(false)
    } else {
      setScenarioLoading(true)
    }
    setScenarioError('')
  }, [baseV, baseBeta, scenarioV])

  // The backend keys the eight decision-matrix columns by label. A custom FAHP
  // leaf set is a valid result, but it cannot be combined with the fixed matrix.
  const fahpCompatible = Boolean(fahp && isVikorLeafSet(fahp.criteria_labels))
  const canRun = Boolean(clustering && fahp && fahpCompatible)

  const calculate = useCallback(async () => {
    if (busy || status !== 'ready' || !canRun) return

    setBusy(true)
    setError('')
    updatePipelineStep('vikor', 'active')
    const release = beginTask('Memeringkatkan strategi dengan VIKOR…')

    try {
      // Recompute the headline at the beta it is already labelled with. The
      // slider's exploratory beta is intentionally not used here: changing it
      // must not silently move the base result or the exported ranking.
      const query = new URLSearchParams({
        session_id: sessionId,
        beta: baseBeta.toFixed(1),
      })
      const data = await apiRequest<VikorResult>(
        `/api/vikor/calculate?${query.toString()}`,
        { method: 'POST' },
      )

      if (getCurrentSessionId() !== sessionId) return

      setResult(data)
      setResultSource('fresh')
      setSelectedCluster(data.cluster_evaluations[0]?.cluster_index ?? 0)
      setScenarioV(data.v ?? FALLBACK_BASE_V)
      setScenarioBeta(data.beta ?? FALLBACK_BASE_BETA)
      setScenarioResult(null)
      setScenarioError('')
      setScenarioLoading(false)
      updatePipelineStep('vikor', 'done')

      window.requestAnimationFrame(() => {
        document.getElementById('vikor-result')?.scrollIntoView({
          behavior: 'smooth',
          block: 'start',
        })
      })
    } catch (calculateError: unknown) {
      if (getCurrentSessionId() !== sessionId) return

      const uiError = toUiError(calculateError)
      updatePipelineStep('vikor', 'error')

      if (isSessionExpired(uiError)) {
        onExpired()
        return
      }
      if (uiError.code === 'invalid_scenario') {
        setError('Parameter β tidak valid. Gunakan kelipatan 0,1 antara 0 dan 1.')
        return
      }

      setError(uiError.message)
    } finally {
      release()
      setBusy(false)
    }
  }, [busy, status, canRun, sessionId, onExpired, baseBeta])

  const topWeights = useMemo(() => {
    if (!fahp) return []
    return fahp.criteria_labels
      .map((label, index) => ({ label, weight: fahp.vikor_weight_vector[index] ?? 0 }))
      .sort((left, right) => right.weight - left.weight)
      .slice(0, 3)
  }, [fahp])

  /**
   * The scenario endpoint returns only the ranking and compromise set; the
   * centroid and stability evidence stay in the base result. Merge by
   * alternative_index so labels do not disappear when the slider is moved.
   */
  const clusters = useMemo<VikorClusterEvaluation[]>(() => {
    const base = result?.cluster_evaluations ?? []
    if (!scenarioResult || (scenarioResult.v === baseV && scenarioResult.beta === baseBeta)) return base

    const scenarioByCluster = new Map(
      scenarioResult.cluster_evaluations.map((evaluation) => [evaluation.cluster_index, evaluation]),
    )

    return base.map((cluster) => {
      const scenario = scenarioByCluster.get(cluster.cluster_index)
      if (!scenario) return cluster

      const labels = new Map(
        cluster.recommended_ranking.map((entry) => [entry.alternative_index, entry.alternative_label]),
      )

      return {
        ...cluster,
        recommended_ranking: scenario.full_ranking.map((entry) => ({
          ...entry,
          alternative_label: labels.get(entry.alternative_index) ?? null,
        })),
        valid_compromise_solutions: scenario.compromise_solutions,
      }
    })
  }, [result, scenarioResult, baseV, baseBeta])

  /**
   * While a new scenario is loading, keep showing the last loaded one so the
   * ranking and the displayed v/beta stay in sync. The slider position and the
   * "Memuat skenario…" indicator make the pending update explicit.
   */
  const displayedV = scenarioResult?.v ?? baseV
  const displayedBeta = scenarioResult?.beta ?? baseBeta

  const activeCluster = clusters.find((cluster) => cluster.cluster_index === selectedCluster)
    ?? clusters[0]
    ?? null
  const ranking = activeCluster?.recommended_ranking ?? []
  const validSet = activeCluster?.valid_compromise_solutions ?? []

  const winningDetail = clustering
    ? (clustering.winning_model === 'LRFM' ? clustering.lrfm_details : clustering.rfm_details)
    : null
  const activeSize = activeCluster && winningDetail
    ? winningDetail.cluster_sizes[activeCluster.cluster_index]
    : undefined

  const featureNames = clustering?.winning_model === 'LRFM'
    ? ['Length', 'Recency', 'Frequency', 'Monetary']
    : ['Recency', 'Frequency', 'Monetary']

  const clusteringDetail = clustering
    ? `${clustering.winning_model} · k=${clustering.winning_k} · silhouette ${format(clustering.winning_silhouette_score)}`
    : 'Jalankan perbandingan clustering terlebih dahulu; VIKOR memeringkatkan strategi terhadap centroid setiap segmen.'

  const fahpDetail = fahp
    ? fahpCompatible
      ? `${fahp.criteria_labels.length} kriteria daun · teratas: ${topWeights
          .map((entry) => `${criterionLabel(entry.label)} ${format(entry.weight, 3)}`)
          .join(' · ')}`
      : `Label daun kustom (${fahp.criteria_labels.join(', ')}) tidak cocok dengan delapan kolom matriks keputusan.`
    : 'Hitung delapan bobot daun terlebih dahulu; VIKOR memakainya sebagai bobot kriteria.'

  const validLabels = validSet.map((index) => {
    const entry = ranking.find((candidate) => candidate.alternative_index === index)
    return entry?.alternative_label ?? `Strategi ${index + 1}`
  })

  return (
    <>
      {status === 'checking' && (
        <p className="flex items-center gap-2 text-sm text-muted-foreground">
          <LoaderCircle aria-hidden="true" className="size-4 animate-spin" />
          Memvalidasi sesi dan memuat hasil tersimpan…
        </p>
      )}

      {error && <ErrorNotice message={error} />}

      {status !== 'checking' && !session && !error && (
        <ErrorNotice message="Sesi ini tidak dapat dimuat. Unggah ulang dataset." />
      )}

      {status === 'ready' && session && (
        <div className="space-y-5">
          <p className="text-sm text-muted-foreground">
            {session.upload?.filename ? (
              <>
                Dataset: <span className="font-medium text-foreground">{session.upload.filename}</span>
                {' · '}
              </>
            ) : null}
            sesi berlaku selama{' '}
            {Math.max(1, Math.round(session.expires_in_seconds / 60))} menit lagi tanpa aktivitas.
          </p>

          <Panel title="Prasyarat">
            <div className="grid gap-3 sm:grid-cols-2">
              <PrerequisiteItem
                action="Jalankan clustering"
                detail={clusteringDetail}
                ok={Boolean(clustering)}
                title="Clustering"
                to="/clustering"
              />
              <PrerequisiteItem
                action="Hitung bobot"
                detail={fahpDetail}
                ok={fahpCompatible}
                title="Bobot FAHP"
                to="/fahp"
              />
            </div>
          </Panel>

          <Panel title="Jalankan VIKOR termodifikasi">
            <p className="text-sm text-muted-foreground">
              Hitung peringkat kompromi keenam strategi untuk setiap segmen menggunakan bobot
              FAHP dan profil klaster (v = {format(baseV, 1)}, β = {format(baseBeta, 1)}).
            </p>

            {(!clustering || !fahp) && (
              <p className="mt-3 flex items-start gap-2 rounded-md border border-warning/30 bg-warning/10 px-3 py-2 text-sm text-warning-foreground">
                <AlertTriangle aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
                Kedua prasyarat diperlukan. Jalankan langkah yang belum selesai di atas, lalu
                muat ulang halaman ini jika lencana tidak berubah.
              </p>
            )}

            {fahp && !fahpCompatible && (
              <p className="mt-3 flex items-start gap-2 rounded-md border border-warning/30 bg-warning/10 px-3 py-2 text-sm text-warning-foreground">
                <AlertTriangle aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
                Hasil FAHP tersimpan memakai label daun kustom, sedangkan matriks keputusan
                default memiliki delapan kolom tetap. VIKOR akan menolak vektor bobot ini. Hitung
                ulang FAHP dengan delapan daun proposal, atau ubah matriks keputusan agar
                kolomnya cocok dengan hasil ini.
              </p>
            )}

            <div className="mt-4">
              <button
                className="inline-flex items-center gap-2 rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:bg-primary-hover disabled:cursor-not-allowed disabled:opacity-50"
                disabled={busy || !canRun}
                onClick={calculate}
                type="button"
              >
                {busy && <LoaderCircle aria-hidden="true" className="size-4 animate-spin" />}
                {busy
                  ? 'Memeringkatkan…'
                  : result
                    ? 'Hitung ulang peringkat VIKOR'
                    : 'Hitung peringkat VIKOR'}
              </button>
            </div>
          </Panel>

          {result && (
            <div className="space-y-5" id="vikor-result">
              <div className="rounded-lg border border-primary/30 bg-primary/5 p-5">
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <h2 className="text-base font-semibold text-foreground">Hasil VIKOR termodifikasi</h2>
                    <p className="mt-1 text-sm text-muted-foreground">
                      {resultSource === 'cached'
                        ? 'Dimuat dari hasil tersimpan untuk sesi ini. Hitung ulang untuk menggantinya.'
                        : 'Dihitung dari hasil clustering dan FAHP saat ini.'}
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-2.5">
                    <Link
                      className="inline-flex items-center rounded-md border border-input bg-card px-3.5 py-2 text-sm font-medium text-foreground hover:bg-muted"
                      to="/export"
                    >
                      Ekspor laporan
                    </Link>
                    <Link
                      className="inline-flex items-center gap-2 rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:bg-primary-hover"
                      to="/sensitivity"
                    >
                      Lanjut ke analisis sensitivitas
                      <ArrowRight aria-hidden="true" className="size-4" />
                    </Link>
                  </div>
                </div>
                {resultSource === 'cached' && (result.v == null || result.beta == null) && (
                  <p className="mt-2 text-xs text-warning-foreground">
                    Hasil tersimpan ini dibuat sebelum skenario dasar dicatat. Nilai yang
                    tidak tersedia memakai bawaan v = {format(FALLBACK_BASE_V, 1)} dan β ={' '}
                    {format(FALLBACK_BASE_BETA, 1)}; hitung ulang VIKOR untuk memastikannya.
                  </p>
                )}
              </div>

              <div className="grid gap-3 sm:grid-cols-4">
                <Metric label="Cluster" value={result.total_clusters} />
                <Metric label="Strategi" value={ranking.length} />
                <Metric
                  label={
                    <span className="inline-flex items-center gap-1">
                      v (mayoritas)
                      <InfoHint term="v">
                        Bobot dominasi skor VIKOR dasar terhadap komponen jarak cluster pada
                        Q termodifikasi.
                      </InfoHint>
                    </span>
                  }
                  value={format(displayedV, 2)}
                />
                <Metric
                  label={
                    <span className="inline-flex items-center gap-1">
                      β (komponen cluster)
                      <InfoHint term="β">
                        Seberapa besar jarak strategi ke profil cluster ikut menentukan Q.
                      </InfoHint>
                    </span>
                  }
                  value={format(displayedBeta, 2)}
                />
              </div>

              <Panel title="Simulasi skenario keputusan (Parameter v dan β)">
                <p className="text-sm leading-6 text-muted-foreground">
                  Geser v (bobot mayoritas) dan β (kedekatan klaster) untuk melihat perubahan
                  peringkat dari 121 kombinasi tersimpan tanpa menghitung ulang pipeline.
                </p>
                <div className="mt-4 grid gap-5 sm:grid-cols-2">
                  <label className="block">
                    <span className="flex items-center justify-between text-sm font-medium text-foreground">
                      <span>v (bobot mayoritas)</span>
                      <span className="font-mono text-foreground">{format(scenarioV, 1)}</span>
                    </span>
                    <input
                      aria-label="v (bobot mayoritas)"
                      className="mt-2 h-8 w-full min-w-0 cursor-pointer accent-primary sm:h-6"
                      max={1}
                      min={0}
                      onChange={(event) => updateScenarioV(Number(event.target.value))}
                      step={0.1}
                      type="range"
                      value={scenarioV}
                    />
                  </label>
                  <label className="block">
                    <span className="flex items-center justify-between text-sm font-medium text-foreground">
                      <span>β (komponen cluster)</span>
                      <span className="font-mono text-foreground">{format(scenarioBeta, 1)}</span>
                    </span>
                    <input
                      aria-label="β (komponen cluster)"
                      className="mt-2 h-8 w-full min-w-0 cursor-pointer accent-primary sm:h-6"
                      max={1}
                      min={0}
                      onChange={(event) => updateScenarioBeta(Number(event.target.value))}
                      step={0.1}
                      type="range"
                      value={scenarioBeta}
                    />
                  </label>
                </div>
                <div className="mt-3 flex flex-wrap items-center gap-3 text-xs text-muted-foreground">
                  {scenarioLoading && (
                    <span className="inline-flex items-center gap-1.5">
                      <LoaderCircle aria-hidden="true" className="size-3.5 animate-spin" />
                      Memuat skenario…
                    </span>
                  )}
                  {!scenarioLoading && scenarioResult && (
                    <span>
                      Menampilkan skenario v = {format(displayedV, 1)}, β ={' '}
                      {format(displayedBeta, 1)}.
                    </span>
                  )}
                  {!scenarioLoading && !scenarioResult && (
                    <span>
                      Menampilkan hasil utama v = {format(baseV, 1)}, β = {format(baseBeta, 1)}.
                    </span>
                  )}
                </div>
                {scenarioError && (
                  <div className="mt-3">
                    <ErrorNotice message={scenarioError} />
                  </div>
                )}
              </Panel>

              <Panel title="Pilih cluster">
                <div className="flex flex-wrap gap-2">
                  {clusters.map((cluster) => {
                    const selected = cluster.cluster_index === activeCluster?.cluster_index
                    const size = winningDetail?.cluster_sizes[cluster.cluster_index]

                    return (
                      <button
                        aria-pressed={selected}
                        className={`rounded-md border px-3 py-2 text-left text-sm ${
                          selected
                            ? 'border-primary bg-accent text-accent-foreground'
                            : 'border-input bg-card text-foreground hover:bg-muted'
                        }`}
                        key={cluster.cluster_index}
                        onClick={() => setSelectedCluster(cluster.cluster_index)}
                        type="button"
                      >
                        <span className="block font-medium">Cluster {cluster.cluster_index + 1}</span>
                        {size != null && (
                          <span className="mt-0.5 block text-xs text-muted-foreground">
                            {formatInteger(size)} pelanggan
                          </span>
                        )}
                      </button>
                    )
                  })}
                </div>
                <p className="mt-3 text-xs text-muted-foreground">
                  Setiap cluster dinilai secara independen: matriks keputusan dan bobot FAHP
                  sama, tetapi komponen jarak centroid berubah per segmen.
                </p>
              </Panel>

              {activeCluster && (
                <div
                  className="scroll-mt-24 space-y-5"
                  id="vikor-cluster-detail"
                  ref={clusterDetailRef}
                >
                  <TopStrategyCard cluster={activeCluster} />

                  <Panel title={`Cluster ${activeCluster.cluster_index + 1} · peringkat kompromi`}>
                    <p className="mb-3 text-xs leading-5 text-muted-foreground">
                      Q = (1 − β)·Q<sub>base</sub> + β·d(strategi, centroid), dengan v ={' '}
                      {format(displayedV, 1)} dan β = {format(displayedBeta, 1)}. Q lebih kecil
                      lebih baik. d adalah jarak Euclidean ternormalisasi dari profil target
                      strategi ke centroid cluster ini.
                    </p>

                    <RankingTable cluster={activeCluster} />

                    <p className="mt-3 text-xs leading-5 text-muted-foreground">
                      Q<sub>base</sub> memakai{' '}
                      <span className="inline-flex items-center gap-1 font-medium text-foreground">
                        S
                        <InfoHint term="S">
                          Utility measure: jarak terbobot dari alternatif ke solusi ideal.
                          Makin kecil makin baik.
                        </InfoHint>
                      </span>{' '}
                      (jarak terbobot ke ideal) dan{' '}
                      <span className="inline-flex items-center gap-1 font-medium text-foreground">
                        R
                        <InfoHint term="R">
                          Regret measure: nilai terburuk pada satu kriteria saja. Mengukur
                          penyesalan maksimum, makin kecil makin baik.
                        </InfoHint>
                      </span>{' '}
                      (kriteria tunggal terburuk). Komponen cluster β adalah pilihan pemodelan
                      tetap, bukan bobot FAHP.
                    </p>
                  </Panel>

                  {validSet.length > 0 ? (
                    <div
                      className={`rounded-md border px-4 py-3 ${
                        validSet.length === 1
                          ? 'border-success/30 bg-success/10'
                          : 'border-warning/30 bg-warning/10'
                      }`}
                    >
                      <p
                        className={`text-sm font-semibold ${
                          validSet.length === 1 ? 'text-success-foreground' : 'text-warning-foreground'
                        }`}
                      >
                        {validSet.length === 1
                          ? 'Satu solusi kompromi'
                          : `Himpunan kompromi valid · ${validSet.length} strategi`}
                      </p>
                      <p
                        className={`mt-1 text-sm ${
                          validSet.length === 1 ? 'text-success-foreground' : 'text-warning-foreground'
                        }`}
                      >
                        {validLabels.join(' · ')}
                      </p>
                      <p
                        className={`mt-2 text-xs leading-5 ${
                          validSet.length === 1 ? 'text-success-foreground' : 'text-warning-foreground'
                        }`}
                      >
                        {validSet.length === 1
                          ? 'Solusi ini memenuhi keunggulan yang dapat diterima (selisih Q terhadap peringkat kedua minimal 1/(m−1)) dan stabilitas yang dapat diterima (terbaik pada S atau R).'
                          : 'Metode tidak memilih satu strategi secara tunggal: selisih Q terhadap peringkat kedua di bawah 1/(m−1), atau strategi dengan Q terendah bukan yang terbaik pada S atau R. Perlakukan ini sebagai himpunan yang dapat dipertahankan, bukan seri yang boleh diputus secara sembarang.'}
                      </p>
                      <p
                        className={`mt-2 text-xs ${
                          validSet.length === 1 ? 'text-success-foreground' : 'text-warning-foreground'
                        }`}
                      >
                        Validitas diuji pada Q termodifikasi (v = {format(displayedV, 1)}, β ={' '}
                        {format(displayedBeta, 1)}); S dan R tetap menjadi ukuran VIKOR dasar.
                      </p>
                    </div>
                  ) : (
                    <div className="rounded-md border border-border bg-muted px-4 py-3 text-sm text-muted-foreground">
                      Tidak ada alternatif yang lolos pemeriksaan kompromi. Ini seharusnya tidak
                      terjadi dengan input bawaan; jalankan ulang analisis.
                    </div>
                  )}

                  <div className="grid gap-4 lg:grid-cols-2">
                    <ClusterProfile
                      cluster={activeCluster}
                      featureNames={featureNames}
                      size={activeSize}
                    />
                    <StabilityPanel
                      baselineBeta={activeCluster.sensitivity_analysis.baseline_beta}
                      baselineV={activeCluster.sensitivity_analysis.baseline_v}
                      trsFull={activeCluster.sensitivity_analysis.trs_full_percent}
                      trsUnique={activeCluster.sensitivity_analysis.trs_unique_percent}
                    />
                  </div>
                </div>
              )}

              <Panel title="Semua cluster">
                <DataTable
                  headers={[
                    'Cluster',
                    'Strategi #1',
                    'Himpunan kompromi',
                    'TRS penuh (basis)',
                    'TRS unik (basis)',
                    '',
                  ]}
                  rows={clusters.map((cluster) => {
                    const top = cluster.recommended_ranking[0]

                    const isSelected = cluster.cluster_index === selectedCluster

                    return [
                      <span className="inline-flex items-center gap-2" key={`cluster-${cluster.cluster_index}`}>
                        <span
                          aria-hidden="true"
                          className={`size-1.5 rounded-full ${
                            isSelected ? 'bg-primary' : 'bg-transparent'
                          }`}
                        />
                        Cluster {cluster.cluster_index + 1}
                      </span>,
                      top?.alternative_label ?? '—',
                      cluster.valid_compromise_solutions.length,
                      formatPercent(cluster.sensitivity_analysis.trs_full_percent),
                      formatPercent(cluster.sensitivity_analysis.trs_unique_percent),
                      <button
                        aria-controls="vikor-cluster-detail"
                        aria-label={`Lihat detail cluster ${cluster.cluster_index + 1}`}
                        className="text-xs font-medium text-primary-text hover:underline"
                        key={`view-${cluster.cluster_index}`}
                        onClick={() => selectCluster(cluster.cluster_index, true)}
                        type="button"
                      >
                        {isSelected ? 'Sedang dilihat' : 'Lihat'}
                      </button>,
                    ]
                  })}
                  stickyFirstColumn
                />
                <p className="mt-2 flex flex-wrap items-center gap-1 text-xs text-muted-foreground">
                  Kolom “TRS penuh (basis)” dan “TRS unik (basis)” mengacu pada sapuan 121
                  skenario terhadap peringkat referensi β = 0, bukan pada skenario yang sedang
                  dipilih pada penggeser.
                  <InfoHint term="TRS">
                    Top Rank Stability: persentase skenario yang mempertahankan strategi #1.
                    Versi unik menghitung skenario duplikat sekali.
                  </InfoHint>
                </p>
              </Panel>


            </div>
          )}
        </div>
      )}
    </>
  )
}

export default function VikorPage() {
  const [sessionId, setSessionId] = useState<string | null>(() => getCurrentSessionId())
  const [expired, setExpired] = useState(false)

  useEffect(() => {
    const sync = () => setSessionId(getCurrentSessionId())
    window.addEventListener('session-updated', sync)
    window.addEventListener('storage', sync)
    return () => {
      window.removeEventListener('session-updated', sync)
      window.removeEventListener('storage', sync)
    }
  }, [])

  const handleExpired = useCallback(() => {
    setExpired(true)
    // Every downstream artefact lives in the server-side session, not in
    // localStorage. The only client state left to drop is the progress badge
    // row, which would otherwise keep claiming the dead session was complete.
    resetPipelineProgress()
    clearSessionId()
  }, [])

  const handleValidSession = useCallback(() => setExpired(false), [])

  return (
    <>
      <PipelineProgress currentStep="vikor" />
      <PageHeading
        title="Rekomendasi strategi pemasaran (VIKOR)"
        description="Peringkat strategi terbaik untuk setiap segmen nasabah berdasarkan bobot FAHP dan profil klaster."
      />

      {sessionId ? (
        <VikorWorkspace
          key={sessionId}
          onExpired={handleExpired}
          onValidSession={handleValidSession}
          sessionId={sessionId}
        />
      ) : expired ? (
        <Panel title="Sesi berakhir">
          <p className="text-sm text-muted-foreground">
            Server tidak lagi memiliki sesi analisis ini. Sesi disimpan di memori dan berakhir
            setelah periode tidak aktif atau backend dimulai ulang, sehingga data harus diunggah
            lagi. ID sesi yang sudah kedaluwarsa telah dihapus.
          </p>
          <Link
            className="mt-4 inline-flex rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:bg-primary-hover"
            to="/upload"
          >
            Unggah file lagi
          </Link>
        </Panel>
      ) : (
        <Panel title="Tidak ada sesi aktif">
          <p className="text-sm text-muted-foreground">
            Peringkat VIKOR terikat pada sesi analisis. Unggah file transaksi terlebih dahulu,
            lalu jalankan clustering dan FAHP untuk sesi tersebut.
          </p>
          <Link
            className="mt-4 inline-flex rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:bg-primary-hover"
            to="/upload"
          >
            Ke halaman unggah
          </Link>
        </Panel>
      )}
    </>
  )
}
