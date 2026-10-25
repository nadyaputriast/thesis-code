import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { AlertTriangle, CheckCircle2, LoaderCircle } from 'lucide-react'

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
} from '@/lib/api'
import { DataTable, ErrorNotice, PageHeading, Panel } from '@/components/common/WorkflowUI'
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

function Metric({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white px-4 py-3">
      <p className="text-xs text-slate-500">{label}</p>
      <p className="mt-1 text-lg font-semibold text-slate-900">{value}</p>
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
        ok ? 'border-emerald-200 bg-emerald-50/40' : 'border-amber-200 bg-amber-50'
      }`}
    >
      <div className="flex items-center gap-2">
        {ok
          ? <CheckCircle2 aria-hidden="true" className="size-4 text-emerald-600" />
          : <AlertTriangle aria-hidden="true" className="size-4 text-amber-600" />}
        <span className="text-sm font-medium text-slate-900">{title}</span>
      </div>
      <p className="mt-1 text-xs leading-5 text-slate-600">{detail}</p>
      {!ok && (
        <Link className="mt-2 inline-flex text-xs font-medium text-blue-700 hover:underline" to={to}>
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
    <div className="overflow-x-auto rounded-md border border-slate-200">
      <table className="w-full border-collapse text-left text-sm">
        <thead className="bg-slate-50 text-xs font-medium uppercase tracking-wide text-slate-500">
          <tr>
            <th className="px-3 py-2.5">Peringkat</th>
            <th className="px-3 py-2.5">Strategi pemasaran</th>
            <th className="px-3 py-2.5">Q</th>
            <th className="px-3 py-2.5">d(strategi, centroid)</th>
            <th className="px-3 py-2.5">Kompromi</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100">
          {cluster.recommended_ranking.map((entry) => {
            const distance = cluster.strategy_distances[entry.alternative_index]
            const isTop = entry.rank === 1

            return (
              <tr className={isTop ? 'bg-blue-50/60' : 'text-slate-700'} key={entry.alternative_index}>
                <td className="px-3 py-2.5">
                  <span className={isTop ? 'font-semibold text-blue-800' : 'font-mono'}>
                    {entry.rank}
                  </span>
                </td>
                <td className="px-3 py-2.5">
                  <span className="font-medium text-slate-900">{labelFor(entry.alternative_index)}</span>
                  {isTop && (
                    <span className="ml-2 rounded-full bg-blue-100 px-2 py-0.5 text-xs font-medium text-blue-800">
                      Q terendah
                    </span>
                  )}
                </td>
                <td className="px-3 py-2.5 font-mono">{format(entry.Q)}</td>
                <td className="px-3 py-2.5 font-mono text-slate-600">
                  {distance == null ? '—' : format(distance, 3)}
                </td>
                <td className="px-3 py-2.5">
                  {entry.is_valid_compromise ? (
                    <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-xs font-medium text-emerald-700">
                      Valid
                    </span>
                  ) : (
                    <span className="text-slate-400">—</span>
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
      <p className="mb-4 text-xs leading-5 text-slate-500">
        Dinormalisasi min–max terhadap seluruh dataset (0 = minimum global, 1 = maksimum
        global). Ini adalah karakteristik segmen, bukan skor kualitas.
      </p>
      <div className="space-y-3">
        {cluster.centroid_norm.map((value, index) => (
          <div key={featureNames[index] ?? index}>
            <div className="flex items-baseline justify-between text-xs">
              <span className="text-slate-600">{featureNames[index] ?? `Fitur ${index + 1}`}</span>
              <span className="font-mono text-slate-900">{format(value, 3)}</span>
            </div>
            <div className="mt-1 h-2 overflow-hidden rounded-full bg-slate-100">
              <div
                className="h-full rounded-full bg-blue-600"
                style={{ width: `${clampPercent(value * 100)}%` }}
              />
            </div>
          </div>
        ))}
      </div>
      {size != null && (
        <p className="mt-4 text-xs text-slate-500">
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
      <p className="text-sm leading-6 text-slate-600">
        Sapuan ini memeringkatkan ulang keenam strategi untuk 121 kombinasi v dan β. Pada{' '}
        <span className="font-semibold text-slate-900">{formatPercent(trsFull)}</span> di antaranya,
        strategi #1 sama dengan peringkat referensi pada v = {format(baselineV, 1)},
        β = {format(baselineBeta, 1)}. Pada{' '}
        <span className="font-semibold text-slate-900">{formatPercent(changed)}</span> sisanya,
        strategi lain menempati posisi teratas.
      </p>

      <div className="mt-4 flex h-3 overflow-hidden rounded-full bg-slate-100">
        <div className="bg-emerald-500" style={{ width: `${clampPercent(trsFull)}%` }} />
        <div className="bg-amber-400" style={{ width: `${clampPercent(changed)}%` }} />
      </div>
      <div className="mt-2 flex flex-wrap justify-between gap-2 text-xs">
        <span className="text-emerald-700">{formatPercent(trsFull)} #1 tetap</span>
        <span className="text-amber-700">{formatPercent(changed)} #1 berubah</span>
      </div>

      <details className="mt-4 rounded-md border border-slate-200 px-3 py-2">
        <summary className="cursor-pointer text-xs font-medium text-slate-600">
          Cara pengukurannya
        </summary>
        <div className="mt-2 space-y-2 text-xs leading-5 text-slate-500">
          <p>
            Referensinya adalah <strong>peringkat VIKOR dasar</strong> pada v ={' '}
            {format(baselineV, 1)}, β = {format(baselineBeta, 1)}. Ini bukan peringkat β = 0.5
            yang ditampilkan di halaman ini, jadi perubahan posisi teratas di sini tidak berarti
            halaman ini tidak konsisten.
          </p>
          <p>
            Nama teknis: TRS penuh = {formatPercent(trsFull)}; TRS unik ={' '}
            {formatPercent(trsUnique)}. Angka unik menghilangkan duplikasi pada baris β = 1,
            tempat Q hanya bergantung pada jarak centroid dan tidak pada v.
          </p>
          <p>
            Ini hanya mengukur stabilitas posisi teratas. Ini tidak memvalidasi matriks
            keputusan, bobot FAHP, atau vektor target — semuanya adalah input tetap.
          </p>
        </div>
      </details>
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
      const data = await apiRequest<VikorResult>(
        `/api/vikor/calculate?session_id=${encodeURIComponent(sessionId)}`,
        { method: 'POST' },
      )

      if (getCurrentSessionId() !== sessionId) return

      setResult(data)
      setResultSource('fresh')
      setSelectedCluster(data.cluster_evaluations[0]?.cluster_index ?? 0)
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

      setError(uiError.message)
    } finally {
      release()
      setBusy(false)
    }
  }, [busy, status, canRun, sessionId, onExpired])

  const topWeights = useMemo(() => {
    if (!fahp) return []
    return fahp.criteria_labels
      .map((label, index) => ({ label, weight: fahp.vikor_weight_vector[index] ?? 0 }))
      .sort((left, right) => right.weight - left.weight)
      .slice(0, 3)
  }, [fahp])

  const clusters = result?.cluster_evaluations ?? []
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
        <p className="flex items-center gap-2 text-sm text-slate-600">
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
          <p className="text-sm text-slate-600">
            {session.upload?.filename ? (
              <>
                Dataset: <span className="font-medium text-slate-900">{session.upload.filename}</span>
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
            <p className="text-sm text-slate-600">
              VIKOR memeringkatkan keenam strategi literatur secara terpisah untuk setiap
              segmen. Metode ini menggabungkan delapan bobot kriteria FAHP dengan matriks
              keputusan skala peringkat (Tabel 9.5) dan jarak ternormalisasi dari profil target
              setiap strategi (Tabel 7.3) ke centroid segmen.
            </p>
            <p className="mt-2 text-sm text-slate-600">
              Indeks kompromi memakai v = 0.5 (aturan mayoritas) dan β = 0.5 (bobot kedekatan
              cluster). β adalah pilihan pemodelan tetap, bukan bobot turunan FAHP; sapuan
              sensitivitas menguji kedua parameter.
            </p>

            {(!clustering || !fahp) && (
              <p className="mt-3 flex items-start gap-2 rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-800">
                <AlertTriangle aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
                Kedua prasyarat diperlukan. Jalankan langkah yang belum selesai di atas, lalu
                muat ulang halaman ini jika lencana tidak berubah.
              </p>
            )}

            {fahp && !fahpCompatible && (
              <p className="mt-3 flex items-start gap-2 rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-800">
                <AlertTriangle aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
                Hasil FAHP tersimpan memakai label daun kustom, sedangkan matriks keputusan
                default memiliki delapan kolom tetap. VIKOR akan menolak vektor bobot ini. Hitung
                ulang FAHP dengan delapan daun proposal, atau ubah matriks keputusan agar
                kolomnya cocok dengan hasil ini.
              </p>
            )}

            <div className="mt-4">
              <button
                className="inline-flex items-center gap-2 rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800 disabled:cursor-not-allowed disabled:opacity-50"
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
              <div>
                <h2 className="text-base font-semibold text-slate-900">Hasil VIKOR termodifikasi</h2>
                <p className="mt-1 text-sm text-slate-500">
                  {resultSource === 'cached'
                    ? 'Dimuat dari hasil tersimpan untuk sesi ini. Hitung ulang untuk menggantinya.'
                    : 'Dihitung dari hasil clustering dan FAHP saat ini.'}
                </p>
              </div>

              <div className="grid gap-3 sm:grid-cols-4">
                <Metric label="Cluster" value={result.total_clusters} />
                <Metric label="Strategi" value={ranking.length} />
                <Metric label="v (mayoritas)" value="0.50" />
                <Metric label="β (komponen cluster)" value="0.50" />
              </div>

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
                            ? 'border-blue-700 bg-blue-50 text-blue-900'
                            : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
                        }`}
                        key={cluster.cluster_index}
                        onClick={() => setSelectedCluster(cluster.cluster_index)}
                        type="button"
                      >
                        <span className="block font-medium">Cluster {cluster.cluster_index + 1}</span>
                        {size != null && (
                          <span className="mt-0.5 block text-xs text-slate-500">
                            {formatInteger(size)} pelanggan
                          </span>
                        )}
                      </button>
                    )
                  })}
                </div>
                <p className="mt-3 text-xs text-slate-500">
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
                  <Panel title={`Cluster ${activeCluster.cluster_index + 1} · peringkat kompromi`}>
                    <p className="mb-3 text-xs leading-5 text-slate-500">
                      Q = (1 − β)·Q<sub>base</sub> + β·d(strategi, centroid), dengan v = 0.5 dan
                      β = 0.5. Q lebih kecil lebih baik. d adalah jarak Euclidean ternormalisasi
                      dari profil target strategi ke centroid cluster ini.
                    </p>

                    <RankingTable cluster={activeCluster} />

                    <p className="mt-3 text-xs leading-5 text-slate-500">
                      Q<sub>base</sub> memakai S (jarak terbobot ke ideal) dan R (kriteria tunggal
                      terburuk). Komponen cluster 0.5 adalah pilihan pemodelan tetap, bukan bobot
                      FAHP.
                    </p>
                  </Panel>

                  {validSet.length > 0 ? (
                    <div
                      className={`rounded-md border px-4 py-3 ${
                        validSet.length === 1
                          ? 'border-emerald-200 bg-emerald-50'
                          : 'border-amber-200 bg-amber-50'
                      }`}
                    >
                      <p
                        className={`text-sm font-semibold ${
                          validSet.length === 1 ? 'text-emerald-900' : 'text-amber-900'
                        }`}
                      >
                        {validSet.length === 1
                          ? 'Satu solusi kompromi'
                          : `Himpunan kompromi valid · ${validSet.length} strategi`}
                      </p>
                      <p
                        className={`mt-1 text-sm ${
                          validSet.length === 1 ? 'text-emerald-800' : 'text-amber-800'
                        }`}
                      >
                        {validLabels.join(' · ')}
                      </p>
                      <p
                        className={`mt-2 text-xs leading-5 ${
                          validSet.length === 1 ? 'text-emerald-700' : 'text-amber-700'
                        }`}
                      >
                        {validSet.length === 1
                          ? 'Solusi ini memenuhi keunggulan yang dapat diterima (selisih Q terhadap peringkat kedua minimal 1/(m−1)) dan stabilitas yang dapat diterima (terbaik pada S atau R).'
                          : 'Metode tidak memilih satu strategi secara tunggal: selisih Q terhadap peringkat kedua di bawah 1/(m−1), atau strategi dengan Q terendah bukan yang terbaik pada S atau R. Perlakukan ini sebagai himpunan yang dapat dipertahankan, bukan seri yang boleh diputus secara sembarang.'}
                      </p>
                      <p
                        className={`mt-2 text-xs ${
                          validSet.length === 1 ? 'text-emerald-700' : 'text-amber-700'
                        }`}
                      >
                        Validitas diuji pada Q termodifikasi (v = 0.5, β = 0.5); S dan R tetap
                        menjadi ukuran VIKOR dasar.
                      </p>
                    </div>
                  ) : (
                    <div className="rounded-md border border-slate-200 bg-slate-50 px-4 py-3 text-sm text-slate-600">
                      Tidak ada alternatif yang lolos pemeriksaan kompromi. Ini seharusnya tidak
                      terjadi dengan input default; jalankan ulang analisis.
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
                  headers={['Cluster', 'Strategi #1', 'Himpunan kompromi', '#1 tetap', 'Tampilan unik', '']}
                  rows={clusters.map((cluster) => {
                    const top = cluster.recommended_ranking[0]

                    const isSelected = cluster.cluster_index === selectedCluster

                    return [
                      <span className="inline-flex items-center gap-2" key={`cluster-${cluster.cluster_index}`}>
                        <span
                          aria-hidden="true"
                          className={`size-1.5 rounded-full ${
                            isSelected ? 'bg-blue-700' : 'bg-transparent'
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
                        className="text-xs font-medium text-blue-700 hover:underline"
                        key={`view-${cluster.cluster_index}`}
                        onClick={() => selectCluster(cluster.cluster_index, true)}
                        type="button"
                      >
                        {isSelected ? 'Sedang dilihat' : 'Lihat'}
                      </button>,
                    ]
                  })}
                />
              </Panel>

              <Panel title="Langkah berikutnya">
                <p className="text-sm text-slate-600">
                  Halaman sensitivitas memetakan sapuan 11×11 (v, β) lengkap untuk satu cluster:
                  strategi mana yang tetap di atas dan bagaimana peringkat lengkap berkorelasi
                  dengan peringkat referensi.
                </p>
                <div className="mt-4 flex flex-wrap gap-3">
                  <Link
                    className="inline-flex rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800"
                    to="/sensitivity"
                  >
                    Buka analisis sensitivitas
                  </Link>
                  <Link
                    className="inline-flex rounded-md border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
                    to="/export"
                  >
                    Ekspor laporan
                  </Link>
                </div>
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
      <PageHeading
        title="Peringkat kompromi VIKOR"
        description="Peringkatkan strategi pemasaran per segmen pelanggan menggunakan bobot FAHP, centroid segmen, dan sapuan stabilitas 121 skenario."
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
          <p className="text-sm text-slate-600">
            Server tidak lagi memiliki sesi analisis ini. Sesi disimpan di memori dan berakhir
            setelah periode tidak aktif atau backend dimulai ulang, sehingga data harus diunggah
            lagi. ID sesi yang sudah kedaluwarsa telah dihapus.
          </p>
          <Link
            className="mt-4 inline-flex rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800"
            to="/upload"
          >
            Unggah file lagi
          </Link>
        </Panel>
      ) : (
        <Panel title="Tidak ada sesi aktif">
          <p className="text-sm text-slate-600">
            Peringkat VIKOR terikat pada sesi analisis. Unggah file transaksi terlebih dahulu,
            lalu jalankan clustering dan FAHP untuk sesi tersebut.
          </p>
          <Link
            className="mt-4 inline-flex rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800"
            to="/upload"
          >
            Ke halaman unggah
          </Link>
        </Panel>
      )}
    </>
  )
}
