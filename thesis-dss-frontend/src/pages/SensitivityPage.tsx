import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { AlertTriangle, LoaderCircle } from 'lucide-react'

import {
  ApiError,
  apiRequest,
  clearSessionId,
  fetchSessionInfo,
  getCurrentSessionId,
  resetPipelineProgress,
  updatePipelineStep,
  type SessionInfo,
  type SensitivityResult,
  type VikorResult,
} from '@/lib/api'
import { ErrorNotice, PageHeading, Panel } from '@/components/common/WorkflowUI'

type SensitivityCell = SensitivityResult['cells'][number]

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function format(value: number, digits = 4): string {
  return value.toLocaleString('id-ID', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })
}

function formatPercent(value: number, digits = 1): string {
  return `${format(value, digits)}%`
}

/**
 * Cells are keyed by tenths, not by raw floats: 0.1 + 0.2 arithmetic has no
 * place in a lookup table. v and beta are always multiples of 0.1.
 */
function cellKey(v: number, beta: number): string {
  return `${Math.round(v * 10)}-${Math.round(beta * 10)}`
}

/**
 * Spearman rho mapped to a readable, theme-aware heatmap:
 * -1 destructive, 0 neutral, +1 success.
 * The color shows how much of the FULL ranking survives, not just the top.
 */
function rhoColor(rho: number): string {
  const clamped = Math.max(-1, Math.min(1, Number.isFinite(rho) ? rho : 0))
  const tone = clamped >= 0 ? 'var(--success)' : 'var(--destructive)'
  return `color-mix(in oklab, ${tone} ${Math.round(Math.abs(clamped) * 40)}%, var(--muted))`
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

function Metric({ label, value, hint }: { label: string; value: string | number; hint?: string }) {
  return (
    <div className="rounded-lg border border-border bg-card px-4 py-3">
      <p className="text-xs text-muted-foreground">{label}</p>
      <p className="mt-1 text-lg font-semibold text-foreground">{value}</p>
      {hint && <p className="mt-1 text-xs leading-5 text-muted-foreground">{hint}</p>}
    </div>
  )
}

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

type PageStatus = 'checking' | 'ready' | 'error'
type ReportStatus = 'idle' | 'loading' | 'ready' | 'error'

function SensitivityWorkspace({
  sessionId,
  onExpired,
  onValidSession,
}: {
  sessionId: string
  onExpired: () => void
  onValidSession: () => void
}) {
  const [session, setSession] = useState<SessionInfo | null>(null)
  const [vikor, setVikor] = useState<VikorResult | null>(null)
  const [report, setReport] = useState<SensitivityResult | null>(null)
  const [reportStatus, setReportStatus] = useState<ReportStatus>('idle')
  const [selectedCluster, setSelectedCluster] = useState(0)
  const [selectedCellKey, setSelectedCellKey] = useState<string | null>(null)
  const [status, setStatus] = useState<PageStatus>('checking')
  const [error, setError] = useState('')
  const [reportError, setReportError] = useState('')

  useEffect(() => {
    let cancelled = false

    void (async () => {
      try {
        const info = await fetchSessionInfo(sessionId)
        if (cancelled) return

        setSession(info)
        onValidSession()

        const vikorData = await loadOptional<VikorResult>(
          `/api/vikor/result?session_id=${encodeURIComponent(sessionId)}`,
        )
        if (cancelled) return

        setVikor(vikorData)
        if (vikorData) {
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

  useEffect(() => {
    if (status !== 'ready' || !vikor) return

    let cancelled = false

    void (async () => {
      setReportStatus('loading')
      setReportError('')
      updatePipelineStep('sensitivity', 'active')

      try {
        const query = new URLSearchParams({
          session_id: sessionId,
          cluster_index: String(selectedCluster),
        })
        const data = await apiRequest<SensitivityResult>(`/api/sensitivity/report?${query}`)
        if (cancelled) return

        setReport(data)
        setReportStatus('ready')
        setSelectedCellKey(cellKey(data.baseline_v, data.baseline_beta))
        updatePipelineStep('sensitivity', 'done')
      } catch (loadError: unknown) {
        if (cancelled) return
        const uiError = toUiError(loadError)

        if (isSessionExpired(uiError)) {
          onExpired()
          return
        }

        setReport(null)
        setReportStatus('error')
        setReportError(uiError.message)
        updatePipelineStep('sensitivity', 'error')
      }
    })()

    return () => {
      cancelled = true
    }
  }, [status, vikor, selectedCluster, sessionId, onExpired])

  const clusters = vikor?.cluster_evaluations ?? []
  const activeEvaluation = clusters.find((cluster) => cluster.cluster_index === selectedCluster)
    ?? clusters[0]
    ?? null

  const labelFor = useCallback((index: number) => (
    activeEvaluation?.recommended_ranking.find((entry) => entry.alternative_index === index)?.alternative_label
    ?? `Strategi ${index + 1}`
  ), [activeEvaluation])

  const cellByKey = useMemo(() => {
    const map = new Map<string, SensitivityCell>()
    if (report) {
      for (const cell of report.cells) map.set(cellKey(cell.v, cell.beta), cell)
    }
    return map
  }, [report])

  const selectedCell = report && selectedCellKey
    ? cellByKey.get(selectedCellKey) ?? null
    : null

  const topStrategyCounts = useMemo(() => {
    if (!report) return []
    const counts = new Map<number, number>()
    for (const cell of report.cells) {
      counts.set(cell.top_rank_alternative, (counts.get(cell.top_rank_alternative) ?? 0) + 1)
    }
    return [...counts.entries()].sort((left, right) => right[1] - left[1])
  }, [report])

  const baselineCell = report
    ? cellByKey.get(cellKey(report.baseline_v, report.baseline_beta)) ?? null
    : null

  const baselineTopCount = baselineCell
    ? topStrategyCounts.find(([index]) => index === baselineCell.top_rank_alternative)?.[1] ?? 0
    : 0

  const topChangedCount = report ? report.cells.length - baselineTopCount : 0

  return (
    <>
      {status === 'checking' && (
        <p className="flex items-center gap-2 text-sm text-muted-foreground">
          <LoaderCircle aria-hidden="true" className="size-4 animate-spin" />
          Memvalidasi sesi dan memuat hasil VIKOR…
        </p>
      )}

      {error && <ErrorNotice message={error} />}

      {status !== 'checking' && !session && !error && (
        <ErrorNotice message="Sesi ini tidak dapat dimuat. Unggah ulang dataset." />
      )}

      {status === 'ready' && session && !vikor && (
        <Panel title="Hasil VIKOR diperlukan">
          <p className="text-sm text-muted-foreground">
            Sapuan sensitivitas dihitung di dalam proses VIKOR dan disimpan per cluster.
            Belum ada hasil VIKOR untuk sesi ini, jadi belum ada yang dapat digambarkan.
          </p>
          <Link
            className="mt-4 inline-flex rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:bg-primary-hover"
            to="/vikor"
          >
            Jalankan peringkat VIKOR
          </Link>
        </Panel>
      )}

      {status === 'ready' && session && vikor && (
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

          <Panel title="Pilih cluster">
            <div className="flex flex-wrap gap-2">
              {clusters.map((cluster) => {
                const selected = cluster.cluster_index === activeEvaluation?.cluster_index

                return (
                  <button
                    aria-pressed={selected}
                    className={`rounded-md border px-3 py-2 text-sm font-medium ${
                      selected
                        ? 'border-primary bg-accent text-accent-foreground'
                        : 'border-input bg-card text-foreground hover:bg-muted'
                    }`}
                    key={cluster.cluster_index}
                    onClick={() => setSelectedCluster(cluster.cluster_index)}
                    type="button"
                  >
                    Cluster {cluster.cluster_index + 1}
                  </button>
                )
              })}
            </div>
            <p className="mt-3 text-xs leading-5 text-muted-foreground">
              Sapuan ini memeringkatkan ulang keenam strategi untuk semua 11 × 11 kombinasi v
              (bobot mayoritas) dan β (bobot kedekatan cluster). Matriks keputusan, bobot FAHP,
              dan centroid cluster ini tetap.
            </p>
          </Panel>

          {reportStatus === 'loading' && (
            <p className="flex items-center gap-2 text-sm text-muted-foreground">
              <LoaderCircle aria-hidden="true" className="size-4 animate-spin" />
              Memuat sapuan 121 skenario tersimpan…
            </p>
          )}

          {reportError && <ErrorNotice message={reportError} />}

          {report && reportStatus === 'ready' && (
            <>
              <Panel title="Apa arti persentase stabilitas?">
                <p className="text-sm leading-6 text-muted-foreground">
                  Sapuan ini menguji 121 kombinasi parameter (11 nilai v × 11 nilai β). Persentase
                  stabilitas adalah bagian skenario yang tetap memilih strategi yang sama di
                  peringkat pertama: <strong className="text-foreground">100%</strong> berarti
                  rekomendasi tidak berubah di semua skenario, sedangkan{' '}
                  <strong className="text-foreground">50%</strong> berarti rekomendasi berganti di
                  separuh skenario. Angka ini dihitung dari posisi #1, bukan dari rumus korelasi
                  peringkat, sehingga dapat dibaca langsung sebagai tingkat keyakinan rekomendasi.
                </p>
              </Panel>

              <div className="grid gap-3 sm:grid-cols-3">
                <Metric
                  hint="Pembanding awal v dan β untuk seluruh sapuan."
                  label="Titik referensi"
                  value={`v ${format(report.baseline_v, 1)} · β ${format(report.baseline_beta, 1)}`}
                />
                <Metric
                  hint="Bagian skenario yang mempertahankan strategi #1."
                  label="#1 tetap"
                  value={formatPercent(report.trs_full_percent)}
                />
                <Metric
                  hint="Sama, dengan skenario duplikat dihitung sekali."
                  label="#1 tetap (unik)"
                  value={formatPercent(report.trs_unique_percent)}
                />
              </div>

              <Panel title={`Kapan #1 berubah? · cluster ${selectedCluster + 1}`}>
                <p className="mb-4 text-sm leading-6 text-muted-foreground">
                  Persentase skenario yang mempertahankan strategi utama di peringkat pertama
                  dibanding strategi alternatif lainnya.
                </p>
                {baselineCell ? (
                  <>
                    <p className="text-sm leading-6 text-muted-foreground">
                      Peringkat referensi pada v = {format(report.baseline_v, 1)}, β ={' '}
                      {format(report.baseline_beta, 1)} menempatkan{' '}
                      <strong className="text-foreground">
                        {labelFor(baselineCell.top_rank_alternative)}
                      </strong>{' '}
                      di posisi pertama. Strategi ini tetap pertama pada{' '}
                      <strong className="text-foreground">{baselineTopCount}</strong> dari{' '}
                      {report.cells.length} skenario (
                      {formatPercent((baselineTopCount / report.cells.length) * 100)}); strategi
                      lain mengambil alih pada{' '}
                      <strong className="text-foreground">{topChangedCount}</strong> skenario.
                    </p>
                    <p className="mt-2 text-xs leading-5 text-muted-foreground">
                      Peringkat VIKOR utama memakai β pilihan pemodelan (bawaan 0,7).
                      Referensi ini sengaja memakai β = {format(report.baseline_beta, 1)}{' '}
                      agar metrik stabilitas mengukur
                      peringkat VIKOR murni tanpa komponen jarak cluster; perbedaan #1 di sini
                      memang diharapkan, bukan kontradiksi.
                    </p>
                  </>
                ) : (
                  <p className="text-sm text-muted-foreground">
                    Sel referensi tidak ada dalam sapuan ini. Distribusi di bawah tetap
                    menunjukkan strategi mana yang berada di peringkat pertama.
                  </p>
                )}

                <div className="mt-4 space-y-3">
                  {topStrategyCounts.length === 0 ? (
                    <p className="text-sm text-muted-foreground">Tidak ada skenario yang dikembalikan.</p>
                  ) : (
                    topStrategyCounts.map(([index, count]) => {
                      const isReference = baselineCell?.top_rank_alternative === index
                      return (
                        <div key={index}>
                          <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs">
                            <span
                              className={
                                isReference
                                  ? 'font-semibold text-foreground'
                                  : 'text-foreground'
                              }
                            >
                              {labelFor(index)}
                              {isReference && (
                                <span className="ml-2 rounded-full bg-accent px-2 py-0.5 text-[10px] font-medium text-primary-text">
                                  referensi #1
                                </span>
                              )}
                            </span>
                            <span className="font-mono text-muted-foreground">
                              {count} / {report.cells.length} ·{' '}
                              {formatPercent((count / report.cells.length) * 100)}
                            </span>
                          </div>
                          <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-muted">
                            <div
                              className={`h-full rounded-full ${
                                isReference ? 'bg-success' : 'bg-primary'
                              }`}
                              style={{ width: `${(count / report.cells.length) * 100}%` }}
                            />
                          </div>
                        </div>
                      )
                    })
                  )}
                </div>

                <p className="mt-3 text-xs leading-5 text-muted-foreground">
                  Ini adalah distribusi mentah strategi peringkat pertama di seluruh sapuan.
                  Jika satu batang mendominasi, rekomendasi tahan terhadap perubahan v dan β.
                  Jika batang-batangnya terbagi, pilihan parameter mengubah rekomendasi.
                </p>
              </Panel>

              <details className="rounded-lg border border-border bg-card">
                <summary className="cursor-pointer px-5 py-4 text-base font-semibold text-foreground">
                  Jelajahi sapuan lengkap 11×11
                </summary>
                <div className="border-t border-border p-5">
                  <div className="mb-4 rounded-md border border-border bg-muted px-4 py-3">
                    <p className="text-sm font-semibold text-foreground">Cara membaca heatmap</p>
                    <ul className="mt-2 space-y-1.5 text-sm leading-6 text-foreground">
                      <li>
                        Untuk keputusan bisnis, perhatikan dua hal saja: warna sel menunjukkan
                        seberapa mirip urutan strategi dengan rekomendasi awal, dan tanda{' '}
                        <strong>×</strong> menunjukkan strategi peringkat pertama berganti.
                      </li>
                      <li>
                        Setiap sel adalah satu kombinasi parameter <strong>(v, β)</strong>.
                        Baris adalah β dan kolom adalah v; keduanya disapu dari 0,0 sampai 1,0.
                      </li>
                      <li>
                        Warna sel menunjukkan <strong>Spearman ρ</strong> antara urutan lengkap
                        keenam strategi pada kombinasi itu dan urutan pada sel referensi.
                        ρ = 1 berarti urutannya identik; ρ mendekati 0 berarti urutannya berubah
                        banyak; ρ negatif berarti urutannya cenderung terbalik.
                      </li>
                      <li>
                        Tanda <strong>×</strong> berarti strategi peringkat #1 berbeda dari
                        strategi #1 pada sel referensi. Nilai ρ bisa tetap tinggi walaupun #1
                        berubah, karena ρ membandingkan seluruh urutan, bukan hanya peringkat
                        teratas.
                      </li>
                      <li>
                        Titik biru menandai <strong>sel referensi</strong>, yaitu nilai v dan β
                        yang dipakai pada perhitungan VIKOR utama.
                      </li>
                      <li>
                        Klik sel untuk melihat detail v, β, strategi #1, ρ, dan status perubahan
                        #1.
                      </li>
                    </ul>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="border-separate border-spacing-1">
                      <thead>
                        <tr>
                          <th className="sticky left-0 z-10 bg-card px-2 text-left text-sm font-medium text-muted-foreground">
                            β \ v
                          </th>
                          {report.v_values.map((v) => (
                            <th
                              className="px-1 text-center text-sm font-medium text-muted-foreground"
                              key={v}
                            >
                              {format(v, 1)}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {[...report.beta_values].reverse().map((beta) => (
                          <tr key={beta}>
                            <th className="sticky left-0 z-10 bg-card px-2 text-right text-sm font-medium text-muted-foreground">
                              {format(beta, 1)}
                            </th>
                            {report.v_values.map((v) => {
                              const key = cellKey(v, beta)
                              const cell = cellByKey.get(key)

                              if (!cell) {
                                return <td className="size-9" key={key} />
                              }

                              const isSelected = key === selectedCellKey
                              const isBaseline = key === cellKey(report.baseline_v, report.baseline_beta)
                              const description = [
                                `v ${format(cell.v, 1)}`,
                                `β ${format(cell.beta, 1)}`,
                                `#1 ${labelFor(cell.top_rank_alternative)}`,
                                `ρ ${format(cell.spearman_rho, 3)}`,
                                cell.top_stable ? '#1 tetap' : '#1 berubah',
                              ].join(' · ')

                              return (
                                <td key={key}>
                                  <button
                                    aria-label={description}
                                    className={`relative size-9 rounded-sm border transition ${
                                      isSelected
                                        ? 'border-primary ring-2 ring-primary/40'
                                        : 'border-transparent hover:border-ring'
                                    }`}
                                    onClick={() => setSelectedCellKey(key)}
                                    style={{ backgroundColor: rhoColor(cell.spearman_rho) }}
                                    title={description}
                                    type="button"
                                  >
                                    {!cell.top_stable && (
                                      <span className="absolute inset-0 flex items-center justify-center text-sm leading-none text-foreground">
                                        ×
                                      </span>
                                    )}
                                    {isBaseline && (
                                      <span className="absolute right-0.5 top-0.5 size-1.5 rounded-full bg-primary" />
                                    )}
                                  </button>
                                </td>
                              )
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-2 text-sm text-muted-foreground">
                    <span className="flex items-center gap-2">
                      <span className="text-xs font-medium text-muted-foreground">ρ</span>
                      <span
                        className="h-3 w-32 rounded-full"
                        style={{
                          background:
                            'linear-gradient(to right, color-mix(in oklab, var(--destructive) 40%, var(--muted)), var(--muted), color-mix(in oklab, var(--success) 40%, var(--muted)))',
                        }}
                      />
                      <span>−1 (terbalik)</span>
                      <span className="text-muted-foreground">·</span>
                      <span>0</span>
                      <span className="text-muted-foreground">·</span>
                      <span>+1 (identik)</span>
                    </span>
                    <span>× = peringkat #1 berubah</span>
                    <span className="flex items-center gap-1.5">
                      <span className="size-2 rounded-full bg-primary" /> sel referensi
                    </span>
                  </div>

                  {selectedCell && (
                    <div className="mt-4 rounded-md border border-border bg-muted px-4 py-3">
                      <p className="text-sm font-semibold text-foreground">
                        v = {format(selectedCell.v, 1)} · β = {format(selectedCell.beta, 1)}
                      </p>
                      <dl className="mt-2 grid gap-3 text-sm sm:grid-cols-3">
                        <div>
                          <dt className="text-sm text-muted-foreground">Strategi #1</dt>
                          <dd className="mt-0.5 text-foreground">
                            {labelFor(selectedCell.top_rank_alternative)}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-sm text-muted-foreground">Spearman ρ</dt>
                          <dd className="mt-0.5 font-mono text-foreground">
                            {format(selectedCell.spearman_rho, 4)}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-sm text-muted-foreground">#1 vs referensi</dt>
                          <dd className="mt-0.5 text-foreground">
                            {selectedCell.top_stable ? 'Tetap' : 'Berubah'}
                          </dd>
                        </div>
                      </dl>
                    </div>
                  )}
                </div>
              </details>

              <div className="flex flex-wrap gap-3">
                <Link
                  className="inline-flex rounded-md border border-input bg-card px-4 py-2 text-sm font-medium text-foreground hover:bg-muted"
                  to="/vikor"
                >
                  Kembali ke peringkat VIKOR
                </Link>
                <Link
                  className="inline-flex rounded-md border border-input bg-card px-4 py-2 text-sm font-medium text-foreground hover:bg-muted"
                  to="/export"
                >
                  Ekspor laporan
                </Link>
              </div>
            </>
          )}

          {reportStatus === 'error' && reportError && (
            <p className="flex items-start gap-2 text-xs text-muted-foreground">
              <AlertTriangle aria-hidden="true" className="mt-0.5 size-3.5 shrink-0" />
              Sapuan tersimpan bersifat per cluster. Jika cluster ini belum memiliki cache,
              jalankan ulang VIKOR untuk sesi ini.
            </p>
          )}
        </div>
      )}
    </>
  )
}

export default function SensitivityPage() {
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
        title="Uji stabilitas rekomendasi (Analisis sensitivitas)"
        description="Menguji seberapa konsisten rekomendasi strategi utama bertahan di posisi #1 pada 121 kombinasi skenario parameter."
      />

      {sessionId ? (
        <SensitivityWorkspace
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
            Analisis sensitivitas terikat pada sesi analisis. Unggah file transaksi terlebih
            dahulu, lalu jalankan clustering, FAHP, dan VIKOR untuk sesi tersebut.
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
