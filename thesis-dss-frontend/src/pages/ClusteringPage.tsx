import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { LoaderCircle } from 'lucide-react'
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  ApiError,
  apiRequest,
  clearSessionId,
  fetchSessionInfo,
  getCurrentSessionId,
  resetPipelineProgress,
  updatePipelineStep,
  type ClusteringResult,
  type FeatureCorrelation,
  type FeaturePreprocessingTrace,
  type FeatureSetDetail,
  type HistogramSummary,
  type SessionInfo,
  type StageReport,
} from '@/lib/api'
import {
  CollapsiblePanel,
  DataTable,
  ErrorNotice,
  PageHeading,
  Panel,
} from '@/components/common/WorkflowUI'
import {
  MODEL_FEATURES,
  clusterReadings,
  countLabels,
  formatInt,
  formatNumber,
  formatPercent,
  type FeatureMeta,
} from '@/lib/segments'
import { SegmentDashboard } from '@/components/clustering/SegmentDashboard'
import { beginTask } from '@/lib/busy'

// ---------------------------------------------------------------------------
// Formatting helpers
// ---------------------------------------------------------------------------

function formatDuration(ms: number | null | undefined): string {
  if (ms == null || !Number.isFinite(ms)) return '—'
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${ms.toFixed(0)} ms`
}

const TIMING_LABELS: Record<string, string> = {
  cleaning_ms: 'Pembersihan data',
  feature_extraction_ms: 'Reduksi (agregasi RFM/LRFM)',
  clustering_ms: 'Transformasi + clustering',
  total_ms: 'Total pipeline',
}

/** Fixed two decimals, Indonesian locale, so matrix cells line up. */
function formatCorrelation(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '—'
  const normalized = Math.abs(value) < 0.005 ? 0 : value
  return normalized.toLocaleString('id-ID', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })
}

type UiError = { message: string; code: string | null; status: number }

function toUiError(error: unknown): UiError {
  if (error instanceof ApiError) {
    return { message: error.message, code: error.code, status: error.status }
  }
  if (error instanceof Error) return { message: error.message, code: null, status: 0 }
  return { message: 'Terjadi kesalahan tak terduga. Coba lagi.', code: null, status: 0 }
}

/**
 * The backend returns `code: "session_expired"` for both a 404 (never
 * existed / wrong company) and a 410 (evicted while the request was in
 * flight), so the code -- not the status -- is the contract.
 */
function isSessionExpired(error: UiError): boolean {
  return error.code === 'session_expired' || error.status === 410
}

// ---------------------------------------------------------------------------
// Small presentational pieces
// ---------------------------------------------------------------------------

function Metric({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white px-3 py-2.5">
      <p className="text-xs font-medium text-slate-500">{label}</p>
      <p className="mt-1 break-words text-lg font-semibold text-slate-900">{value}</p>
    </div>
  )
}

function SectionIntro({ children }: { children: React.ReactNode }) {
  return <p className="mb-3 text-sm text-slate-500">{children}</p>
}

function Notice({ tone, children }: { tone: 'info' | 'warning'; children: React.ReactNode }) {
  const classes =
    tone === 'warning'
      ? 'border-amber-200 bg-amber-50 text-amber-900'
      : 'border-slate-200 bg-slate-50 text-slate-700'
  return <div className={`rounded-md border px-3 py-2 text-sm ${classes}`}>{children}</div>
}

// ---------------------------------------------------------------------------
// Elbow chart (no chart dependency)
// ---------------------------------------------------------------------------

function ElbowChart({
  title,
  points,
  optimalK,
  elbowK,
}: {
  title: string
  points: { k: number; wcss: number }[]
  /** k actually used by the model (silhouette maximum by default). */
  optimalK: number
  /** k proposed by the elbow detector; reported, usually not the one used. */
  elbowK?: number | null
}) {
  const sortedPoints = [...points]
    .filter((point) => Number.isFinite(point.k) && Number.isFinite(point.wcss) && point.wcss >= 0)
    .sort((a, b) => a.k - b.k)

  if (sortedPoints.length === 0) {
    return (
      <Panel title={title}>
        <p className="text-sm text-slate-500">Kurva elbow tidak tersedia untuk proses ini.</p>
      </Panel>
    )
  }

  const width = 480
  const height = 260
  const padding = { top: 18, right: 18, bottom: 42, left: 62 }
  const plotWidth = width - padding.left - padding.right
  const plotHeight = height - padding.top - padding.bottom

  const minK = Math.min(...sortedPoints.map((point) => point.k))
  const maxK = Math.max(...sortedPoints.map((point) => point.k))
  const maxWcss = Math.max(...sortedPoints.map((point) => point.wcss))
  const yMax = maxWcss > 0 ? maxWcss * 1.1 : 1

  const x = (k: number) => padding.left + ((k - minK) / Math.max(maxK - minK, 1)) * plotWidth
  const y = (wcss: number) => padding.top + (1 - wcss / yMax) * plotHeight

  const linePoints = sortedPoints.map((point) => `${x(point.k)},${y(point.wcss)}`).join(' ')
  const selectedPoint = sortedPoints.find((point) => point.k === optimalK)
  const elbowPoint =
    elbowK != null && elbowK !== optimalK
      ? sortedPoints.find((point) => point.k === elbowK)
      : undefined

  return (
    <Panel title={title}>
      <p className="mb-3 text-sm text-slate-500">
        Within-Cluster Sum of Squares untuk setiap k yang diuji. WCSS selalu turun seiring
        bertambahnya k, jadi ini hanya bukti pendukung untuk pemilihan silhouette — bukan
        kriteria pemilihan.
        {elbowPoint && (
          <>
            {' '}
            Titik <span className="font-medium text-amber-700">elbow (k = {elbowPoint.k})</span>{' '}
            tetap ditandai untuk perbandingan, sedangkan{' '}
            <span className="font-medium text-red-700">k = {optimalK}</span> adalah yang benar-benar
            dipakai model.
          </>
        )}
      </p>

      <div className="mx-auto w-full max-w-[480px] overflow-x-auto">
        <svg
          aria-label={`${title}: WCSS per jumlah cluster`}
          className="w-full min-w-[360px]"
          role="img"
          viewBox={`0 0 ${width} ${height}`}
        >
          {Array.from({ length: 5 }, (_, index) => {
            const value = (yMax / 4) * index
            const position = y(value)

            return (
              <g key={index}>
                <line
                  stroke="#e2e8f0"
                  strokeDasharray="4 4"
                  x1={padding.left}
                  x2={width - padding.right}
                  y1={position}
                  y2={position}
                />
                <text
                  fill="#64748b"
                  fontSize="11"
                  textAnchor="end"
                  x={padding.left - 10}
                  y={position + 4}
                >
                  {formatNumber(value, 0)}
                </text>
              </g>
            )
          })}

          <line
            stroke="#94a3b8"
            x1={padding.left}
            x2={padding.left}
            y1={padding.top}
            y2={height - padding.bottom}
          />
          <line
            stroke="#94a3b8"
            x1={padding.left}
            x2={width - padding.right}
            y1={height - padding.bottom}
            y2={height - padding.bottom}
          />

          {sortedPoints.map((point) => (
            <g key={point.k}>
              <line
                stroke="#94a3b8"
                x1={x(point.k)}
                x2={x(point.k)}
                y1={height - padding.bottom}
                y2={height - padding.bottom + 5}
              />
              <text
                fill="#64748b"
                fontSize="11"
                textAnchor="middle"
                x={x(point.k)}
                y={height - padding.bottom + 21}
              >
                {point.k}
              </text>
            </g>
          ))}

          <polyline
            fill="none"
            points={linePoints}
            stroke="#2563eb"
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth="2.5"
          />

          {sortedPoints.map((point) => {
            const isSelected = point.k === optimalK
            const isElbow = elbowPoint?.k === point.k

            return (
              <g key={point.k}>
                <circle
                  cx={x(point.k)}
                  cy={y(point.wcss)}
                  fill={isSelected ? '#dc2626' : isElbow ? '#b45309' : '#2563eb'}
                  r={isSelected || isElbow ? 6 : 4}
                  stroke="white"
                  strokeWidth="1.5"
                >
                  <title>{`k=${point.k}, WCSS=${formatNumber(point.wcss, 4)}`}</title>
                </circle>

                {isSelected && (
                  <text
                    fill="#dc2626"
                    fontSize="11"
                    fontWeight="600"
                    textAnchor="middle"
                    x={x(point.k)}
                    y={y(point.wcss) - 12}
                  >
                    k = {optimalK} (dipakai)
                  </text>
                )}

                {isElbow && (
                  <text
                    fill="#b45309"
                    fontSize="11"
                    fontWeight="600"
                    textAnchor="middle"
                    x={x(point.k)}
                    y={y(point.wcss) - 12}
                  >
                    k = {point.k} (elbow)
                  </text>
                )}
              </g>
            )
          })}

          <text
            fill="#475569"
            fontSize="12"
            textAnchor="middle"
            x={padding.left + plotWidth / 2}
            y={height - 8}
          >
            Jumlah cluster (k)
          </text>
          <text
            fill="#475569"
            fontSize="12"
            textAnchor="middle"
            transform={`translate(18 ${padding.top + plotHeight / 2}) rotate(-90)`}
          >
            WCSS
          </text>
        </svg>
      </div>

      {selectedPoint && (
        <p className="mt-3 text-sm text-slate-600">
          WCSS pada k terpilih:{' '}
          <span className="font-semibold text-slate-900">
            {formatNumber(selectedPoint.wcss, 4)}
          </span>
        </p>
      )}
    </Panel>
  )
}

// ---------------------------------------------------------------------------
// Skewness chart
// ---------------------------------------------------------------------------

/**
 * Why this chart exists and a z-score chart does not:
 * log1p is a *conditional* step, so the reader has to see which features
 * triggered it and whether it actually reduced the skew. z-scoring is affine:
 * it shifts and rescales every distribution into the same shape, so plotting
 * it would show identical curves and prove nothing. Its effect is summarised
 * by the mean/std values in the table instead.
 */
function SkewnessChart({
  rows,
}: {
  rows: { feature: FeaturePreprocessingTrace; models: string[] }[]
}) {
  if (rows.length === 0) return null

  const maxAbs = Math.max(
    0.5,
    ...rows.flatMap(({ feature }) => [
      Math.abs(feature.skewness_before),
      Math.abs(feature.skewness_after),
    ]),
  )

  const width = 480
  const rowHeight = 40
  const labelWidth = 84
  const rightGutter = 44
  const top = 6
  const height = rows.length * rowHeight + top + 16
  const barArea = width - labelWidth - rightGutter
  const zeroX = labelWidth + barArea / 2
  const scale = (barArea / 2) / maxAbs

  return (
    <div className="rounded-md border border-slate-200 p-3">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm font-medium text-slate-700">
          Kemiringan sebelum dan sesudah transformasi
        </p>
        <div className="flex items-center gap-4 text-xs text-slate-500">
          <span className="flex items-center gap-1.5">
            <span className="inline-block size-2.5 rounded-sm bg-amber-500" /> Sebelum
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block size-2.5 rounded-sm bg-blue-600" /> Sesudah
          </span>
        </div>
      </div>

      <div className="mx-auto w-full max-w-[480px] overflow-x-auto">
        <svg
          aria-label="Kemiringan sebelum dan sesudah transformasi, per fitur"
          className="w-full min-w-[320px]"
          role="img"
          viewBox={`0 0 ${width} ${height}`}
        >
          <line
            stroke="#94a3b8"
            x1={zeroX}
            x2={zeroX}
            y1={top}
            y2={height - 20}
          />

          {rows.map(({ feature, models }, index) => {
            const rowY = top + index * rowHeight
            const before = feature.skewness_before
            const after = feature.skewness_after
            const beforeWidth = Math.abs(before) * scale
            const afterWidth = Math.abs(after) * scale
            const beforeX = before >= 0 ? zeroX : zeroX - beforeWidth
            const afterX = after >= 0 ? zeroX : zeroX - afterWidth
            const hint = [
              feature.log1p_applied ? 'log1p diterapkan' : null,
              models.length === 1 ? `hanya ${models[0]}` : null,
            ]
              .filter(Boolean)
              .join(' · ')

            return (
              <g key={feature.feature}>
                <text
                  fill="#334155"
                  fontSize="10"
                  fontWeight="500"
                  textAnchor="end"
                  x={labelWidth - 6}
                  y={rowY + 12}
                >
                  {feature.feature}
                </text>
                {hint && (
                  <text fill="#2563eb" fontSize="8" textAnchor="end" x={labelWidth - 6} y={rowY + 24}>
                    {hint}
                  </text>
                )}

                <rect
                  fill="#f59e0b"
                  height="8"
                  rx="2"
                  width={beforeWidth}
                  x={beforeX}
                  y={rowY + 2}
                />
                <text
                  fill="#92400e"
                  fontSize="9"
                  textAnchor={before >= 0 ? 'start' : 'end'}
                  x={before >= 0 ? beforeX + beforeWidth + 3 : beforeX - 3}
                  y={rowY + 9}
                >
                  {formatNumber(before, 2)}
                </text>

                <rect
                  fill="#2563eb"
                  height="8"
                  rx="2"
                  width={afterWidth}
                  x={afterX}
                  y={rowY + 17}
                />
                <text
                  fill="#1d4ed8"
                  fontSize="9"
                  textAnchor={after >= 0 ? 'start' : 'end'}
                  x={after >= 0 ? afterX + afterWidth + 3 : afterX - 3}
                  y={rowY + 24}
                >
                  {formatNumber(after, 2)}
                </text>
              </g>
            )
          })}

          <text fill="#94a3b8" fontSize="9" textAnchor="middle" x={zeroX} y={height - 6}>
            0
          </text>
        </svg>
      </div>

      <p className="mt-1 text-xs text-slate-500">
        Batang di kiri nol menunjukkan kemiringan negatif. log1p hanya dijalankan jika ambang
        kemiringan terlampaui. Fitur yang dipakai kedua model muncul sekali karena transformasi
        diterapkan per fitur dan sama untuk RFM dan LRFM.
      </p>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Feature distributions
// ---------------------------------------------------------------------------

/**
 * The bars are the observed histogram; the dashed line is a normal density
 * with the same mean and standard deviation, scaled to the bin counts. It is a
 * reference for *how far* the feature is from normal, not a fitted model.
 * Showing only the normal curve would hide the skew we are trying to explain.
 */
function normalPoints(histogram: HistogramSummary): { center: number; count: number; normal: number }[] {
  if (histogram.bin_edges.length !== histogram.counts.length + 1) return []
  if (!histogram.bin_edges.every((edge) => Number.isFinite(edge))) return []
  if (!histogram.counts.every((count) => Number.isFinite(count))) return []
  if (!Number.isFinite(histogram.mean) || !Number.isFinite(histogram.std)) return []

  const points = histogram.counts.map((count, index) => {
    const left = histogram.bin_edges[index]
    const right = histogram.bin_edges[index + 1]
    return {
      center: (left + right) / 2,
      count,
      normal: 0,
      width: right - left,
    }
  })

  if (histogram.std > 0 && histogram.n > 0) {
    for (const point of points) {
      const z = (point.center - histogram.mean) / histogram.std
      const density = Math.exp(-0.5 * z * z) / (histogram.std * Math.sqrt(2 * Math.PI))
      point.normal = density * point.width * histogram.n
    }
  }

  return points.map(({ center, count, normal }) => ({ center, count, normal }))
}

function DistributionChart({
  title,
  subtitle,
  histogram,
}: {
  title: string
  subtitle: string
  histogram: HistogramSummary
}) {
  const points = normalPoints(histogram)

  if (points.length === 0) {
    return <p className="text-xs text-slate-500">Tidak ada nilai berhingga untuk diplot.</p>
  }

  return (
    <div>
      <div className="flex items-baseline justify-between gap-2">
        <p className="text-xs font-medium text-slate-700">{title}</p>
        <p className="text-[11px] text-slate-500">{subtitle}</p>
      </div>
      <div className="mt-1 h-40 w-full">
        <ResponsiveContainer height="100%" width="100%">
          <ComposedChart data={points} margin={{ top: 4, right: 4, bottom: 0, left: -22 }}>
            <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 3" vertical={false} />
            <XAxis
              axisLine={{ stroke: '#cbd5e1' }}
              dataKey="center"
              tick={{ fontSize: 9, fill: '#64748b' }}
              tickFormatter={(value: number) => formatNumber(value, 1)}
              tickLine={false}
            />
            <YAxis
              allowDecimals={false}
              axisLine={false}
              tick={{ fontSize: 9, fill: '#64748b' }}
              tickLine={false}
              width={34}
            />
            <Tooltip
              contentStyle={{ borderRadius: 6, fontSize: 11 }}
              labelFormatter={(value) => `x = ${formatNumber(Number(value), 2)}`}
            />
            <Bar
              dataKey="count"
              fill="#93c5fd"
              name="Pelanggan"
              radius={[2, 2, 0, 0]}
            />
            <Line
              dataKey="normal"
              dot={false}
              name="Referensi normal"
              stroke="#dc2626"
              strokeDasharray="4 3"
              strokeWidth={1.5}
              type="monotone"
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

function FeatureDistributionCard({
  feature,
  models,
}: {
  feature: FeaturePreprocessingTrace
  models: string[]
}) {
  const before = feature.histogram_before
  const after = feature.histogram_after

  if (!before) {
    return (
      <div className="rounded-md border border-slate-200 p-3">
        <h4 className="text-sm font-semibold text-slate-900">{feature.feature}</h4>
        <p className="mt-1 text-xs text-slate-500">
          Hasil tersimpan ini tidak memiliki histogram. Jalankan ulang perbandingan clustering
          untuk memuatnya.
        </p>
      </div>
    )
  }

  return (
    <div className="rounded-md border border-slate-200 p-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h4 className="text-sm font-semibold text-slate-900">
          {feature.feature}
          <span className="ml-2 text-xs font-normal text-slate-400">
            {models.join(' + ')}
          </span>
        </h4>
        <p className="text-xs text-slate-500">
          kemiringan {formatNumber(feature.skewness_before, 2)} → {formatNumber(feature.skewness_after, 2)}
          {feature.log1p_applied ? ' · log1p diterapkan' : ' · log1p tidak diperlukan'}
        </p>
      </div>

      <div className="mt-3 grid gap-3 sm:grid-cols-2">
        <DistributionChart histogram={before} subtitle="nilai mentah" title="Sebelum" />
        {feature.log1p_applied ? (
          after ? (
            <DistributionChart histogram={after} subtitle="nilai log1p" title="Sesudah" />
          ) : (
            <div className="flex items-center rounded-md bg-slate-50 px-3 py-2 text-xs leading-5 text-slate-500">
              log1p diterapkan, tetapi hasil tersimpan ini tidak memiliki histogram setelah
              transformasi. Jalankan ulang perbandingan clustering untuk memuatnya.
            </div>
          )
        ) : (
          <div className="flex items-center rounded-md bg-slate-50 px-3 py-2 text-xs leading-5 text-slate-500">
            log1p tidak diterapkan karena ambang kemiringan tidak terlampaui. Distribusi mentah
            di atas adalah input untuk winsorizing dan z-score.
          </div>
        )}
      </div>
    </div>
  )
}

function FeatureDistributions({
  rows,
}: {
  rows: { feature: FeaturePreprocessingTrace; models: string[] }[]
}) {
  if (rows.length === 0) return null

  return (
    <div className="rounded-md border border-slate-200 p-3">
      <div className="mb-3">
        <p className="text-sm font-medium text-slate-700">Distribusi fitur</p>
        <p className="mt-0.5 max-w-4xl text-xs leading-5 text-slate-500">
          Batang adalah nilai yang diamati. Kurva merah putus-putus adalah distribusi normal
          dengan rata-rata dan simpangan baku yang sama; ini referensi visual, bukan uji
          normalitas. Jarak antara batang dan kurva adalah kemiringan yang menjadi alasan log1p.
        </p>
      </div>
      <div className="grid gap-4 xl:grid-cols-2">
        {rows.map(({ feature, models }) => (
          <FeatureDistributionCard feature={feature} key={feature.feature} models={models} />
        ))}
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Preprocessing narrative
// ---------------------------------------------------------------------------

function TransformationDetail({
  models,
}: {
  models: NonNullable<StageReport['models']>
}) {
  const entries = Object.entries(models)
  if (entries.length === 0) return null

  // RFM and LRFM share Recency, Frequency and Monetary, and the transform runs
  // per feature, so those traces are identical. Rendering one chart per model
  // drew the same evidence twice and implied two different procedures.
  const rows = new Map<string, { feature: FeaturePreprocessingTrace; models: string[] }>()
  for (const [modelName, detail] of entries) {
    for (const feature of detail.features) {
      const row = rows.get(feature.feature)
      if (row) row.models.push(modelName)
      else rows.set(feature.feature, { feature, models: [modelName] })
    }
  }
  const features = [...rows.values()]
  const sampled = entries.filter(([, detail]) => detail.silhouette_sampled)
  const kRange = entries
    .map(([modelName, detail]) => `${modelName} ${detail.k_range.min}–${detail.k_range.max}`)
    .join(' · ')

  return (
    <div className="mt-5 space-y-4">
      <p className="text-xs text-slate-500">
        Diterapkan per fitur, dalam urutan ini: log1p (hanya jika ambang kemiringan terlampaui),
        winsorizing IQR, lalu z-score. Kandidat k — {kRange}.
      </p>

      {sampled.map(([modelName, detail]) => (
        <Notice key={modelName} tone="info">
          Silhouette untuk {modelName} diperkirakan pada sampel bertingkat{' '}
          {formatInt(detail.silhouette_sample_size)} pelanggan.
        </Notice>
      ))}

      <SkewnessChart rows={features} />

      <FeatureDistributions rows={features} />

      <div className="grid gap-4 xl:grid-cols-2">
        <div>
          <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
            1 · Distribusi dan penanganan outlier
          </h4>
          <DataTable
            headers={['Fitur', 'Kemiringan sebelum', 'log1p', 'Kemiringan sesudah', 'Nilai dibatasi']}
            rows={features.map(({ feature }) => [
              feature.feature,
              formatNumber(feature.skewness_before, 2),
              feature.log1p_applied ? 'diterapkan' : 'tidak diperlukan',
              formatNumber(feature.skewness_after, 2),
              feature.iqr_lower == null || feature.iqr_upper == null
                ? '—'
                : `${formatInt(feature.capped_count)} (${formatPercent(feature.capped_percent)})`,
            ])}
          />
        </div>

        <div>
          <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
            2 · Skala sebelum z-score
          </h4>
          <DataTable
            headers={['Fitur', 'Rentang mentah', 'Batas IQR', 'Rata-rata', 'Simpangan baku']}
            rows={features.map(({ feature }) => [
              feature.feature,
              `${formatNumber(feature.raw_min, 2)} – ${formatNumber(feature.raw_max, 2)}`,
              feature.iqr_lower == null || feature.iqr_upper == null
                ? '—'
                : `${formatNumber(feature.iqr_lower, 2)} – ${formatNumber(feature.iqr_upper, 2)}`,
              formatNumber(feature.mean_before_zscore, 2),
              formatNumber(feature.std_before_zscore, 2),
            ])}
          />
        </div>
      </div>

      <p className="text-xs text-slate-500">
        z = (x − rata-rata) / simpangan baku. Nilai rata-rata dan simpangan baku ini yang dipakai
        untuk standardisasi; setelahnya, setiap fitur memiliki rata-rata 0 dan simpangan baku 1.
        Ini diperlukan karena Monetary ribuan kali lebih besar daripada Frequency, dan K-Means
        memakai jarak Euclidean — tanpa skala, Monetary akan menentukan setiap cluster sendiri.
      </p>
    </div>
  )
}

function StageDetail({ stage, index }: { stage: StageReport; index: number }) {
  const hasRows = stage.rows_before != null && stage.rows_after != null
  const removed = hasRows ? (stage.rows_before as number) - (stage.rows_after as number) : null

  return (
    <div className="rounded-md border border-slate-200 bg-slate-50/60 p-4">
      <h3 className="text-sm font-semibold text-slate-900">
        {index + 1} · {stage.title}
      </h3>
      <p className="mt-1 text-sm text-slate-600">{stage.summary}</p>

      {!stage.applied && (
        <div className="mt-3">
          <Notice tone="info">
            Dilaporkan untuk kelengkapan. Tahap ini tidak dijalankan untuk dataset ini.
          </Notice>
        </div>
      )}

      {hasRows && (
        <div className="mt-3 flex flex-wrap gap-x-6 gap-y-1 text-sm text-slate-600">
          <span>
            Baris sebelum: <span className="font-semibold text-slate-900">{formatInt(stage.rows_before)}</span>
          </span>
          <span>
            Baris sesudah: <span className="font-semibold text-slate-900">{formatInt(stage.rows_after)}</span>
          </span>
          {removed != null && (
            <span>
              Dihapus: <span className="font-semibold text-slate-900">{formatInt(removed)}</span>
            </span>
          )}
        </div>
      )}

      {stage.metrics.length > 0 && (
        <dl className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {stage.metrics.map((metric) => (
            <div className="rounded-md border border-slate-200 px-3 py-2" key={metric.label}>
              <dt className="text-xs text-slate-500">{metric.label}</dt>
              <dd className="text-sm font-semibold text-slate-900">
                {typeof metric.value === 'number'
                  ? formatNumber(metric.value, 2)
                  : typeof metric.value === 'boolean'
                    ? metric.value
                      ? 'Ya'
                      : 'Tidak'
                    : (metric.value ?? '—')}
              </dd>
            </div>
          ))}
        </dl>
      )}

      {stage.models && <TransformationDetail models={stage.models} />}
    </div>
  )
}

// ---------------------------------------------------------------------------
// Step 1: preprocessing
// ---------------------------------------------------------------------------

/**
 * The four preparation stages as selectable steps instead of four stacked panels.
 *
 * The order is the standard data-preparation sequence (cleaning → integration →
 * reduction → transformation), because that sequence is what has to be
 * understood before the evaluation numbers mean anything. Selecting a card
 * swaps the evidence in place, so the section does not grow with every stage and
 * "Data transformation" is one click away instead of three panels down.
 */
function PreprocessingSection({
  stages,
  timings,
}: {
  stages: StageReport[]
  timings: [string, number][]
}) {
  const [activeIndex, setActiveIndex] = useState(0)
  const safeIndex = Math.min(activeIndex, Math.max(stages.length - 1, 0))
  const activeStage = stages[safeIndex]

  return (
    <Panel title="Langkah 1 · Prapemrosesan data">
      <SectionIntro>
        Dilaporkan dalam urutan standar penyiapan data, bukan urutan eksekusi. Integrasi tetap
        pada posisi bukunya dan ditandai tidak berlaku karena analisis memakai satu ekspor
        transaksi.
      </SectionIntro>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {stages.map((stage, index) => {
          const isActive = index === safeIndex
          const tone = isActive
            ? 'border-blue-600 bg-blue-50'
            : stage.applied
              ? 'border-slate-200 bg-white hover:border-slate-300'
              : 'border-dashed border-slate-300 bg-slate-50 hover:border-slate-400'

          return (
            <button
              aria-pressed={isActive}
              className={`w-full rounded-lg border p-3 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-offset-2 ${tone}`}
              key={stage.key}
              onClick={() => setActiveIndex(index)}
              type="button"
            >
              <span className="block text-xs font-medium uppercase tracking-wide text-slate-500">
                Langkah {index + 1}
              </span>
              <span
                className={`mt-1 block text-sm font-semibold ${isActive ? 'text-blue-900' : 'text-slate-900'}`}
              >
                {stage.title}
              </span>
              <span className="mt-1 block text-xs text-slate-500">
                {stage.applied
                  ? stage.rows_before != null && stage.rows_after != null
                    ? `${formatInt(stage.rows_before)} → ${formatInt(stage.rows_after)} baris`
                    : 'Diterapkan'
                  : 'Tidak berlaku'}
              </span>
            </button>
          )
        })}
      </div>

      <p className="mt-2 text-xs text-slate-500">
        Pilih langkah untuk melihat buktinya. Langkah yang disorot adalah yang ditampilkan di
        bawah.
      </p>

      <div className="mt-3">
        {activeStage && <StageDetail index={safeIndex} stage={activeStage} />}
      </div>

      {timings.length > 0 && (
        <div className="mt-3">
          <CollapsiblePanel
            description="Waktu nyata per tahap, dalam urutan eksekusi — berbeda dari urutan di atas."
            title="Rincian waktu proses"
          >
            <DataTable
              headers={['Tahap (urutan eksekusi)', 'Waktu']}
              rows={timings.map(([key, value]) => [
                TIMING_LABELS[key] ?? key,
                formatDuration(value),
              ])}
            />
          </CollapsiblePanel>
        </div>
      )}
    </Panel>
  )
}

// ---------------------------------------------------------------------------
// Exploratory data analysis (visual, read-only)
// ---------------------------------------------------------------------------

function ProfileStat({ label, value }: { label: string; value: string }) {
  return (
    <div className="border-l-2 border-slate-200 pl-3">
      <dt className="text-xs font-medium text-slate-500">{label}</dt>
      <dd className="mt-0.5 break-words text-sm font-semibold text-slate-900">{value}</dd>
    </div>
  )
}

const EDA_FEATURE_ORDER = ['Length', 'Recency', 'Frequency', 'Monetary'] as const

type EdaFeatureRow = {
  feature: FeaturePreprocessingTrace
  models: string[]
}

function featureMetaFor(name: string): FeatureMeta | undefined {
  return (
    MODEL_FEATURES.LRFM.find((feature) => feature.name === name) ??
    MODEL_FEATURES.RFM.find((feature) => feature.name === name)
  )
}

function histogramBars(
  histogram: HistogramSummary,
): { left: number; right: number; count: number }[] {
  if (histogram.bin_edges.length !== histogram.counts.length + 1) return []

  return histogram.counts
    .map((count, index) => ({
      left: histogram.bin_edges[index],
      right: histogram.bin_edges[index + 1],
      count,
    }))
    .filter(
      (bar) =>
        Number.isFinite(bar.left) &&
        Number.isFinite(bar.right) &&
        Number.isFinite(bar.count) &&
        bar.right > bar.left,
    )
}

function FeatureHistogram({ feature }: { feature: FeaturePreprocessingTrace }) {
  const histogram = feature.histogram_before
  const bars = histogram ? histogramBars(histogram) : []

  if (!histogram || bars.length === 0) {
    return (
      <div className="flex h-24 items-center rounded-md border border-dashed border-slate-300 bg-slate-50 px-3 text-xs leading-5 text-slate-500">
        Histogram mentah tidak tersedia untuk hasil tersimpan ini. Jalankan ulang perbandingan
        clustering untuk memuatnya.
      </div>
    )
  }

  const width = 280
  const height = 96
  const padding = { top: 10, right: 6, bottom: 18, left: 6 }
  const plotWidth = width - padding.left - padding.right
  const plotHeight = height - padding.top - padding.bottom
  const maxCount = Math.max(...bars.map((bar) => bar.count), 1)
  const minEdge = bars[0].left
  const maxEdge = bars[bars.length - 1].right
  const span = maxEdge - minEdge || 1
  const barWidth = plotWidth / bars.length
  const meanX = padding.left + ((histogram.mean - minEdge) / span) * plotWidth
  const showMean =
    Number.isFinite(histogram.mean) && histogram.mean >= minEdge && histogram.mean <= maxEdge

  return (
    <svg
      aria-label={`Distribusi mentah ${feature.feature}`}
      className="w-full"
      role="img"
      viewBox={`0 0 ${width} ${height}`}
    >
      {bars.map((bar, index) => {
        const barHeight = (bar.count / maxCount) * plotHeight
        const x = padding.left + index * barWidth
        const y = padding.top + plotHeight - barHeight

        return (
          <rect
            fill="#93c5fd"
            height={Math.max(0, barHeight)}
            key={`${bar.left}-${bar.right}`}
            rx="1"
            width={Math.max(1, barWidth - 1)}
            x={x + 0.5}
            y={y}
          >
            <title>
              {`${formatNumber(bar.left, 2)}–${formatNumber(bar.right, 2)}: ${formatInt(
                bar.count,
              )} pelanggan`}
            </title>
          </rect>
        )
      })}

      <line
        stroke="#cbd5e1"
        x1={padding.left}
        x2={width - padding.right}
        y1={padding.top + plotHeight}
        y2={padding.top + plotHeight}
      />

      {showMean && (
        <>
          <line
            stroke="#dc2626"
            strokeDasharray="3 2"
            strokeWidth="1.5"
            x1={meanX}
            x2={meanX}
            y1={padding.top}
            y2={padding.top + plotHeight}
          />
          <text
            fill="#b91c1c"
            fontSize="9"
            textAnchor="middle"
            x={Math.min(width - padding.right, Math.max(padding.left, meanX))}
            y={padding.top - 2}
          >
            μ
          </text>
        </>
      )}

      <text fill="#64748b" fontSize="9" x={padding.left} y={height - 5}>
        {formatNumber(minEdge, 1)}
      </text>
      <text
        fill="#64748b"
        fontSize="9"
        textAnchor="end"
        x={width - padding.right}
        y={height - 5}
      >
        {formatNumber(maxEdge, 1)}
      </text>
    </svg>
  )
}

function EdaFeatureCard({ feature, models }: EdaFeatureRow) {
  const meta = featureMetaFor(feature.feature)

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h4 className="text-sm font-semibold text-slate-900">{feature.feature}</h4>
          <p className="text-xs text-slate-500">
            {meta?.unit ?? 'nilai mentah'} · {models.join(' + ')}
            {feature.histogram_before ? ` · n = ${formatInt(feature.histogram_before.n)}` : ''}
          </p>
        </div>
        <div className="flex flex-wrap gap-1">
          <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
            kemiringan {formatNumber(feature.skewness_before, 2)}
          </span>
          <span
            className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
              feature.log1p_applied
                ? 'bg-blue-50 text-blue-700'
                : 'bg-slate-100 text-slate-600'
            }`}
          >
            {feature.log1p_applied ? 'log1p diterapkan' : 'log1p tidak diperlukan'}
          </span>
        </div>
      </div>

      <div className="mt-3">
        <FeatureHistogram feature={feature} />
      </div>

      <dl className="mt-2 grid grid-cols-3 gap-2 text-xs">
        <div>
          <dt className="text-slate-500">Min</dt>
          <dd className="font-mono font-medium text-slate-900">
            {formatNumber(feature.raw_min, 2)}
          </dd>
        </div>
        <div>
          <dt className="text-slate-500">Rata-rata</dt>
          <dd className="font-mono font-medium text-slate-900">
            {formatNumber(feature.raw_mean, 2)}
          </dd>
        </div>
        <div>
          <dt className="text-slate-500">Maks</dt>
          <dd className="font-mono font-medium text-slate-900">
            {formatNumber(feature.raw_max, 2)}
          </dd>
        </div>
      </dl>
    </div>
  )
}

function correlationColor(value: number | null): { backgroundColor: string; color: string } {
  if (value == null || !Number.isFinite(value)) {
    return { backgroundColor: '#f8fafc', color: '#94a3b8' }
  }

  const magnitude = Math.min(1, Math.abs(value))
  if (magnitude < 0.02) {
    return { backgroundColor: '#f1f5f9', color: '#475569' }
  }

  if (value > 0) {
    return {
      backgroundColor: `hsl(221 80% ${92 - 50 * magnitude}%)`,
      color: magnitude >= 0.65 ? '#ffffff' : '#0f172a',
    }
  }

  return {
    backgroundColor: `hsl(32 85% ${92 - 45 * magnitude}%)`,
    color: magnitude >= 0.65 ? '#ffffff' : '#0f172a',
  }
}

function CorrelationHeatmap({
  model,
  correlation,
}: {
  model: 'RFM' | 'LRFM'
  correlation?: FeatureCorrelation | null
}) {
  const features = correlation?.features ?? []
  const matrix = correlation?.matrix ?? []
  const valid =
    features.length > 0 &&
    matrix.length === features.length &&
    matrix.every((row) => row.length === features.length)

  if (!valid) {
    return (
      <div className="rounded-md border border-dashed border-slate-300 bg-slate-50 px-3 py-4 text-sm text-slate-500">
        Korelasi {model} tidak tersedia untuk hasil ini. Jalankan ulang perbandingan untuk
        menghitungnya.
      </div>
    )
  }

  return (
    <div>
      <div className="flex items-baseline justify-between gap-2">
        <h4 className="text-sm font-semibold text-slate-900">Korelasi {model}</h4>
        <span className="text-xs text-slate-500">Pearson r · nilai mentah</span>
      </div>

      <div className="mt-2 overflow-x-auto">
        <table className="border-separate border-spacing-1">
          <thead>
            <tr>
              <th className="px-1" />
              {features.map((feature) => (
                <th
                  className="px-1 text-center text-xs font-medium text-slate-500"
                  key={feature}
                  scope="col"
                >
                  {feature}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {features.map((rowFeature, rowIndex) => (
              <tr key={rowFeature}>
                <th
                  className="sticky left-0 z-10 bg-white px-2 text-left text-xs font-medium text-slate-600"
                  scope="row"
                >
                  {rowFeature}
                </th>
                {features.map((columnFeature, columnIndex) => {
                  const value = matrix[rowIndex]?.[columnIndex] ?? null
                  const tone = correlationColor(value)

                  return (
                    <td key={`${rowFeature}-${columnFeature}`}>
                      <div
                        className="flex size-12 items-center justify-center rounded text-sm font-medium tabular-nums"
                        style={tone}
                        title={
                          value == null
                            ? 'Tidak terdefinisi: setidaknya salah satu dari dua fitur bernilai konstan.'
                            : `Pearson r = ${formatCorrelation(value)}`
                        }
                      >
                        {formatCorrelation(value)}
                      </div>
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-slate-500">
        <span className="font-medium text-slate-700">r</span>
        <span>−1</span>
        <span
          className="h-2.5 w-32 rounded-full"
          style={{
            background:
              'linear-gradient(to right, hsl(32 85% 47%), hsl(32 85% 92%), hsl(221 80% 92%), hsl(221 80% 42%))',
          }}
        />
        <span>+1</span>
        <span>· biru = positif, kuning = negatif, — = tidak terdefinisi</span>
      </div>
    </div>
  )
}

function DataProfilePanel({ result }: { result: ClusteringResult }) {
  const { cleaning_report: cleaning, preprocessing } = result
  const dateRange = preprocessing.date_range
  const dateLabel =
    dateRange?.min && dateRange?.max
      ? dateRange.min === dateRange.max
        ? dateRange.min
        : `${dateRange.min} → ${dateRange.max}`
      : '—'
  const spanLabel =
    dateRange?.span_days != null ? `${formatInt(dateRange.span_days)} hari` : '—'
  const keptPercent =
    cleaning.total_rows > 0 ? Math.min(100, (100 * cleaning.kept_rows) / cleaning.total_rows) : 0

  const removed: string[] = []
  if (cleaning.missing_required > 0) {
    removed.push(`hilang ${formatInt(cleaning.missing_required)}`)
  }
  if (cleaning.invalid_date > 0) {
    removed.push(`tanggal tidak valid ${formatInt(cleaning.invalid_date)}`)
  }
  if (cleaning.non_numeric > 0) {
    removed.push(`non-numerik ${formatInt(cleaning.non_numeric)}`)
  }
  if (cleaning.non_positive > 0) {
    removed.push(`non-positif ${formatInt(cleaning.non_positive)}`)
  }
  if (cleaning.duplicates > 0) {
    removed.push(`duplikat ${formatInt(cleaning.duplicates)}`)
  }

  const rows = new Map<string, EdaFeatureRow>()
  for (const [model, detail] of [
    ['RFM', result.rfm_details],
    ['LRFM', result.lrfm_details],
  ] as const) {
    for (const feature of detail.preprocessing_trace.features) {
      const row = rows.get(feature.feature)
      if (row) row.models.push(model)
      else rows.set(feature.feature, { feature, models: [model] })
    }
  }

  const orderedFeatures = EDA_FEATURE_ORDER.map((name) => rows.get(name)).filter(
    (row): row is EdaFeatureRow => Boolean(row),
  )

  const missingProfileFields =
    dateRange?.min == null ||
    dateRange?.max == null ||
    !result.rfm_details.feature_correlation ||
    !result.lrfm_details.feature_correlation

  return (
    <CollapsiblePanel
      defaultOpen
      description="Ringkasan visual fitur pelanggan mentah dan hubungannya. Dihitung sekali dari tabel bersih yang sama yang menjadi input K-Means; panel ini tidak membaca ulang file atau mengubah clustering."
      title="Analisis data eksploratif"
    >
      <dl className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        <ProfileStat label="Transaksi dalam file" value={formatInt(cleaning.total_rows)} />
        <ProfileStat label="Baris valid" value={formatInt(cleaning.kept_rows)} />
        <ProfileStat
          label="Transaksi unik"
          value={formatInt(preprocessing.unique_transaction_count)}
        />
        <ProfileStat label="Pelanggan" value={formatInt(preprocessing.customer_count)} />
        <ProfileStat label="Rentang tanggal" value={dateLabel} />
        <ProfileStat label="Rentang waktu" value={spanLabel} />
      </dl>

      <div>
        <div className="flex items-center justify-between text-xs text-slate-500">
          <span>Baris yang dipertahankan setelah pembersihan</span>
          <span>
            {formatInt(cleaning.kept_rows)} / {formatInt(cleaning.total_rows)} ·{' '}
            {formatPercent(keptPercent)}
          </span>
        </div>
        <div className="mt-1 h-2 overflow-hidden rounded-full bg-slate-100">
          <div
            className="h-full rounded-full bg-blue-600"
            style={{
              width: `${cleaning.total_rows > 0 ? Math.max(0.5, keptPercent) : 0}%`,
            }}
          />
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2 text-xs">
        {removed.length > 0 ? (
          <>
            <span className="font-medium text-slate-600">Dihapus sebelum reduksi:</span>
            {removed.map((item) => (
              <span
                className="rounded-full bg-amber-50 px-2 py-0.5 font-medium text-amber-800"
                key={item}
              >
                {item}
              </span>
            ))}
          </>
        ) : (
          <span className="text-slate-500">Tidak ada baris yang dihapus sebelum reduksi.</span>
        )}
      </div>

      {missingProfileFields && (
        <p className="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-800">
          Hasil tersimpan ini dibuat sebelum kolom EDA ditambahkan. Jalankan ulang perbandingan
          clustering untuk mengisi rentang tanggal dan korelasi.
        </p>
      )}

      <div>
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-900">Distribusi fitur mentah</h3>
          <span className="text-xs text-slate-500">sebelum log1p / IQR / z-score</span>
        </div>
        <p className="mt-1 max-w-4xl text-sm leading-6 text-slate-600">
          Batang adalah nilai pelanggan yang diamati; garis merah putus-putus adalah rata-rata.
          Kemiringan ditampilkan di setiap kartu karena itulah alasan log1p mungkin diterapkan
          nanti. Ini adalah nilai mentah yang masuk ke tahap transformasi, bukan nilai terskala
          yang dilihat K-Means.
        </p>

        <div className="mt-3 grid gap-4 lg:grid-cols-2">
          {orderedFeatures.map((row) => (
            <EdaFeatureCard feature={row.feature} key={row.feature.feature} models={row.models} />
          ))}
        </div>
      </div>

      <div>
        <h3 className="text-sm font-semibold text-slate-900">Heatmap korelasi</h3>
        <p className="mt-1 max-w-4xl text-sm leading-6 text-slate-600">
          Pearson r pada nilai fitur mentah yang sama. Positif berarti kedua fitur bergerak
          searah; negatif berarti berlawanan arah. Fitur konstan membuat korelasinya tidak
          terdefinisi dan sel menampilkan “—”. Korelasi bersifat diagnostik: tidak menghapus fitur
          atau mengubah input clustering.
        </p>

        <div className="mt-3 grid gap-5 lg:grid-cols-2">
          <CorrelationHeatmap correlation={result.rfm_details.feature_correlation} model="RFM" />
          <CorrelationHeatmap correlation={result.lrfm_details.feature_correlation} model="LRFM" />
        </div>
      </div>

      <div className="rounded-md border border-blue-200 bg-blue-50 px-4 py-3 text-sm leading-6 text-blue-900">
        <p className="font-semibold">Yang perlu diperhatikan</p>
        <p className="mt-1">
          Kemiringan yang kuat menjelaskan mengapa suatu fitur mungkin memerlukan log1p. Korelasi
          yang kuat berarti dua fitur membawa informasi yang tumpang tindih; K-Means tetap memakai
          keduanya, jadi heatmap adalah bukti, bukan langkah pemilihan fitur. Rentang tanggal
          menjadi acuan Recency, sehingga rentang yang pendek membuat Recency kurang bermakna.
        </p>
      </div>

      <p className="text-xs text-slate-500">
        Angka-angka ini dihitung sekali di backend dari matriks <code>X_raw</code> yang sama yang
        dipakai tahap clustering. Panel ini hanya-baca; panel ini tidak membuat pipeline EDA kedua
        yang bisa menyimpang dari input clustering.
      </p>
    </CollapsiblePanel>
  )
}

// ---------------------------------------------------------------------------
// Step 3: evaluation
// ---------------------------------------------------------------------------

/**
 * The output of steps 1 and 2, deliberately placed after them.
 *
 * A silhouette value is not interpretable in isolation: it only means something
 * once the reader has seen what cleaning removed, how the features were scaled
 * and which k range was searched.
 */
function EvaluationPanel({
  result,
  customerCount,
}: {
  result: ClusteringResult
  customerCount: number | null | undefined
}) {
  return (
    <Panel title="Langkah 3 · Evaluasi">
      <SectionIntro>
        Hasil dari dua langkah di atas: model fitur mana yang menang, k dengan silhouette
        terbaik, nilai silhouette tersebut, dan berapa pelanggan yang dikelompokkan.
      </SectionIntro>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Metric label="Model fitur terpilih" value={result.winning_model} />
        <Metric label="Jumlah cluster optimal (k)" value={result.winning_k} />
        <Metric
          label="Skor silhouette"
          value={formatNumber(result.winning_silhouette_score, 4)}
        />
        <Metric label="Pelanggan yang dikelompokkan" value={formatInt(customerCount)} />
      </div>

      {result.winning_silhouette_score < 0.25 ? (
        <div className="mt-3">
          <Notice tone="warning">
            Skor silhouette di bawah 0,25 berarti cluster saling tumpang tindih secara
            substansial. Perlakukan segmen sebagai titik awal, bukan segmen pasar yang bersih.
          </Notice>
        </div>
      ) : (
        <p className="mt-3 text-sm text-slate-500">
          Pada skala −1 sampai 1, silhouette positif berarti pelanggan lebih dekat ke segmennya
          sendiri daripada ke segmen lain terdekat; nilai mendekati 1 menunjukkan segmen yang
          terpisah dengan baik.
        </p>
      )}
    </Panel>
  )
}

// ---------------------------------------------------------------------------
// Model selection rationale
// ---------------------------------------------------------------------------

/**
 * Step 2 of the narrative: k and the winning feature set.
 *
 * Kept visible rather than collapsed, because the evaluation and the segment
 * dashboard below are unreadable without knowing which model produced them and
 * why the other model lost.
 */
function ModelSelectionPanel({ result }: { result: ClusteringResult }) {
  const rows = (['RFM', 'LRFM'] as const).map((model) => {
    const details = model === 'RFM' ? result.rfm_details : result.lrfm_details
    return [
      model,
      String(details.optimal_k),
      formatNumber(details.silhouette_score, 4),
      details.silhouette_sampled
        ? `sampel ${formatInt(details.silhouette_sample_size)}`
        : 'data penuh',
      formatNumber(details.wcss, 2),
      result.winning_model === model ? 'Terpilih' : '—',
    ]
  })

  return (
    <Panel title="Langkah 2 · Pemilihan model">
      <div className="space-y-2 text-sm text-slate-600">
        <p>
          <span className="font-semibold text-slate-900">Silhouette memilih keduanya.</span> Metrik
          ini membandingkan jarak setiap pelanggan ke cluster-nya sendiri dengan jarak ke cluster
          lain terdekat, pada skala −1 sampai 1, sehingga dapat dibandingkan antar-k dan antar-kedua
          set fitur. Setiap k dari {result.rfm_details.k_range.min} sampai{' '}
          {result.rfm_details.k_range.max} dilatih dengan 10 inisialisasi dan seed tetap; silhouette
          tertinggi yang menang.
        </p>
        <p>
          <span className="font-semibold text-slate-900">WCSS hanya bukti pendukung.</span> Nilainya
          selalu turun seiring bertambahnya k, dan ia menjumlahkan jarak kuadrat di ruang fitur —
          LRFM memiliki empat dimensi sedangkan RFM tiga — sehingga WCSS tidak dapat memilih k dan
          kedua baris tidak sebanding. Kurva elbow ada di panel bukti tepat di bawah.
        </p>
      </div>

      <div className="mt-3">
        <DataTable
          headers={[
            'Model',
            'k optimal',
            'Silhouette',
            'Dasar silhouette',
            'WCSS (tidak sebanding)',
            'Hasil',
          ]}
          rows={rows}
        />
      </div>

      <p className="mt-3 text-xs text-slate-500">
        Terpilih: <span className="font-semibold text-slate-700">{result.winning_model}</span>.
        Jika seri persis, RFM yang dipilih karena dimensi Length tambahan tidak menambah pemisahan.
        Langkah 3 dan langkah 4 hanya menjelaskan model ini.
      </p>
    </Panel>
  )
}

// ---------------------------------------------------------------------------
// Cluster profiles
// ---------------------------------------------------------------------------

function ClusterProfiles({
  model,
  details,
  isWinner,
}: {
  model: 'RFM' | 'LRFM'
  details: FeatureSetDetail
  isWinner: boolean
}) {
  const centroids = details.centroids_raw ?? []
  const features = MODEL_FEATURES[model]

  if (centroids.length === 0) {
    return (
      <Panel title={`Profil cluster ${model}`}>
        <p className="text-sm text-slate-500">Data centroid tidak ada dalam respons ini.</p>
      </Panel>
    )
  }

  const sizes =
    details.cluster_sizes?.length === centroids.length
      ? details.cluster_sizes
      : countLabels(details.labels ?? [], centroids.length)
  const total = sizes.reduce((sum, size) => sum + size, 0) || 1
  const readings = clusterReadings(centroids, features)

  return (
    <Panel title={`Profil cluster ${model}${isWinner ? ' (model terpilih)' : ''}`}>
      <SectionIntro>
        Centroid adalah rata-rata cluster pada skala fitur asli, bukan skala terstandarisasi yang
        dipakai K-Means. Label kualitatif memeringkatkan cluster satu terhadap yang lain dalam
        proses ini (terbaik / tengah / terburuk sepertiga per fitur), sehingga menggambarkan posisi
        relatif, bukan ambang absolut.
      </SectionIntro>

      <DataTable
        headers={[
          'Cluster',
          'Pelanggan',
          'Proporsi',
          ...features.map((meta) => `${meta.name} (${meta.unit})`),
          'Interpretasi',
        ]}
        rows={centroids.map((centroid, clusterIndex) => [
          `Cluster ${clusterIndex + 1}`,
          formatInt(sizes[clusterIndex]),
          formatPercent((100 * sizes[clusterIndex]) / total),
          ...features.map((_, featureIndex) => formatNumber(centroid[featureIndex], 2)),
          readings[clusterIndex],
        ])}
      />
    </Panel>
  )
}

// ---------------------------------------------------------------------------
// Feature dictionary and sample
// ---------------------------------------------------------------------------

function FeatureDictionary({ referenceDate }: { referenceDate: string | null }) {
  const ordered: { meta: FeatureMeta; models: string[] }[] = []
  for (const [model, metas] of Object.entries(MODEL_FEATURES)) {
    for (const meta of metas) {
      const existing = ordered.find((entry) => entry.meta.name === meta.name)
      if (existing) existing.models.push(model)
      else ordered.push({ meta, models: [model] })
    }
  }

  return (
    <Panel title="Definisi fitur">
      <SectionIntro>
        Ini adalah satu-satunya input K-Means. Setiap nilai dihitung per pelanggan setelah
        pembersihan.
        {referenceDate
          ? ` Recency diukur terhadap ${referenceDate}, tanggal transaksi terbaru dalam dataset.`
          : ' Recency diukur terhadap tanggal transaksi terbaru dalam dataset.'}
      </SectionIntro>

      <DataTable
        headers={['Fitur', 'Formula', 'Satuan', 'Arah', 'Digunakan oleh']}
        rows={ordered.map(({ meta, models }) => [
          meta.name,
          meta.definition,
          meta.unit,
          meta.lowerIsBetter ? 'semakin kecil semakin baik' : 'semakin besar semakin baik',
          models.join(' + '),
        ])}
      />

      <p className="mt-3 text-xs text-slate-500">
        Vektor hanyalah fitur-fitur ini dalam urutan tetap: RFM = [Recency, Frequency, Monetary],
        LRFM = [Length, Recency, Frequency, Monetary]. K-Means melihatnya hanya setelah tahap
        transformasi.
      </p>
    </Panel>
  )
}

function FeatureSample({ result }: { result: ClusteringResult }) {
  const preview = result.preprocessing?.feature_preview ?? []
  if (preview.length === 0) return null

  return (
    <Panel title="Sampel fitur (mentah, sebelum transformasi)">
      <SectionIntro>
        Pertama {preview.length} pelanggan dalam urutan agregasi, ditampilkan agar angkanya lebih
        konkret. Ini adalah nilai sebelum transformasi dalam satuan asli.
      </SectionIntro>
      <DataTable
        headers={[
          'Pelanggan',
          'Recency (hari)',
          'Frequency (transaksi)',
          'Monetary (jumlah)',
          'Length (hari)',
          'Vektor RFM',
          'Vektor LRFM',
        ]}
        rows={preview.map((sample) => [
          sample.customer_id ?? '—',
          formatNumber(sample.rfm[0], 0),
          formatNumber(sample.rfm[1], 0),
          formatNumber(sample.rfm[2], 2),
          formatNumber(sample.lrfm[0], 0),
          `[${sample.rfm.map((value) => formatNumber(value, 2)).join(', ')}]`,
          `[${sample.lrfm.map((value) => formatNumber(value, 2)).join(', ')}]`,
        ])}
      />
    </Panel>
  )
}

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

type PageStatus = 'checking' | 'ready' | 'error'

/**
 * Everything that depends on one session id lives here and is remounted
 * (`key={sessionId}`) whenever the dataset changes. That is what resets the
 * loading state: doing it with a synchronous setState inside the effect
 * triggers a second render pass and is flagged by react-hooks for good
 * reason.
 */
function SessionWorkspace({
  sessionId,
  onExpired,
  onValidSession,
}: {
  sessionId: string
  onExpired: () => void
  onValidSession: () => void
}) {
  const [session, setSession] = useState<SessionInfo | null>(null)
  const [result, setResult] = useState<ClusteringResult | null>(null)
  const [status, setStatus] = useState<PageStatus>('checking')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  // Validate the session before asking for a result. This is the difference
  // between "no result cached yet" and "your session is gone".
  useEffect(() => {
    let cancelled = false

    void (async () => {
      try {
        const info = await fetchSessionInfo(sessionId)
        if (cancelled) return

        setSession(info)
        onValidSession()
        setStatus('ready')

        if (!info.stages.clustering) return

        try {
          const cached = await apiRequest<ClusteringResult>(
            `/api/clustering/result?session_id=${encodeURIComponent(sessionId)}`,
          )
          if (!cancelled) setResult(cached)
        } catch (loadError: unknown) {
          if (cancelled) return
          const uiError = toUiError(loadError)

          // The session was valid a moment ago but the result is not there
          // (evicted between the two calls). Keep the page usable.
          if (uiError.code === 'result_not_ready') return

          if (isSessionExpired(uiError)) {
            onExpired()
            return
          }

          setError(uiError.message)
        }
      } catch (checkError: unknown) {
        if (cancelled) return
        const uiError = toUiError(checkError)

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

  const runClustering = useCallback(async () => {
    if (busy || status !== 'ready') return

    setBusy(true)
    setError('')
    setResult(null)
    updatePipelineStep('clustering', 'active')
    const release = beginTask('Menjalankan perbandingan clustering…')

    try {
      const data = await apiRequest<ClusteringResult>(
        `/api/clustering/compare?session_id=${encodeURIComponent(sessionId)}`,
        { method: 'POST' },
      )

      // Ignore a result if the user switched datasets while it ran.
      if (getCurrentSessionId() !== sessionId) return

      setResult(data)
      updatePipelineStep('clustering', 'done')
    } catch (runError: unknown) {
      if (getCurrentSessionId() !== sessionId) return

      const uiError = toUiError(runError)
      updatePipelineStep('clustering', 'error')

      if (isSessionExpired(uiError)) {
        onExpired()
        return
      }

      setError(uiError.message)
    } finally {
      release()
      setBusy(false)
    }
  }, [sessionId, busy, status, onExpired])

  const preprocessing = result?.preprocessing
  const stages = preprocessing?.stages ?? []
  const timings = Object.entries(preprocessing?.timings ?? {})
  const referenceDate = preprocessing?.reference_date ?? null

  return (
    <>
      {status === 'checking' && (
        <p className="flex items-center gap-2 text-sm text-slate-600">
          <LoaderCircle aria-hidden="true" className="size-4 animate-spin" />
          Memvalidasi sesi dan memuat hasil tersimpan…
        </p>
      )}

      {error && <ErrorNotice message={error} />}

      {status === 'ready' && session && (
        <div className="space-y-5">
          <FeatureDictionary referenceDate={referenceDate} />

          <Panel title="Jalankan perbandingan">
            <p className="text-sm text-slate-600">
              Dataset:{' '}
              <span className="font-medium text-slate-900">
                {session.upload?.filename || 'file tanpa nama'}
              </span>
              {session.upload ? ` · ${formatInt(session.upload.n_rows)} baris` : ''} · sesi berlaku
              selama {Math.max(1, Math.round(session.expires_in_seconds / 60))} menit lagi tanpa
              aktivitas.
            </p>
            <p className="mt-2 text-sm text-slate-500">
              Proses ini menjalankan pembersihan, reduksi, transformasi, dan pencarian
              elbow/silhouette untuk kedua set fitur. File besar memerlukan waktu; hasilnya
              disimpan, jadi mengunjungi halaman ini lagi tidak menjalankannya ulang.
            </p>

            <div className="mt-4 flex flex-wrap items-center gap-3">
              <button
                className="inline-flex items-center gap-2 rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800 disabled:cursor-not-allowed disabled:opacity-50"
                disabled={busy}
                onClick={runClustering}
                type="button"
              >
                {busy && <LoaderCircle aria-hidden="true" className="size-4 animate-spin" />}
                {busy
                  ? 'Menjalankan pipeline…'
                  : result
                    ? 'Jalankan ulang perbandingan clustering'
                    : 'Jalankan perbandingan clustering'}
              </button>
              {session.stages.clustering && !result && !busy && (
                <span className="text-xs text-slate-500">
                  Hasil tersimpan ada tetapi tidak dapat dimuat.
                </span>
              )}
            </div>
          </Panel>
        </div>
      )}

      {result && (
        <div className="mt-5 space-y-5">
          <PreprocessingSection stages={stages} timings={timings} />

          <DataProfilePanel result={result} />

          <ModelSelectionPanel result={result} />

          <CollapsiblePanel
            description="WCSS untuk setiap k yang diuji. Hanya bukti pendukung — silhouette yang menentukan pemilihan."
            title="Bukti langkah 2 · Kurva elbow (WCSS)"
          >
            <div className="grid gap-5 xl:grid-cols-2">
              <ElbowChart
                elbowK={result.rfm_details.elbow_k}
                optimalK={result.rfm_details.optimal_k}
                points={result.rfm_details.elbow_curve ?? []}
                title="RFM — Metode elbow"
              />
              <ElbowChart
                elbowK={result.lrfm_details.elbow_k}
                optimalK={result.lrfm_details.optimal_k}
                points={result.lrfm_details.elbow_curve ?? []}
                title="LRFM — Metode elbow"
              />
            </div>
          </CollapsiblePanel>

          <EvaluationPanel customerCount={preprocessing?.customer_count} result={result} />

          <SegmentDashboard
            details={result.winning_model === 'LRFM' ? result.lrfm_details : result.rfm_details}
            model={result.winning_model === 'LRFM' ? 'LRFM' : 'RFM'}
            referenceDate={referenceDate}
          />

          <CollapsiblePanel
            description="Tabel centroid dalam satuan asli dan sampel nilai fitur per pelanggan."
            title="Detail teknis"
          >
            <ClusterProfiles
              details={result.winning_model === 'LRFM' ? result.lrfm_details : result.rfm_details}
              isWinner
              model={result.winning_model === 'LRFM' ? 'LRFM' : 'RFM'}
            />
            <FeatureSample result={result} />
          </CollapsiblePanel>

          <div className="flex flex-wrap gap-3">
            <Link
              className="inline-flex rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800"
              to="/fahp"
            >
              Lanjut ke FAHP
            </Link>
          </div>
        </div>
      )}
    </>
  )
}

export default function ClusteringPage() {
  const [sessionId, setSessionId] = useState<string | null>(() => getCurrentSessionId())
  const [expired, setExpired] = useState(false)

  // Track the active dataset across tabs, uploads and session clearing.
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
    // Drop the dead id so no later call in the app can reuse it.
    clearSessionId()
  }, [])

  const handleValidSession = useCallback(() => setExpired(false), [])

  return (
    <>
      <PageHeading
        title="Clustering"
        description="Bersihkan, reduksi, dan transformasikan transaksi, bandingkan RFM dengan LRFM memakai K-Means++, lalu baca segmen yang dihasilkan."
      />

      {sessionId ? (
        <SessionWorkspace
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
            Tidak ada dataset di browser ini. Unggah file transaksi terlebih dahulu; clustering
            bekerja pada data mentah yang disimpan bersama sesi, bukan pada data yang ada di
            halaman.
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
