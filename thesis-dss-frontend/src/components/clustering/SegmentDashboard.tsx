import { useMemo, useRef, useState } from 'react'
import type {
  KeyboardEvent as ReactKeyboardEvent,
  PointerEvent as ReactPointerEvent,
} from 'react'
import type { FeatureSetDetail } from '@/lib/api'
import { Panel } from '@/components/common/WorkflowUI'
import {
  MODEL_FEATURES,
  clusterReadings,
  countLabels,
  favourabilityScores,
  formatInt,
  formatNumber,
  formatPercent,
  type FeatureMeta,
} from '@/lib/segments'

/**
 * Business-facing view of the clustering output.
 *
 * Scope note: this is DESCRIPTIVE only. It describes the segments the model
 * produced (size, position, evidence). It deliberately makes no
 * recommendation -- segment ranking and the resulting decision belong to the
 * FAHP/VIKOR steps, which consume these centroids as criteria values. Writing
 * "suggested actions" here would pre-empt, and potentially contradict, the
 * MCDM result.
 *
 * The API exposes cluster centroids and sizes, not per-customer feature rows,
 * so this is a SEGMENT-level dashboard by design.
 */

// Heat tone classes using semantic colors that work in both light/dark mode
const HEAT_TONES = [
  { min: 1.2, className: 'bg-primary text-primary-foreground' },
  { min: 0.4, className: 'bg-primary/20 text-primary-text' },
  { min: -0.4, className: 'bg-muted text-muted-foreground' },
  { min: -1.2, className: 'bg-destructive/20 text-destructive' },
  { min: -Infinity, className: 'bg-destructive text-destructive-foreground' },
] as const

function heatTone(score: number): string {
  return HEAT_TONES.find((tone) => score >= tone.min)?.className ?? 'bg-muted'
}

function MiniMetric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-border bg-card p-3">
      <p className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground">{label}</p>
      <p className="mt-1 text-lg font-semibold text-card-foreground">{value}</p>
    </div>
  )
}

function SegmentSizes({ sizes }: { sizes: number[] }) {
  const total = sizes.reduce((sum, size) => sum + size, 0) || 1
  const largest = Math.max(...sizes)
  const smallest = Math.min(...sizes)

  return (
    <Panel title="Proporsi ukuran klaster">
      <p className="mb-4 text-sm text-muted-foreground">
        Proporsi pelanggan yang dikelompokkan per segmen. Nomor segmen sama dengan tabel profil
        di bawah.
      </p>
      <ul className="space-y-3">
        {sizes.map((size, index) => (
          <li key={index}>
            <div className="flex flex-wrap items-baseline justify-between gap-2 text-sm">
              <span className="font-medium text-card-foreground">Cluster {index + 1}</span>
              <span className="text-muted-foreground">
                {formatInt(size)} pelanggan · {formatPercent((100 * size) / total)}
              </span>
            </div>
            <div className="mt-1 h-2.5 w-full overflow-hidden rounded-full bg-muted">
              <div
                className="h-2.5 rounded-full bg-primary"
                style={{ width: `${Math.max(1, (100 * size) / total)}%` }}
              />
            </div>
          </li>
        ))}
      </ul>
      <p className="mt-4 text-xs text-muted-foreground">
        Segmen terbesar: {formatInt(largest)} pelanggan ({formatPercent((100 * largest) / total)})
        · segmen terkecil: {formatInt(smallest)} pelanggan (
        {formatPercent((100 * smallest) / total)}).
      </p>
    </Panel>
  )
}

type MatrixAxis = 'x' | 'y' | 'z'
type AxisSelection = Record<MatrixAxis, number>

const CLUSTER_COLORS = [
  'var(--chart-1)',
  'var(--chart-2)',
  'var(--chart-3)',
  'var(--chart-4)',
  'var(--chart-5)',
  'var(--chart-6)',
  'var(--chart-7)',
  'var(--chart-8)',
  'var(--chart-9)',
  'var(--chart-10)',
] as const

const AXIS_COLORS: Record<MatrixAxis, string> = {
  x: 'var(--chart-1)',
  y: 'var(--chart-3)',
  z: 'var(--chart-4)',
}

function featureIndex(features: readonly FeatureMeta[], name: string, fallback: number): number {
  const index = features.findIndex((feature) => feature.name === name)
  return index >= 0 ? index : fallback
}

function defaultAxes(model: 'RFM' | 'LRFM', features: readonly FeatureMeta[]): AxisSelection {
  if (model === 'LRFM') {
    return {
      x: featureIndex(features, 'Recency', 1),
      y: featureIndex(features, 'Frequency', 2),
      z: featureIndex(features, 'Monetary', 3),
    }
  }

  return {
    x: featureIndex(features, 'Recency', 0),
    y: featureIndex(features, 'Frequency', 1),
    z: featureIndex(features, 'Monetary', 2),
  }
}

function axisDomain(values: number[]): { min: number; max: number; lo: number; hi: number } {
  const min = Math.min(...values)
  const max = Math.max(...values)

  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    return { min: 0, max: 0, lo: -1, hi: 1 }
  }

  if (min === max) {
    const delta = Math.max(Math.abs(min) * 0.1, 1)
    return { min, max, lo: min - delta, hi: max + delta }
  }

  const delta = (max - min) * 0.08
  return { min, max, lo: min - delta, hi: max + delta }
}

function normalizeAxis(value: number, lo: number, hi: number): number {
  if (!Number.isFinite(value) || hi === lo) return 0
  return ((value - lo) / (hi - lo)) * 2 - 1
}

function colorForFeature(value: number, min: number, max: number): string {
  const t = max === min ? 0.5 : Math.min(1, Math.max(0, (value - min) / (max - min)))
  return `color-mix(in oklab, var(--primary) ${Math.round(20 + t * 60)}%, var(--muted))`
}

/**
 * A real 3D scatter needs three geometric axes; a fourth feature cannot get a
 * fourth screen axis. For LRFM the fourth feature is encoded as colour, and
 * the axis selectors let the reader choose which three features are geometric.
 * The data are the existing centroids, not per-customer rows, so no new model
 * or sampling is introduced here.
 */
function SegmentMatrix3D({
  model,
  centroids,
  sizes,
  features,
}: {
  model: 'RFM' | 'LRFM'
  centroids: number[][]
  sizes: number[]
  features: readonly FeatureMeta[]
}) {
  const [axes, setAxes] = useState<AxisSelection>(() => defaultAxes(model, features))
  const [yaw, setYaw] = useState(-0.62)
  const [pitch, setPitch] = useState(0.34)
  const dragRef = useRef<{
    pointerId: number
    startX: number
    startY: number
    yaw: number
    pitch: number
  } | null>(null)

  // Keep the axes valid even if the winning model changes without a remount.
  const safeAxes = useMemo<AxisSelection>(() => {
    const used = new Set<number>()
    const pick = (preferred: number, fallback: number) => {
      let index = preferred
      if (index < 0 || index >= features.length || used.has(index)) {
        index = features.findIndex((_, candidate) => !used.has(candidate))
      }
      if (index < 0) index = Math.min(fallback, Math.max(features.length - 1, 0))
      used.add(index)
      return index
    }

    return {
      x: pick(axes.x, 0),
      y: pick(axes.y, 1),
      z: pick(axes.z, 2),
    }
  }, [axes, features])

  const axisFeatures = [features[safeAxes.x], features[safeAxes.y], features[safeAxes.z]]
  const colorIndex = features.findIndex(
    (_, index) => index !== safeAxes.x && index !== safeAxes.y && index !== safeAxes.z,
  )
  const colorFeature = colorIndex >= 0 ? features[colorIndex] : null

  if (centroids.length === 0 || axisFeatures.some((feature) => !feature)) {
    return null
  }

  const [xFeature, yFeature, zFeature] = axisFeatures as [FeatureMeta, FeatureMeta, FeatureMeta]
  const axisFeatureList = [xFeature, yFeature, zFeature] as const
  const width = 560
  const height = 420
  const cx = width / 2
  // The vertical axis reaches close to the top of the box; a small downward
  // shift keeps its label inside the viewBox without shrinking the plot.
  const cy = height / 2 + 24
  const scale = Math.min(width, height) * 0.33

  const rawValues = [safeAxes.x, safeAxes.y, safeAxes.z].map((index) =>
    centroids.map((centroid) => centroid[index] ?? 0),
  )
  const domains = rawValues.map(axisDomain)
  const total = sizes.reduce((sum, size) => sum + size, 0) || 1
  const colorValues =
    colorIndex >= 0 ? centroids.map((centroid) => centroid[colorIndex] ?? 0) : []
  const colorMin = colorValues.length > 0 ? Math.min(...colorValues) : 0
  const colorMax = colorValues.length > 0 ? Math.max(...colorValues) : 0

  const project = (point: [number, number, number]) => {
    const [x, y, z] = point
    const cosY = Math.cos(yaw)
    const sinY = Math.sin(yaw)
    const x1 = x * cosY + z * sinY
    const z1 = -x * sinY + z * cosY
    const cosX = Math.cos(pitch)
    const sinX = Math.sin(pitch)
    const y1 = y * cosX - z1 * sinX
    const z2 = y * sinX + z1 * cosX

    return { x: cx + x1 * scale, y: cy - y1 * scale, depth: z2 }
  }

  const boxCorners: [number, number, number][] = [
    [-1, -1, -1],
    [1, -1, -1],
    [1, 1, -1],
    [-1, 1, -1],
    [-1, -1, 1],
    [1, -1, 1],
    [1, 1, 1],
    [-1, 1, 1],
  ]
  const boxEdges: [number, number][] = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 4],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
  ]

  const points = centroids.map((centroid, clusterIndex) => {
    const values = [safeAxes.x, safeAxes.y, safeAxes.z].map(
      (index) => centroid[index] ?? 0,
    )
    const normalized: [number, number, number] = [
      normalizeAxis(values[0], domains[0].lo, domains[0].hi),
      normalizeAxis(values[1], domains[1].lo, domains[1].hi),
      normalizeAxis(values[2], domains[2].lo, domains[2].hi),
    ]
    const projected = project(normalized)
    const share = (sizes[clusterIndex] ?? 0) / total
    const radius = 10 + 16 * Math.sqrt(Math.max(0, share))
    const fill = colorFeature
      ? colorForFeature(centroid[colorIndex] ?? 0, colorMin, colorMax)
      : CLUSTER_COLORS[clusterIndex % CLUSTER_COLORS.length]

    return {
      clusterIndex,
      projected,
      radius,
      fill,
      share,
      values,
      colorValue: colorFeature ? (centroid[colorIndex] ?? 0) : null,
    }
  })

  const sortedPoints = [...points].sort(
    (left, right) => left.projected.depth - right.projected.depth,
  )

  const handleAxisChange = (slot: MatrixAxis, nextFeature: number) => {
    setAxes((current) => {
      const next = { ...current }
      const occupied = (['x', 'y', 'z'] as const).find(
        (key) => key !== slot && next[key] === nextFeature,
      )
      if (occupied) next[occupied] = next[slot]
      next[slot] = nextFeature
      return next
    })
  }

  const resetView = () => {
    setYaw(-0.62)
    setPitch(0.34)
  }

  const handlePointerDown = (event: ReactPointerEvent<SVGSVGElement>) => {
    if (event.pointerType === 'mouse' && event.button !== 0) return

    event.currentTarget.setPointerCapture(event.pointerId)
    dragRef.current = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      yaw,
      pitch,
    }
  }

  const handlePointerMove = (event: ReactPointerEvent<SVGSVGElement>) => {
    const drag = dragRef.current
    if (!drag || drag.pointerId !== event.pointerId) return

    const dx = event.clientX - drag.startX
    const dy = event.clientY - drag.startY
    setYaw(drag.yaw + dx * 0.01)
    setPitch(Math.min(1.15, Math.max(-1.15, drag.pitch + dy * 0.01)))
  }

  const handlePointerUp = (event: ReactPointerEvent<SVGSVGElement>) => {
    if (dragRef.current?.pointerId !== event.pointerId) return
    dragRef.current = null
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId)
    }
  }

  const handleKeyDown = (event: ReactKeyboardEvent<SVGSVGElement>) => {
    const step = 0.12
    if (event.key === 'ArrowLeft') {
      event.preventDefault()
      setYaw((value) => value - step)
    } else if (event.key === 'ArrowRight') {
      event.preventDefault()
      setYaw((value) => value + step)
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      setPitch((value) => Math.min(1.15, value + step))
    } else if (event.key === 'ArrowDown') {
      event.preventDefault()
      setPitch((value) => Math.max(-1.15, value - step))
    } else if (event.key === 'Home') {
      event.preventDefault()
      resetView()
    }
  }

  const axisLabels = axisFeatureList.map((feature, axis) => {
    const endpoint: [number, number, number] =
      axis === 0 ? [1, -1, -1] : axis === 1 ? [-1, 1, -1] : [-1, -1, 1]
    const projected = project(endpoint)
    const dx = projected.x - cx
    const dy = projected.y - cy
    const length = Math.hypot(dx, dy) || 1

    return {
      feature,
      // Clamp the label centre so the two-line label stays inside the viewBox.
      x: Math.min(width - 60, Math.max(60, projected.x + (dx / length) * 18)),
      y: Math.min(height - 28, Math.max(18, projected.y + (dy / length) * 18)),
      domain: domains[axis],
      color: AXIS_COLORS[axis === 0 ? 'x' : axis === 1 ? 'y' : 'z'],
    }
  })

  const description =
    model === 'LRFM'
      ? 'Tiga sumbu dipilih dari empat fitur LRFM. Fitur keempat dikodekan sebagai warna karena layar 2D tidak dapat menggambar sumbu geometris keempat; warna adalah nilai mentah, bukan skor keberuntungan. Posisi = centroid segmen; ukuran gelembung = proporsi pelanggan. Seret untuk memutar.'
      : 'Setiap sumbu adalah satu fitur RFM. Posisi = centroid segmen; ukuran gelembung = proporsi pelanggan. Seret untuk memutar; Recency yang lebih kecil berarti pelanggan lebih baru.'

  return (
    <Panel
      title={
        model === 'RFM'
          ? 'Peta distribusi klaster 3D (R, F, M)'
          : 'Peta distribusi klaster 3D (L, R, F, M)'
      }
    >
      <p className="mb-3 text-sm leading-6 text-muted-foreground">{description}</p>

      {model === 'LRFM' && (
        <div className="mb-3 flex flex-wrap items-end gap-3 rounded-md border border-border bg-muted px-3 py-3">
          {(['x', 'y', 'z'] as const).map((slot) => (
            <label className="text-xs font-medium text-muted-foreground" key={slot}>
              <span className="mb-1 block uppercase tracking-wide">sumbu {slot}</span>
              <select
                className="h-8 rounded-md border border-input bg-background px-2 text-sm text-foreground"
                onChange={(event) => handleAxisChange(slot, Number(event.target.value))}
                value={safeAxes[slot]}
              >
                {features.map((feature, index) => (
                  <option key={feature.name} value={index}>
                    {feature.name}
                  </option>
                ))}
              </select>
            </label>
          ))}
          <p className="pb-1 text-xs leading-5 text-muted-foreground">
            Warna ={' '}
            <span className="font-medium text-foreground">{colorFeature?.name ?? '—'}</span>
          </p>
        </div>
      )}

      <div className="mx-auto w-full max-w-[620px] overflow-x-auto">
        <svg
          aria-label={`Matriks segmen 3D ${model}${
            colorFeature ? ` dengan ${colorFeature.name} dikodekan sebagai warna` : ''
          }. Seret atau gunakan tombol panah untuk memutar.`}
          className="w-full min-w-[420px] cursor-grab touch-none select-none active:cursor-grabbing"
          onKeyDown={handleKeyDown}
          onPointerCancel={handlePointerUp}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          role="img"
          tabIndex={0}
          viewBox={`0 0 ${width} ${height}`}
          style={{ backgroundColor: 'var(--card)' }}
        >
          {boxEdges.map(([start, end], index) => {
            const a = project(boxCorners[start])
            const b = project(boxCorners[end])
            return (
              <line
                key={`edge-${index}`}
                stroke="var(--border)"
                strokeWidth="1"
                x1={a.x}
                x2={b.x}
                y1={a.y}
                y2={b.y}
              />
            )
          })}

          {(['x', 'y', 'z'] as const).map((axis) => {
            const start = project([-1, -1, -1])
            const end = project(
              axis === 'x' ? [1, -1, -1] : axis === 'y' ? [-1, 1, -1] : [-1, -1, 1],
            )
            return (
              <line
                key={`axis-${axis}`}
                stroke={AXIS_COLORS[axis]}
                strokeWidth="2.5"
                x1={start.x}
                x2={end.x}
                y1={start.y}
                y2={end.y}
              />
            )
          })}

          {axisLabels.map((label) => (
            <g key={`label-${label.feature.name}`}>
              <text
                fill={label.color}
                fontSize="12"
                fontWeight="700"
                textAnchor="middle"
                x={label.x}
                y={label.y}
              >
                {label.feature.name}
              </text>
              <text
                fill="var(--muted-foreground)"
                fontSize="10"
                textAnchor="middle"
                x={label.x}
                y={label.y + 13}
              >
                {formatNumber(label.domain.min, 1)}–{formatNumber(label.domain.max, 1)}
              </text>
            </g>
          ))}

          {sortedPoints.map((point) => {
            const tooltip = [
              `Cluster ${point.clusterIndex + 1}`,
              `${formatInt(sizes[point.clusterIndex] ?? 0)} pelanggan (${formatPercent(
                100 * point.share,
              )})`,
              ...axisFeatureList.map(
                (feature, axis) =>
                  `${feature.name}: ${formatNumber(point.values[axis], 2)}`,
              ),
              ...(colorFeature && point.colorValue != null
                ? [`${colorFeature.name} (warna): ${formatNumber(point.colorValue, 2)}`]
                : []),
            ].join(' · ')

            return (
              <g key={`point-${point.clusterIndex}`}>
                <circle
                  cx={point.projected.x}
                  cy={point.projected.y}
                  fill={point.fill}
                  fillOpacity={0.92}
                  r={point.radius}
                  stroke="var(--foreground)"
                  strokeOpacity={0.35}
                  strokeWidth="1.5"
                >
                  <title>{tooltip}</title>
                </circle>
                <text
                  fill="var(--primary-foreground)"
                  fontSize="12"
                  fontWeight="700"
                  paintOrder="stroke"
                  stroke="var(--foreground)"
                  strokeWidth="2.5"
                  textAnchor="middle"
                  x={point.projected.x}
                  y={point.projected.y + 4}
                >
                  {point.clusterIndex + 1}
                </text>
              </g>
            )
          })}
        </svg>
      </div>

      <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs text-muted-foreground">
          Seret atau gunakan tombol panah untuk memutar · Home mengatur ulang. Angka di dalam
          gelembung adalah ID cluster.
        </p>
        <button
          className="rounded-md border border-input bg-background px-2.5 py-1 text-xs font-medium text-foreground hover:bg-muted"
          onClick={resetView}
          type="button"
        >
          Atur ulang tampilan
        </button>
      </div>

      {colorFeature ? (
        <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
          <span className="font-medium text-foreground">{colorFeature.name}</span>
          <span>{formatNumber(colorMin, 1)}</span>
          <span
            className="h-2.5 w-40 rounded-full"
            style={{
              background: 'linear-gradient(to right, color-mix(in oklab, var(--primary) 20%, var(--muted)), color-mix(in oklab, var(--primary) 80%, var(--muted)))',
            }}
          />
          <span>{formatNumber(colorMax, 1)}</span>
          <span>
            ·{' '}
            {colorMin === colorMax
              ? 'konstan di semua segmen'
              : `makin gelap = nilai ${colorFeature.name} makin tinggi`}
          </span>
        </div>
      ) : (
        <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-2 text-xs text-muted-foreground">
          {centroids.map((_, clusterIndex) => (
            <span className="flex items-center gap-1.5" key={`legend-${clusterIndex}`}>
              <span
                className="size-2.5 rounded-full"
                style={{ backgroundColor: CLUSTER_COLORS[clusterIndex % CLUSTER_COLORS.length] }}
              />
              Cluster {clusterIndex + 1}
            </span>
          ))}
        </div>
      )}
    </Panel>
  )
}

function SegmentHeatmap({
  model,
  centroids,
  features,
}: {
  model: string
  centroids: number[][]
  features: readonly FeatureMeta[]
}) {
  const scores = favourabilityScores(centroids, features)
  const readings = clusterReadings(centroids, features)

  return (
    <Panel title={`Profil karakteristik tiap klaster (Rata-rata ${model})`}>
      <p className="mb-3 text-sm text-muted-foreground">
        Sel menunjukkan rata-rata segmen pada skala asli. Warna adalah posisi relatif terhadap
        segmen lain: <span className="font-medium text-primary-text">biru = menguntungkan</span>,{' '}
        <span className="font-medium text-destructive">merah = tidak menguntungkan</span>. Recency
        dibalik karena semakin sedikit hari sejak pembelian terakhir semakin baik.
      </p>

      <ul className="mb-4 grid gap-2 sm:grid-cols-2">
        {readings.map((reading, clusterIndex) => (
          <li
            className="rounded-md border border-border bg-muted px-3 py-2 text-sm text-foreground"
            key={`reading-${clusterIndex}`}
          >
            <span className="font-semibold text-card-foreground">Cluster {clusterIndex + 1}:</span>{' '}
            {reading}
          </li>
        ))}
      </ul>

      <div className="max-w-full overflow-x-auto overscroll-x-contain">
        <table className="w-full border-collapse text-left text-sm">
          <thead>
            <tr className="bg-muted text-xs uppercase tracking-wide text-muted-foreground">
              <th className="sticky left-0 z-10 border-r border-border bg-muted px-2 py-2.5 sm:px-3">Cluster</th>
              {features.map((feature) => (
                <th className="whitespace-nowrap px-2 py-2.5 sm:px-3" key={feature.name}>
                  {feature.name}
                  <span className="ml-1 font-normal normal-case text-muted-foreground">
                    {feature.lowerIsBetter ? '(semakin kecil semakin baik)' : '(semakin besar semakin baik)'}
                  </span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-border">
            {centroids.map((centroid, clusterIndex) => (
              <tr key={clusterIndex}>
                <td className="sticky left-0 z-[1] border-r border-border bg-card px-2 py-2.5 font-medium text-card-foreground sm:px-3">
                  Cluster {clusterIndex + 1}
                </td>
                {features.map((feature, featureIndex) => (
                  <td
                    className={`px-2 py-2.5 font-medium sm:px-3 ${heatTone(scores[featureIndex][clusterIndex] ?? 0)}`}
                    key={feature.name}
                  >
                    {formatNumber(centroid[featureIndex], 2)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  )
}

export function SegmentDashboard({
  model,
  details,
  referenceDate,
}: {
  model: 'RFM' | 'LRFM'
  details: FeatureSetDetail
  referenceDate: string | null
}) {
  const centroids = details.centroids_raw ?? []
  const features = MODEL_FEATURES[model]

  if (centroids.length === 0) {
    return (
      <Panel title="Dasbor segmen">
        <p className="text-sm text-muted-foreground">
          Data centroid tidak ada dalam respons ini, sehingga tampilan segmen tidak dapat
          dibuat.
        </p>
      </Panel>
    )
  }

  const sizes =
    details.cluster_sizes?.length === centroids.length
      ? details.cluster_sizes
      : countLabels(details.labels ?? [], centroids.length)
  const total = sizes.reduce((sum, size) => sum + size, 0) || 1

  return (
    <div className="space-y-5">
      <Panel title="Ringkasan hasil segmentasi">
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <MiniMetric label="Metode terpilih" value={model} />
          <MiniMetric label="Jumlah klaster terpilih" value={formatInt(details.optimal_k)} />
          <MiniMetric label="Total nasabah terklaster" value={formatInt(total)} />
          <MiniMetric
            label="Skor kualitas klaster (Silhouette)"
            value={formatNumber(details.silhouette_score, 4)}
          />
        </div>

        <p className="mt-4 text-sm text-muted-foreground">
          {referenceDate
            ? `Recency diukur dari ${referenceDate}, tanggal transaksi terbaru dalam dataset.`
            : 'Recency diukur dari tanggal transaksi terbaru dalam dataset.'}{' '}
          Jumlah dalam satuan mata uang file. Halaman ini hanya menjelaskan segmen; peringkat dan
          rekomendasinya dilakukan pada langkah FAHP dan VIKOR.
        </p>
      </Panel>

      <div className="grid gap-5 xl:grid-cols-2">
        <SegmentSizes sizes={sizes} />
        <SegmentMatrix3D
          centroids={centroids}
          features={features}
          key={model}
          model={model}
          sizes={sizes}
        />
      </div>

      <SegmentHeatmap centroids={centroids} features={features} model={model} />
    </div>
  )
}