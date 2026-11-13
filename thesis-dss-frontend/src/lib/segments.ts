/**
 * Domain logic for RFM/LRFM segmentation.
 *
 * Kept out of the page components because both the raw cluster table and the
 * business-facing segment dashboard need the same feature metadata, ranking
 * and wording. Duplicating the thresholds in two places is how reports start
 * contradicting each other.
 */

export function formatNumber(value: number | null | undefined, digits = 2): string {
  if (value == null || !Number.isFinite(value)) return '—'
  return value.toLocaleString('id-ID', {
    maximumFractionDigits: digits,
    minimumFractionDigits: 0,
  })
}

export function formatInt(value: number | null | undefined): string {
  return formatNumber(value, 0)
}

/** Expects a 0..100 value (shares, capped_percent). */
export function formatPercent(value: number | null | undefined, digits = 1): string {
  if (value == null || !Number.isFinite(value)) return '—'
  return `${value.toFixed(digits)}%`
}

export type FeatureMeta = {
  name: string
  unit: string
  lowerIsBetter: boolean
  definition: string
  /** Indexed by tier: 0 = best third, 1 = middle, 2 = worst third. */
  labels: readonly [string, string, string]
}

export const MODEL_FEATURES: Record<'RFM' | 'LRFM', readonly FeatureMeta[]> = {
  RFM: [
    {
      name: 'Recency',
      unit: 'hari',
      lowerIsBetter: true,
      definition:
        'Jumlah hari antara tanggal transaksi terbaru dalam dataset dan transaksi terakhir pelanggan ini.',
      labels: ['pembelian terakhir baru', 'kebaruan sedang', 'lama tidak aktif'],
    },
    {
      name: 'Frequency',
      unit: 'transaksi',
      lowerIsBetter: false,
      definition: 'Jumlah transaksi valid yang diatribusikan ke pelanggan ini.',
      labels: ['pembeli sering', 'frekuensi sedang', 'pembeli jarang'],
    },
    {
      name: 'Monetary',
      unit: 'mata uang file',
      lowerIsBetter: false,
      definition: 'Jumlah nilai transaksi valid untuk pelanggan ini.',
      labels: ['belanja tinggi', 'belanja sedang', 'belanja rendah'],
    },
  ],
  LRFM: [
    {
      name: 'Length',
      unit: 'hari',
      lowerIsBetter: false,
      definition: 'Jumlah hari antara transaksi pertama dan terakhir pelanggan.',
      labels: ['masa hubungan panjang', 'masa hubungan sedang', 'pelanggan baru'],
    },
    {
      name: 'Recency',
      unit: 'hari',
      lowerIsBetter: true,
      definition:
        'Jumlah hari antara tanggal transaksi terbaru dalam dataset dan transaksi terakhir pelanggan ini.',
      labels: ['pembelian terakhir baru', 'kebaruan sedang', 'lama tidak aktif'],
    },
    {
      name: 'Frequency',
      unit: 'transaksi',
      lowerIsBetter: false,
      definition: 'Jumlah transaksi valid yang diatribusikan ke pelanggan ini.',
      labels: ['pembeli sering', 'frekuensi sedang', 'pembeli jarang'],
    },
    {
      name: 'Monetary',
      unit: 'mata uang file',
      lowerIsBetter: false,
      definition: 'Jumlah nilai transaksi valid untuk pelanggan ini.',
      labels: ['belanja tinggi', 'belanja sedang', 'belanja rendah'],
    },
  ],
}

/**
 * Rank clusters within one feature and split them into best/middle/worst
 * thirds. These are relative labels inside this run -- not absolute
 * judgements -- because RFM values are dataset-relative by nature.
 */
export function featureTiers(values: number[], lowerIsBetter: boolean): number[] {
  const n = values.length
  const tiers = new Array<number>(n).fill(1)
  if (n === 1) return tiers

  const ranked = values
    .map((value, index) => ({ value, index }))
    .sort((left, right) => (lowerIsBetter ? left.value - right.value : right.value - left.value))

  // Equal values must receive the same tier. Using the raw sort position
  // labelled identical clusters as best/middle/worst depending on input order.
  // Average the positions inside each tie group before splitting into thirds.
  const positionByRank = new Array<number>(n)
  let start = 0
  while (start < n) {
    let end = start
    while (end + 1 < n && ranked[end + 1].value === ranked[start].value) end += 1
    const average = (start + end) / 2
    for (let rank = start; rank <= end; rank += 1) positionByRank[rank] = average / (n - 1)
    start = end + 1
  }

  ranked.forEach((entry, rank) => {
    const position = positionByRank[rank]
    tiers[entry.index] = position < 1 / 3 ? 0 : position >= 2 / 3 ? 2 : 1
  })

  return tiers
}

export function countLabels(labels: number[], clusterCount: number): number[] {
  const counts = new Array<number>(clusterCount).fill(0)
  for (const label of labels) {
    if (label >= 0 && label < clusterCount) counts[label] += 1
  }
  return counts
}

/** One human-readable line per cluster, e.g. "recent · frequent · high spend". */
export function clusterReadings(
  centroids: number[][],
  features: readonly FeatureMeta[],
): string[] {
  if (centroids.length === 0) return []

  const tierMatrix = features.map((meta, featureIndex) =>
    featureTiers(
      centroids.map((centroid) => centroid[featureIndex] ?? 0),
      meta.lowerIsBetter,
    ),
  )

  return centroids.map((_, clusterIndex) =>
    features.map((meta, featureIndex) => meta.labels[tierMatrix[featureIndex][clusterIndex] ?? 1]).join(' · '),
  )
}

/**
 * Deviation of each cluster from the average cluster on one feature, sign
 * flipped for "lower is better" features. This is what the heatmap colours:
 * positive = favourable position relative to the other segments.
 */
export function favourabilityScores(
  centroids: number[][],
  features: readonly FeatureMeta[],
): number[][] {
  return features.map((meta, featureIndex) => {
    const values = centroids.map((centroid) => centroid[featureIndex] ?? 0)
    const mean = values.reduce((sum, value) => sum + value, 0) / Math.max(values.length, 1)
    const variance =
      values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / Math.max(values.length, 1)
    const std = Math.sqrt(variance)
    if (!Number.isFinite(std) || std === 0) return values.map(() => 0)
    const sign = meta.lowerIsBetter ? -1 : 1
    return values.map((value) => (sign * (value - mean)) / std)
  })
}
