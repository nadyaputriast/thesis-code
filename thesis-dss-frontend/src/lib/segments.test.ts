import { describe, expect, it } from 'vitest'
import {
  MODEL_FEATURES,
  clusterReadings,
  countLabels,
  favourabilityScores,
  featureTiers,
  formatInt,
  formatNumber,
  formatPercent,
} from '@/lib/segments'

describe('format helpers', () => {
  it('formats finite numbers with the Indonesian locale', () => {
    expect(formatNumber(1234.567, 2)).toBe('1.234,57')
    expect(formatNumber(0, 2)).toBe('0')
    expect(formatInt(1234.9)).toBe('1.235')
  })

  it('returns an em dash for missing or non-finite values', () => {
    expect(formatNumber(null)).toBe('—')
    expect(formatNumber(undefined)).toBe('—')
    expect(formatNumber(Number.NaN)).toBe('—')
    expect(formatNumber(Number.POSITIVE_INFINITY)).toBe('—')
    expect(formatInt(Number.NaN)).toBe('—')
  })

  it('formats already-percentage values', () => {
    expect(formatPercent(12.345)).toBe('12.3%')
    expect(formatPercent(100, 0)).toBe('100%')
    expect(formatPercent(null)).toBe('—')
  })
})

describe('featureTiers', () => {
  it('ranks all clusters for higher-is-better features', () => {
    expect(featureTiers([10, 30, 20], false)).toEqual([2, 0, 1])
  })

  it('ranks all clusters for lower-is-better features', () => {
    expect(featureTiers([10, 30, 20], true)).toEqual([0, 2, 1])
  })

  it('puts the single cluster and all ties in the middle tier', () => {
    expect(featureTiers([5], false)).toEqual([1])
    expect(featureTiers([5, 5, 5, 5], false)).toEqual([1, 1, 1, 1])
    expect(featureTiers([5, 5, 9], false)).toEqual([2, 2, 0])
    expect(featureTiers([], false)).toEqual([])
  })

  it('does not mutate the input', () => {
    const values = [3, 1, 2]
    featureTiers(values, false)
    expect(values).toEqual([3, 1, 2])
  })
})

describe('countLabels', () => {
  it('counts valid labels and ignores out-of-range values', () => {
    expect(countLabels([0, 1, 1, 2, -1, 5], 3)).toEqual([1, 2, 1])
    expect(countLabels([], 2)).toEqual([0, 0])
  })
})

describe('clusterReadings', () => {
  it('combines one label per feature for each cluster', () => {
    const readings = clusterReadings(
      [
        [1, 10, 100],
        [30, 1, 5],
        [10, 5, 40],
      ],
      MODEL_FEATURES.RFM,
    )

    expect(readings).toHaveLength(3)
    expect(readings[0]).toBe('pembelian terakhir baru · pembeli sering · belanja tinggi')
    expect(readings[1]).toBe('lama tidak aktif · pembeli jarang · belanja rendah')
  })

  it('returns no readings for no centroids', () => {
    expect(clusterReadings([], MODEL_FEATURES.RFM)).toEqual([])
  })

  it('handles missing feature values by treating them as zero', () => {
    const readings = clusterReadings([[1], [3]], MODEL_FEATURES.RFM)
    expect(readings).toHaveLength(2)
    expect(readings.every((reading) => reading.split(' · ').length === 3)).toBe(true)
  })
})

describe('favourabilityScores', () => {
  it('orients higher values positively for higher-is-better features', () => {
    const scores = favourabilityScores([[1, 10], [2, 20]], MODEL_FEATURES.RFM.slice(1, 2))
    expect(scores).toEqual([[-1, 1]])
  })

  it('flips the sign for lower-is-better features', () => {
    const scores = favourabilityScores([[1], [3]], MODEL_FEATURES.RFM.slice(0, 1))
    expect(scores).toEqual([[1, -1]])
  })

  it('returns zero when a feature is constant or there are no clusters', () => {
    expect(favourabilityScores([[5], [5]], MODEL_FEATURES.RFM.slice(0, 1))).toEqual([[0, 0]])
    expect(favourabilityScores([], MODEL_FEATURES.RFM)).toEqual([
      [],
      [],
      [],
    ])
  })
})

describe('model feature metadata', () => {
  it('defines the expected RFM and LRFM feature order and units', () => {
    expect(MODEL_FEATURES.RFM.map((feature) => feature.name)).toEqual([
      'Recency',
      'Frequency',
      'Monetary',
    ])
    expect(MODEL_FEATURES.LRFM.map((feature) => feature.name)).toEqual([
      'Length',
      'Recency',
      'Frequency',
      'Monetary',
    ])
    expect(MODEL_FEATURES.RFM[0].lowerIsBetter).toBe(true)
    expect(MODEL_FEATURES.LRFM[0].lowerIsBetter).toBe(false)
    for (const features of Object.values(MODEL_FEATURES)) {
      for (const feature of features) {
        expect(feature.labels).toHaveLength(3)
        expect(feature.definition.length).toBeGreaterThan(10)
      }
    }
  })
})
