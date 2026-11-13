import { describe, expect, it } from 'vitest'
import { criterionLabel, isVikorLeafSet, VIKOR_LEAF_LABELS } from '@/lib/criteria'

describe('criterionLabel', () => {
  it('maps known backend labels to display labels', () => {
    expect(criterionLabel('Risiko_Finansial')).toBe('Risiko finansial')
    expect(criterionLabel('Hubungan_NilaiEksklusif')).toBe('Hubungan · nilai eksklusif')
    expect(criterionLabel('Keuntungan')).toBe('Keuntungan')
  })

  it('falls back to replacing underscores while keeping unknown labels', () => {
    expect(criterionLabel('Fitur_Kustom_Baru')).toBe('Fitur Kustom Baru')
    expect(criterionLabel('')).toBe('')
  })
})

describe('isVikorLeafSet', () => {
  it('accepts the eight default leaves in any order', () => {
    expect(isVikorLeafSet(VIKOR_LEAF_LABELS)).toBe(true)
    expect(isVikorLeafSet([...VIKOR_LEAF_LABELS].reverse())).toBe(true)
  })

  it('rejects missing, extra, duplicate or empty label sets', () => {
    expect(isVikorLeafSet(VIKOR_LEAF_LABELS.slice(0, 7))).toBe(false)
    expect(isVikorLeafSet([...VIKOR_LEAF_LABELS, 'Extra'])).toBe(false)
    expect(isVikorLeafSet(['Keuntungan', 'Keuntungan'])).toBe(false)
    expect(isVikorLeafSet([])).toBe(false)
  })
})
