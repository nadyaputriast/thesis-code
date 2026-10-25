/**
 * Display names for the eight FAHP leaf criteria.
 *
 * The backend labels are contract values: they key the VIKOR weight vector and
 * must not be renamed in transit. This module only affects what the user reads.
 */
const CRITERION_LABELS: Record<string, string> = {
  Keuntungan: 'Keuntungan',
  Biaya: 'Biaya',
  Kemudahan: 'Kemudahan',
  Risiko_Finansial: 'Risiko finansial',
  Risiko_Operasional: 'Risiko operasional',
  Risiko_Reputasi: 'Risiko reputasi',
  Hubungan_NilaiEksklusif: 'Hubungan · nilai eksklusif',
  Hubungan_RetensiNasabah: 'Hubungan · retensi nasabah',
}

export function criterionLabel(label: string): string {
  return CRITERION_LABELS[label] ?? label.replaceAll('_', ' ')
}

/**
 * The eight leaf labels VIKOR's default decision matrix expects. Order is the
 * backend's default vector order; compatibility is a set comparison because
 * the backend reorders to this list when the set matches.
 */
export const VIKOR_LEAF_LABELS = [
  'Keuntungan',
  'Biaya',
  'Kemudahan',
  'Risiko_Finansial',
  'Risiko_Operasional',
  'Risiko_Reputasi',
  'Hubungan_NilaiEksklusif',
  'Hubungan_RetensiNasabah',
] as const

export function isVikorLeafSet(labels: readonly string[]): boolean {
  if (labels.length !== VIKOR_LEAF_LABELS.length) return false
  const present = new Set(labels)
  return VIKOR_LEAF_LABELS.every((label) => present.has(label))
}
