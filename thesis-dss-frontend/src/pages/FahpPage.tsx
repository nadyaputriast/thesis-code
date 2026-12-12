import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { AlertTriangle, CheckCircle2, ChevronDown, ChevronRight, LoaderCircle } from 'lucide-react'

import {
  ApiError,
  apiRequest,
  clearSessionId,
  fetchSessionInfo,
  getCurrentSessionId,
  resetPipelineProgress,
  updatePipelineStep,
  type FahpConsistencyLevel,
  type FahpResult,
  type SessionInfo,
} from '@/lib/api'
import {
  CollapsiblePanel,
  DataTable,
  ErrorNotice,
  PageHeading,
  Panel,
} from '@/components/common/WorkflowUI'
import { criterionLabel, isVikorLeafSet } from '@/lib/criteria'
import { beginTask } from '@/lib/busy'

// ---------------------------------------------------------------------------
// Hierarchy definition
// ---------------------------------------------------------------------------
//
// Labels are NOT display strings. They must match metadata_repo.py exactly,
// because /api/vikor/calculate keys the 8 weights by label and refuses a
// vector whose label set does not match VIKOR_CRITERIA_LABELS.

type Preferred = 'i' | 'j'

type Comparison = {
  i: number
  j: number
  intensity: number
  preferred: Preferred
}

/** Editable hierarchy node. `id` is UI identity; `label` is the API contract. */
type TreeNode = {
  id: string
  label: string
  comparisons: Comparison[]
  children: TreeNode[]
}

type LevelSpec = {
  key: string
  title: string
  source: string
  criteria: { label: string; display: string }[]
  /** Tabel 9.2-9.4 values, used only to seed the form. */
  defaults: number[][]
}

type HierarchyNode = {
  label: string
  comparisons?: Comparison[]
  children: HierarchyNode[]
}

const MAIN_SPEC: LevelSpec = {
  key: 'root',
  title: 'Kriteria utama',
  source: 'Tabel 9.2',
  criteria: [
    { label: 'Risiko', display: 'Risiko' },
    { label: 'Biaya', display: 'Biaya' },
    { label: 'Keuntungan', display: 'Keuntungan' },
    { label: 'Kemudahan', display: 'Kemudahan' },
    { label: 'Hubungan', display: 'Hubungan' },
  ],
  defaults: [
    [1, 7, 5, 7, 3],
    [1 / 7, 1, 1 / 3, 3, 1 / 7],
    [1 / 5, 3, 1, 5, 1 / 3],
    [1 / 7, 1 / 3, 1 / 5, 1, 1 / 7],
    [1 / 3, 7, 3, 7, 1],
  ],
}

const RISIKO_SPEC: LevelSpec = {
  key: 'Risiko',
  title: 'Subkriteria Risiko',
  source: 'Tabel 9.3',
  criteria: [
    { label: 'Risiko_Reputasi', display: 'Reputasi' },
    { label: 'Risiko_Finansial', display: 'Finansial' },
    { label: 'Risiko_Operasional', display: 'Operasional' },
  ],
  defaults: [
    [1, 3, 1 / 3],
    [1 / 3, 1, 1 / 5],
    [3, 5, 1],
  ],
}

const HUBUNGAN_SPEC: LevelSpec = {
  key: 'Hubungan',
  title: 'Subkriteria Hubungan',
  source: 'Tabel 9.4',
  criteria: [
    { label: 'Hubungan_RetensiNasabah', display: 'Retensi nasabah' },
    { label: 'Hubungan_NilaiEksklusif', display: 'Nilai eksklusif' },
  ],
  defaults: [
    [1, 5],
    [1 / 5, 1],
  ],
}

function levelTitle(level: string): string {
  if (level === 'root') return 'Kriteria utama'
  if (level === 'Risiko') return 'Subkriteria Risiko'
  if (level === 'Hubungan') return 'Subkriteria Hubungan'
  return `Subkriteria ${level}`
}

/** AHP wording for the tree: goal -> criteria -> subcriteria. */
function hierarchyLevelLabel(depth: number): string {
  if (depth === 1) return 'Kriteria'
  if (depth === 2) return 'Subkriteria'
  if (depth > 2) return `Tingkat ${depth}`
  return 'Tujuan'
}

/**
 * A group's global weight is the sum of its descendant leaves. Returns null if
 * any descendant is missing from the weight map, so a stale/partial result
 * never renders a misleading number.
 */
function subtreeWeight(node: TreeNode, weights: Map<string, number>): number | null {
  if (node.children.length === 0) return weights.get(node.label) ?? null
  let total = 0
  for (const child of node.children) {
    const value = subtreeWeight(child, weights)
    if (value == null) return null
    total += value
  }
  return total
}

function comparisonLabel(label: string, parentLabel: string): string {
  if (parentLabel !== 'root' && label.startsWith(`${parentLabel}_`)) {
    const suffix = label.slice(parentLabel.length + 1).replaceAll('_', ' ')
    return suffix.replace(/([a-z])([A-Z])/g, '$1 $2')
  }
  return criterionLabel(label)
}

// ---------------------------------------------------------------------------
// Pairwise comparison helpers
// ---------------------------------------------------------------------------

function comparisonsFromMatrix(matrix: number[][]): Comparison[] {
  const comparisons: Comparison[] = []
  for (let i = 0; i < matrix.length; i += 1) {
    for (let j = i + 1; j < matrix.length; j += 1) {
      const value = matrix[i][j]
      if (value >= 1) {
        comparisons.push({ i, j, intensity: Math.round(value), preferred: 'i' })
      } else {
        // A 1/3 judgment means "j is 3x more important than i". The API keeps
        // i < j, so the direction lives in `preferred` instead of a fraction.
        comparisons.push({ i, j, intensity: Math.round(1 / value), preferred: 'j' })
      }
    }
  }
  return comparisons
}

function equalComparisons(n: number): Comparison[] {
  const comparisons: Comparison[] = []
  for (let i = 0; i < n; i += 1) {
    for (let j = i + 1; j < n; j += 1) {
      comparisons.push({ i, j, intensity: 1, preferred: 'i' })
    }
  }
  return comparisons
}

let nodeCounter = 0

function nextNodeId(): string {
  nodeCounter += 1
  return `node-${nodeCounter}`
}

function leaf(id: string, label: string): TreeNode {
  return { id, label, comparisons: [], children: [] }
}

function buildDefaultTree(): TreeNode {
  return {
    id: 'root',
    label: 'root',
    comparisons: comparisonsFromMatrix(MAIN_SPEC.defaults),
    children: [
      {
        id: 'Risiko',
        label: 'Risiko',
        comparisons: comparisonsFromMatrix(RISIKO_SPEC.defaults),
        children: RISIKO_SPEC.criteria.map((criterion) => leaf(criterion.label, criterion.label)),
      },
      leaf('Biaya', 'Biaya'),
      leaf('Keuntungan', 'Keuntungan'),
      leaf('Kemudahan', 'Kemudahan'),
      {
        id: 'Hubungan',
        label: 'Hubungan',
        comparisons: comparisonsFromMatrix(HUBUNGAN_SPEC.defaults),
        children: HUBUNGAN_SPEC.criteria.map((criterion) => leaf(criterion.label, criterion.label)),
      },
    ],
  }
}

function equalTree(node: TreeNode): TreeNode {
  return {
    ...node,
    comparisons: equalComparisons(node.children.length),
    children: node.children.map(equalTree),
  }
}

function toPayload(node: TreeNode): HierarchyNode {
  return {
    label: node.label,
    ...(node.children.length > 0 ? { comparisons: node.comparisons } : {}),
    children: node.children.map(toPayload),
  }
}

/**
 * Preserve judgments by label pair when a child is added or removed. Indexes
 * are positional, so reusing them directly would attach a judgment to the
 * wrong pair after a removal.
 */
function remapComparisons(
  previousChildren: TreeNode[],
  previousComparisons: Comparison[],
  nextChildren: TreeNode[],
): Comparison[] {
  const byPair = new Map<string, Comparison>()
  for (const comparison of previousComparisons) {
    const first = previousChildren[comparison.i]?.label
    const second = previousChildren[comparison.j]?.label
    if (first != null && second != null) byPair.set(`${first}\u0000${second}`, comparison)
  }

  const next: Comparison[] = []
  for (let i = 0; i < nextChildren.length; i += 1) {
    for (let j = i + 1; j < nextChildren.length; j += 1) {
      const found = byPair.get(`${nextChildren[i].label}\u0000${nextChildren[j].label}`)
      next.push(found ? { ...found, i, j } : { i, j, intensity: 1, preferred: 'i' })
    }
  }
  return next
}

function updateNode(node: TreeNode, id: string, updater: (node: TreeNode) => TreeNode): TreeNode {
  if (node.id === id) return updater(node)
  return { ...node, children: node.children.map((child) => updateNode(child, id, updater)) }
}

function findNode(node: TreeNode, id: string): TreeNode | null {
  if (node.id === id) return node
  for (const child of node.children) {
    const found = findNode(child, id)
    if (found) return found
  }
  return null
}

function collectGroups(node: TreeNode, out: TreeNode[] = []): TreeNode[] {
  if (node.children.length > 0) out.push(node)
  for (const child of node.children) collectGroups(child, out)
  return out
}

function collectLeaves(node: TreeNode, out: string[] = []): string[] {
  if (node.children.length === 0) out.push(node.label)
  else for (const child of node.children) collectLeaves(child, out)
  return out
}

function collectLabels(node: TreeNode, out: Set<string> = new Set()): Set<string> {
  out.add(node.label)
  for (const child of node.children) collectLabels(child, out)
  return out
}

function uniqueLabel(tree: TreeNode, base: string): string {
  const labels = collectLabels(tree)
  if (!labels.has(base)) return base
  let index = 2
  while (labels.has(`${base} ${index}`)) index += 1
  return `${base} ${index}`
}

function validateTree(node: TreeNode, labels = new Set<string>()): string | null {
  const trimmed = node.label.trim()
  if (!trimmed) return 'Setiap kriteria harus memiliki label yang tidak kosong.'
  if (labels.has(trimmed)) {
    return `Label "${trimmed}" duplikat. Label menjadi kunci vektor bobot, jadi harus unik.`
  }
  labels.add(trimmed)

  if (node.children.length === 1) {
    return `"${trimmed}" hanya memiliki satu anak. Matriks perbandingan berpasangan membutuhkan minimal dua kriteria; tambahkan anak lain atau hapus grup ini.`
  }
  if (node.children.length > 10) {
    return `"${trimmed}" memiliki ${node.children.length} anak. Tabel RI Saaty hanya sampai 10.`
  }

  const expected = (node.children.length * (node.children.length - 1)) / 2
  if (node.children.length > 0 && node.comparisons.length !== expected) {
    return `"${trimmed}" kehilangan perbandingan berpasangan.`
  }

  for (const child of node.children) {
    const error = validateTree(child, labels)
    if (error) return error
  }
  return null
}

function decodeChoice(value: string): { intensity: number; preferred: Preferred } {
  if (value === 'eq') return { intensity: 1, preferred: 'i' }
  return {
    intensity: Number(value.slice(1)),
    preferred: value.startsWith('j') ? 'j' : 'i',
  }
}

// ---------------------------------------------------------------------------
// Consistency preview (mirrors app/core/fahp/consistency_check.py)
// ---------------------------------------------------------------------------

const CR_THRESHOLD = 0.1

const RI_TABLE: Record<number, number> = {
  1: 0,
  2: 0,
  3: 0.58,
  4: 0.9,
  5: 1.12,
  6: 1.24,
  7: 1.32,
  8: 1.41,
  9: 1.45,
  10: 1.49,
}

function crispMatrix(n: number, comparisons: Comparison[]): number[][] {
  const matrix = Array.from({ length: n }, () => Array<number>(n).fill(1))
  for (const comparison of comparisons) {
    const value = comparison.preferred === 'j'
      ? 1 / comparison.intensity
      : comparison.intensity
    matrix[comparison.i][comparison.j] = value
    matrix[comparison.j][comparison.i] = 1 / value
  }
  return matrix
}

/**
 * Saaty's CR, same steps as the backend: row geometric mean -> normalized
 * priority vector -> lambda_max -> CI/RI. The server is authoritative and
 * re-checks this; the preview exists so the expert sees CR > 0.1 before
 * submitting, not as a 400 afterwards.
 */
function consistencyOf(n: number, comparisons: Comparison[]): { cr: number; lambdaMax: number } {
  if (n <= 2) return { cr: 0, lambdaMax: n }

  const matrix = crispMatrix(n, comparisons)
  const geometricMeans = matrix.map(
    (row) => Math.exp(row.reduce((sum, value) => sum + Math.log(value), 0) / n),
  )
  const total = geometricMeans.reduce((sum, value) => sum + value, 0)
  const weights = geometricMeans.map((value) => value / total)

  const lambdaMax = matrix.reduce((sum, row, i) => {
    const rowProduct = row.reduce((acc, value, j) => acc + value * weights[j], 0)
    return sum + rowProduct / weights[i]
  }, 0) / n

  const ci = (lambdaMax - n) / (n - 1)
  const ri = RI_TABLE[n] ?? 1.49
  return { cr: ri === 0 ? 0 : ci / ri, lambdaMax }
}

// ---------------------------------------------------------------------------
// Formatting / error helpers
// ---------------------------------------------------------------------------

function format(value: number, digits = 4): string {
  return value.toLocaleString('id-ID', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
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

function isSessionExpired(error: UiError): boolean {
  return error.code === 'session_expired' || error.status === 410
}

// ---------------------------------------------------------------------------
// Presentational pieces
// ---------------------------------------------------------------------------

function ConsistencyBadge({ cr }: { cr: number }) {
  const ok = cr <= CR_THRESHOLD
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ${
        ok ? 'bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300' : 'bg-red-50 dark:bg-red-950/40 text-red-700 dark:text-red-300'
      }`}
    >
      {ok
        ? <CheckCircle2 aria-hidden="true" className="size-3.5" />
        : <AlertTriangle aria-hidden="true" className="size-3.5" />}
      CR {format(cr)}
    </span>
  )
}

function OverallConsistencyBadge({ levels }: { levels: FahpConsistencyLevel[] }) {
  const ok = levels.every((level) => level.CR <= CR_THRESHOLD)
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium ${
        ok ? 'bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300' : 'bg-amber-50 dark:bg-amber-950/40 text-amber-800 dark:text-amber-200'
      }`}
    >
      {ok
        ? <CheckCircle2 aria-hidden="true" className="size-3.5" />
        : <AlertTriangle aria-hidden="true" className="size-3.5" />}
      {ok
        ? 'Konsistensi penilaian valid (CR < 0,10)'
        : 'Perlu penyesuaian: terdapat perbandingan dengan CR ≥ 0,10'}
    </span>
  )
}

function LevelCard({
  title,
  source,
  criteria,
  comparisons,
  cr,
  disabled,
  onChange,
}: {
  title: string
  source?: string
  criteria: { label: string; display: string }[]
  comparisons: Comparison[]
  cr: number
  disabled: boolean
  onChange: (index: number, value: string) => void
}) {
  return (
    <section className="rounded-lg border border-border bg-card">
      <header className="flex flex-wrap items-start justify-between gap-3 border-b border-border px-5 py-4">
        <div>
          <h2 className="text-base font-semibold text-foreground">{title}</h2>
          <p className="mt-0.5 text-xs text-muted-foreground">
            {source ? `${source} · ` : ''}
            {criteria.length} kriteria ·{' '}
            {comparisons.length} perbandingan
          </p>
        </div>
        {criteria.length >= 2 ? (
          <ConsistencyBadge cr={cr} />
        ) : (
          <span className="rounded-full bg-amber-50 dark:bg-amber-950/40 px-2.5 py-1 text-xs font-medium text-amber-700 dark:text-amber-300">
            butuh minimal 2 kriteria
          </span>
        )}
      </header>

      <div className="divide-y divide-border">
        {comparisons.map((comparison, index) => {
          const first = criteria[comparison.i]
          const second = criteria[comparison.j]
          if (!first || !second) return null

          const sliderValue = comparison.intensity <= 1
            ? 0
            : comparison.preferred === 'j'
              ? -comparison.intensity
              : comparison.intensity
          const judgment = comparison.intensity <= 1
            ? 'Sama penting'
            : comparison.preferred === 'j'
              ? `${second.display} ${comparison.intensity}× lebih penting`
              : `${first.display} ${comparison.intensity}× lebih penting`

          return (
            <label
              className="grid gap-2 px-5 py-3 text-sm sm:grid-cols-[minmax(0,1fr)_minmax(0,1.6fr)] sm:items-center"
              key={`${comparison.i}-${comparison.j}`}
            >
              <span className="min-w-0 text-foreground">
                <span className="font-medium text-foreground">{first.display}</span>
                <span className="mx-2 text-muted-foreground">vs</span>
                <span className="font-medium text-foreground">{second.display}</span>
              </span>

              <span className="block min-w-0">
                <span className="flex items-center gap-3">
                  <span
                    className="w-24 shrink-0 truncate text-right text-xs text-muted-foreground"
                    title={second.display}
                  >
                    {second.display}
                  </span>
                  <input
                    aria-label={`${first.display} dibandingkan ${second.display}`}
                    aria-valuetext={judgment}
                    className="h-2 w-full cursor-pointer accent-blue-700 disabled:cursor-not-allowed"
                    disabled={disabled}
                    max={9}
                    min={-9}
                    onChange={(event) => {
                      const value = Number(event.target.value)
                      if (value === 0) onChange(index, 'eq')
                      else if (value > 0) onChange(index, `i${value}`)
                      else onChange(index, `j${Math.abs(value)}`)
                    }}
                    step={1}
                    type="range"
                    value={sliderValue}
                  />
                  <span
                    className="w-24 shrink-0 truncate text-xs text-muted-foreground"
                    title={first.display}
                  >
                    {first.display}
                  </span>
                </span>
                <span className="mt-1 flex items-center justify-between gap-2 text-[11px] text-muted-foreground">
                  <span className="truncate">{second.display} lebih penting</span>
                  <span className="shrink-0 font-medium text-foreground">{judgment}</span>
                  <span className="truncate">{first.display} lebih penting</span>
                </span>
              </span>
            </label>
          )
        })}
      </div>
    </section>
  )
}

function NodeLabelInput({
  value,
  disabled,
  onCommit,
}: {
  value: string
  disabled: boolean
  onCommit: (label: string) => string | null
}) {
  const [draft, setDraft] = useState(value)
  const [labelError, setLabelError] = useState<string | null>(null)

  const commit = () => {
    if (disabled) return
    const trimmed = draft.trim()
    if (trimmed === value) {
      setLabelError(null)
      return
    }
    const message = onCommit(trimmed)
    if (message) {
      setLabelError(message)
      return
    }
    setLabelError(null)
  }

  return (
    <span className="flex min-w-0 flex-wrap items-center gap-2">
      <input
        aria-label="Label kriteria"
        className={`h-8 w-56 max-w-full rounded-md border px-2 text-sm text-foreground outline-none focus:border-blue-700 focus:ring-2 focus:ring-blue-100 ${
          labelError ? 'border-red-400' : 'border-input'
        } disabled:bg-muted`}
        disabled={disabled}
        onBlur={commit}
        onChange={(event) => setDraft(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter') {
            event.preventDefault()
            commit()
          }
          if (event.key === 'Escape') {
            setDraft(value)
            setLabelError(null)
          }
        }}
        title="Label ini dikirim apa adanya ke backend dan menjadi kunci vektor bobot."
        value={draft}
      />
      {labelError && <span className="text-xs text-red-600 dark:text-red-400">{labelError}</span>}
    </span>
  )
}

function TreeRow({
  node,
  parent,
  depth,
  editing,
  disabled,
  collapsed,
  onToggleCollapse,
  weightsByLabel,
  onAdd,
  onRemove,
  onRename,
}: {
  node: TreeNode
  parent: TreeNode | null
  depth: number
  editing: boolean
  disabled: boolean
  collapsed: Set<string>
  onToggleCollapse: (id: string) => void
  weightsByLabel: Map<string, number> | null
  onAdd: (id: string) => void
  onRemove: (parentId: string, childId: string) => void
  onRename: (id: string, label: string) => string | null
}) {
  const isRoot = parent === null
  const isGroup = node.children.length > 0
  const isCollapsed = collapsed.has(node.id)
  const displayLabel = isRoot ? 'Tujuan' : comparisonLabel(node.label, parent?.label ?? 'root')
  const weight = weightsByLabel ? subtreeWeight(node, weightsByLabel) : null
  const showWeight = !editing && weight != null

  return (
    <li
      className={
        parent
          ? 'relative before:absolute before:-left-4 before:top-5 before:h-px before:w-4 before:bg-muted'
          : undefined
      }
    >
      <div
        className={`flex flex-wrap items-center gap-2 rounded-lg border px-3 py-2 transition-colors ${
          isRoot
            ? 'border-blue-200 dark:border-blue-900 bg-blue-50 dark:bg-blue-950/40'
            : isGroup
              ? 'border-border bg-card hover:border-input'
              : 'border-border bg-muted'
        }`}
      >
        {isGroup ? (
          <button
            aria-expanded={!isCollapsed}
            aria-label={`${isCollapsed ? 'Buka' : 'Tutup'} ${displayLabel}`}
            className="rounded p-0.5 text-muted-foreground hover:bg-muted"
            onClick={() => onToggleCollapse(node.id)}
            type="button"
          >
            {isCollapsed ? (
              <ChevronRight aria-hidden="true" className="size-4" />
            ) : (
              <ChevronDown aria-hidden="true" className="size-4" />
            )}
          </button>
        ) : (
          <span aria-hidden="true" className="size-4 shrink-0" />
        )}

        {editing && !isRoot ? (
          <NodeLabelInput
            disabled={disabled}
            key={node.label}
            onCommit={(label) => onRename(node.id, label)}
            value={node.label}
          />
        ) : (
          <span className="min-w-0">
            <span
              className={`block text-sm text-foreground ${isGroup ? 'font-semibold' : ''}`}
              title={isRoot ? undefined : `Label API: ${node.label}`}
            >
              {displayLabel}
            </span>
            {isRoot && (
              <span className="block text-xs text-muted-foreground">Pemilihan strategi pemasaran</span>
            )}
          </span>
        )}

        {!isRoot && (
          <span className="rounded bg-muted px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wide text-muted-foreground">
            {hierarchyLevelLabel(depth)}
          </span>
        )}

        {isGroup ? (
          <>
            <span className="text-xs text-muted-foreground">
              {node.children.length} anak
            </span>
            {node.children.length === 1 && (
              <span className="rounded-full bg-amber-50 dark:bg-amber-950/40 px-2.5 py-1 text-xs font-medium text-amber-700 dark:text-amber-300">
                butuh minimal 2 anak
              </span>
            )}
          </>
        ) : (
          <span className="rounded-full bg-muted px-2 py-0.5 text-[11px] text-muted-foreground">
            daun
          </span>
        )}

        {showWeight && (
          <span
            className="rounded-full bg-blue-50 dark:bg-blue-950/40 px-2 py-0.5 text-[11px] font-medium text-blue-700 dark:text-blue-300"
            title={
              isGroup
                ? "Jumlah bobot global kriteria daun di bawah grup ini"
                : 'Bobot global kriteria daun'
            }
          >
            {format(weight * 100, 1)}%
          </span>
        )}

        {editing && (
          <span className="ml-auto flex flex-wrap items-center gap-1">
            <button
              className="rounded border border-input bg-card px-2 py-1 text-xs font-medium text-foreground hover:bg-muted disabled:cursor-not-allowed disabled:opacity-50"
              disabled={disabled || node.children.length >= 10}
              onClick={() => onAdd(node.id)}
              type="button"
            >
              + anak
            </button>
            {parent && (
              <button
                className="rounded border border-red-200 dark:border-red-900 bg-card px-2 py-1 text-xs font-medium text-red-700 dark:text-red-300 hover:bg-red-50 dark:bg-red-950/40 disabled:cursor-not-allowed disabled:opacity-50"
                disabled={disabled}
                onClick={() => {
                  if (
                    node.children.length > 0 &&
                    !window.confirm(
                      `Hapus "${displayLabel}" dan ${node.children.length} kriteria anaknya?`,
                    )
                  ) {
                    return
                  }
                  onRemove(parent.id, node.id)
                }}
                type="button"
              >
                hapus
              </button>
            )}
          </span>
        )}
      </div>

      {isGroup && !isCollapsed && (
        <ul className="ml-4 mt-2 list-none space-y-2 border-l border-border pl-4">
          {node.children.map((child) => (
            <TreeRow
              collapsed={collapsed}
              depth={depth + 1}
              disabled={disabled}
              editing={editing}
              key={child.id}
              node={child}
              onAdd={onAdd}
              onRemove={onRemove}
              onRename={onRename}
              onToggleCollapse={onToggleCollapse}
              parent={node}
              weightsByLabel={weightsByLabel}
            />
          ))}
        </ul>
      )}
    </li>
  )
}

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

type PageStatus = 'checking' | 'ready' | 'error'

function FahpWorkspace({
  sessionId,
  onExpired,
  onValidSession,
}: {
  sessionId: string
  onExpired: () => void
  onValidSession: () => void
}) {
  const [session, setSession] = useState<SessionInfo | null>(null)
  const [result, setResult] = useState<FahpResult | null>(null)
  const [resultSource, setResultSource] = useState<'cached' | 'fresh' | null>(null)
  const [tree, setTree] = useState<TreeNode>(buildDefaultTree)
  const [editing, setEditing] = useState(false)
  const [collapsed, setCollapsed] = useState<Set<string>>(() => new Set())
  const [calculatedSignature, setCalculatedSignature] = useState<string | null>(null)
  const [status, setStatus] = useState<PageStatus>('checking')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    let cancelled = false

    void (async () => {
      try {
        const info = await fetchSessionInfo(sessionId)
        if (cancelled) return

        setSession(info)
        onValidSession()
        setStatus('ready')

        if (!info.stages.fahp) return

        try {
          const cached = await apiRequest<FahpResult>(
            `/api/fahp/result?session_id=${encodeURIComponent(sessionId)}`,
          )
          if (cancelled) return
          setResult(cached)
          setResultSource('cached')
        } catch (loadError: unknown) {
          if (cancelled) return
          const uiError = toUiError(loadError)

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

  const groups = useMemo(() => collectGroups(tree), [tree])
  const liveConsistency = useMemo(() => {
    const map = new Map<string, { cr: number; lambdaMax: number }>()
    for (const node of groups) {
      map.set(node.id, consistencyOf(node.children.length, node.comparisons))
    }
    return map
  }, [groups])
  const allConsistent = groups.every(
    (node) => (liveConsistency.get(node.id)?.cr ?? 0) <= CR_THRESHOLD,
  )
  const validationError = useMemo(() => {
    if (tree.children.length < 2) {
      return 'Hierarki membutuhkan minimal dua kriteria utama agar akar memiliki matriks perbandingan berpasangan.'
    }
    return validateTree(tree)
  }, [tree])
  const leafLabels = useMemo(() => collectLeaves(tree), [tree])
  const matchesVikorDefaults = useMemo(() => isVikorLeafSet(leafLabels), [leafLabels])
  const currentSignature = useMemo(() => JSON.stringify(toPayload(tree)), [tree])
  const treeWeights = useMemo(() => {
    if (!result || resultSource !== 'fresh' || calculatedSignature !== currentSignature) {
      return null
    }
    if (result.criteria_labels.length !== result.vikor_weight_vector.length) {
      return null
    }
    return new Map(
      result.criteria_labels.map((label, index) => [
        label,
        result.vikor_weight_vector[index] ?? 0,
      ]),
    )
  }, [result, resultSource, calculatedSignature, currentSignature])
  const canSubmit = !busy && status === 'ready' && allConsistent && !validationError

  const updateComparison = useCallback((nodeId: string, index: number, value: string) => {
    setTree((current) => updateNode(current, nodeId, (node) => ({
      ...node,
      comparisons: node.comparisons.map((comparison, position) => (
        position === index ? { ...comparison, ...decodeChoice(value) } : comparison
      )),
    })))
    setError('')
  }, [])

  const resetDefaults = useCallback(() => {
    setTree(buildDefaultTree())
    setError('')
  }, [])

  const resetEqual = useCallback(() => {
    setTree((current) => equalTree(current))
    setError('')
  }, [])

  const toggleCollapse = useCallback((id: string) => {
    setCollapsed((current) => {
      const next = new Set(current)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }, [])

  const collapseAll = useCallback(() => {
    setCollapsed(new Set(groups.map((group) => group.id)))
  }, [groups])

  const expandAll = useCallback(() => setCollapsed(new Set()), [])

  const allCollapsed = groups.length > 0 && groups.every((group) => collapsed.has(group.id))

  const addChild = useCallback((nodeId: string) => {
    setCollapsed((current) => {
      if (!current.has(nodeId)) return current
      const next = new Set(current)
      next.delete(nodeId)
      return next
    })
    setTree((current) => {
      const label = uniqueLabel(current, 'Kriteria baru')
      return updateNode(current, nodeId, (node) => {
        const child: TreeNode = { id: nextNodeId(), label, comparisons: [], children: [] }
        const children = [...node.children, child]
        return {
          ...node,
          children,
          comparisons: remapComparisons(node.children, node.comparisons, children),
        }
      })
    })
    setError('')
  }, [])

  const removeChild = useCallback((parentId: string, childId: string) => {
    setTree((current) => updateNode(current, parentId, (parent) => {
      const children = parent.children.filter((child) => child.id !== childId)
      return {
        ...parent,
        children,
        comparisons: remapComparisons(parent.children, parent.comparisons, children),
      }
    }))
    setError('')
  }, [])

  const renameNode = useCallback((nodeId: string, label: string) => {
    const trimmed = label.trim()
    if (!trimmed) return 'Label tidak boleh kosong.'
    if (trimmed.length > 60) return 'Panjang label maksimal 60 karakter.'

    const current = findNode(tree, nodeId)
    if (!current) return 'Kriteria tersebut sudah tidak ada.'
    if (trimmed !== current.label && collectLabels(tree).has(trimmed)) {
      return `Label "${trimmed}" sudah digunakan.`
    }

    setTree((currentTree) => updateNode(currentTree, nodeId, (node) => ({ ...node, label: trimmed })))
    setError('')
    return null
  }, [tree])

  const calculate = useCallback(async () => {
    if (!canSubmit) return

    setBusy(true)
    setError('')
    updatePipelineStep('fahp', 'active')
    const release = beginTask('Menghitung hierarki FAHP…')

    try {
      const data = await apiRequest<FahpResult>(
        `/api/fahp/calculate-hierarchy?session_id=${encodeURIComponent(sessionId)}`,
        { method: 'POST', body: JSON.stringify(toPayload(tree)) },
      )

      if (getCurrentSessionId() !== sessionId) return

      setResult(data)
      setResultSource('fresh')
      setCalculatedSignature(JSON.stringify(toPayload(tree)))
      updatePipelineStep('fahp', 'done')

      window.requestAnimationFrame(() => {
        document.getElementById('fahp-result')?.scrollIntoView({
          behavior: 'smooth',
          block: 'start',
        })
      })
    } catch (calculateError: unknown) {
      if (getCurrentSessionId() !== sessionId) return

      const uiError = toUiError(calculateError)
      updatePipelineStep('fahp', 'error')

      if (isSessionExpired(uiError)) {
        onExpired()
        return
      }

      setError(uiError.message)
    } finally {
      release()
      setBusy(false)
    }
  }, [canSubmit, sessionId, tree, onExpired])

  const resultMatchesVikor = useMemo(
    () => Boolean(result && isVikorLeafSet(result.criteria_labels)),
    [result],
  )

  const rankedWeights = useMemo(() => {
    if (!result) return []
    return result.criteria_labels
      .map((label, index) => ({
        label,
        weight: result.vikor_weight_vector[index] ?? 0,
      }))
      .sort((left, right) => right.weight - left.weight)
  }, [result])

  const consistencyLog = result?.consistency_log ?? {}

  const maxWeight = rankedWeights.reduce((max, entry) => Math.max(max, entry.weight), 0)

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

          <Panel title="Cara bobot hierarki dihitung">
            <p className="text-sm text-muted-foreground">
              Setiap tingkat dibandingkan secara berpasangan dengan skala Saaty 1–9. Solver
              fuzzy LLSM termodifikasi mengekstrak bobot fuzzy, defuzzifikasi CoA mengubahnya
              menjadi bobot lokal crisp, dan bobot global kriteria daun adalah hasil perkalian
              menurun sepanjang pohon. Suatu tingkat diterima hanya jika CR ≤ 0.1.
            </p>
            <p className="mt-2 text-sm text-muted-foreground">
              Formulir dimulai dari hierarki proposal (Tabel 9.2–9.4). Gunakan Ubah hierarki
              untuk mengganti nama, menambah, atau menghapus kriteria. CR di bawah setiap
              matriks perbandingan dihitung ulang secara langsung; server memeriksa ulang
              setiap matriks sebelum menghitung. Pohon tetap berfokus pada struktur dan bobot,
              sehingga CR tidak diulang di setiap simpul.
            </p>
          </Panel>

          <Panel title="Hierarki">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <p className="text-sm text-muted-foreground">
                  Pohon mengikuti bentuk AHP: tujuan → kriteria → subkriteria. Grup adalah
                  kriteria yang memiliki anak; daun adalah kriteria dengan bobot global. Label
                  dikirim apa adanya dan harus unik karena menjadi kunci vektor bobot.
                </p>
                <p className="mt-1 text-xs text-muted-foreground">
                  Nama tampilan dibuat ramah; Ubah hierarki menampilkan label API yang
                  sebenarnya karena label itulah yang menjadi kunci vektor bobot. Mengubah
                  struktur mempertahankan penilaian untuk pasangan yang masih ada. Pasangan baru
                  dimulai dengan nilai sama. Setelah perhitungan baru, setiap simpul menampilkan
                  bobot globalnya; bobot grup adalah jumlah bobot kriteria daun di bawahnya.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  className="inline-flex items-center rounded-md border border-input bg-card px-3 py-2 text-sm font-medium text-foreground hover:bg-muted disabled:cursor-not-allowed disabled:opacity-50"
                  disabled={busy || groups.length === 0}
                  onClick={allCollapsed ? expandAll : collapseAll}
                  type="button"
                >
                  {allCollapsed ? 'Buka semua' : 'Tutup semua'}
                </button>
                <button
                  className="inline-flex items-center rounded-md border border-input bg-card px-3 py-2 text-sm font-medium text-foreground hover:bg-muted disabled:cursor-not-allowed disabled:opacity-50"
                  disabled={busy}
                  onClick={() => setEditing((current) => !current)}
                  type="button"
                >
                  {editing ? 'Selesai mengubah' : 'Ubah hierarki'}
                </button>
              </div>
            </div>

            <ul className="mt-4 list-none space-y-2">
              <TreeRow
                collapsed={collapsed}
                depth={0}
                disabled={busy}
                editing={editing}
                node={tree}
                onAdd={addChild}
                onRemove={removeChild}
                onRename={renameNode}
                onToggleCollapse={toggleCollapse}
                parent={null}
                weightsByLabel={treeWeights}
              />
            </ul>

            {validationError && (
              <p className="mt-3 flex items-start gap-2 rounded-md border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950/40 px-3 py-2 text-sm text-red-700 dark:text-red-300">
                <AlertTriangle aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
                {validationError}
              </p>
            )}

            {!matchesVikorDefaults && (
              <p className="mt-3 flex items-start gap-2 rounded-md border border-amber-200 dark:border-amber-900 bg-amber-50 dark:bg-amber-950/40 px-3 py-2 text-sm text-amber-800 dark:text-amber-200">
                <AlertTriangle aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
                Label daun ini bukan delapan label default. Hasil FAHP tetap valid, tetapi
                matriks keputusan default VIKOR memiliki kolom tetap, sehingga halaman VIKOR
                akan menolak vektor bobot ini kecuali matriks keputusan diubah agar sesuai.
              </p>
            )}
          </Panel>

          <div className="space-y-4">
            <div>
              <h2 className="text-base font-semibold text-foreground">Matriks perbandingan berpasangan</h2>
              <p className="mt-1 text-sm text-muted-foreground">
                Geser ke arah kriteria yang lebih penting. Titik tengah berarti sama penting;
                jarak dari titik tengah adalah intensitas Saaty (1–9). Server menerima arah
                beserta intensitas bilangan bulat, sehingga penilaian 1/3 tidak pernah dibulatkan
                menjadi 1/2.
              </p>
            </div>

            {groups.map((node) => (
              <LevelCard
                comparisons={node.comparisons}
                cr={liveConsistency.get(node.id)?.cr ?? 0}
                criteria={node.children.map((child) => ({
                  label: child.label,
                  display: comparisonLabel(child.label, node.label),
                }))}
                disabled={busy}
                key={node.id}
                onChange={(index, value) => updateComparison(node.id, index, value)}
                source={
                  node.id === 'root'
                    ? 'Tabel 9.2'
                    : node.id === 'Risiko'
                      ? 'Tabel 9.3'
                      : node.id === 'Hubungan'
                        ? 'Tabel 9.4'
                        : undefined
                }
                title={levelTitle(node.id)}
              />
            ))}
          </div>

          <Panel title="Jalankan perhitungan">
            <p className="text-sm text-muted-foreground">
              Perhitungan ini menggantikan hasil FAHP tersimpan untuk sesi ini dan menjadi
              vektor bobot yang dibaca VIKOR.
            </p>

            {validationError ? (
              <p className="mt-3 flex items-start gap-2 rounded-md border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950/40 px-3 py-2 text-sm text-red-700 dark:text-red-300">
                <AlertTriangle aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
                Perbaiki hierarki di atas sebelum menghitung: {validationError}
              </p>
            ) : !allConsistent ? (
              <p className="mt-3 flex items-start gap-2 rounded-md border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950/40 px-3 py-2 text-sm text-red-700 dark:text-red-300">
                <AlertTriangle aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
                Setidaknya satu tingkat melebihi CR 0.1. Perbaiki tingkat yang berwarna merah
                di atas; server akan menolak pengiriman ini.
              </p>
            ) : null}

            <div className="mt-4 flex flex-wrap items-center gap-3">
              <button
                className="inline-flex items-center gap-2 rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800 disabled:cursor-not-allowed disabled:opacity-50"
                disabled={!canSubmit}
                onClick={calculate}
                type="button"
              >
                {busy && <LoaderCircle aria-hidden="true" className="size-4 animate-spin" />}
                {busy
                  ? 'Menghitung…'
                  : result
                    ? 'Hitung ulang bobot FAHP'
                    : 'Hitung bobot FAHP'}
              </button>
              <button
                className="inline-flex items-center rounded-md border border-input bg-card px-3 py-2 text-sm font-medium text-foreground hover:bg-muted"
                disabled={busy}
                onClick={resetDefaults}
                type="button"
              >
                Atur ulang hierarki ke proposal
              </button>
              <button
                className="inline-flex items-center rounded-md border border-input bg-card px-3 py-2 text-sm font-medium text-foreground hover:bg-muted"
                disabled={busy}
                onClick={resetEqual}
                type="button"
              >
                Samakan semua perbandingan
              </button>
            </div>
          </Panel>

          {result && (
            <div className="space-y-4" id="fahp-result">
              <div>
                <h2 className="text-base font-semibold text-foreground">Bobot hasil perhitungan</h2>
                <p className="mt-1 text-sm text-muted-foreground">
                  {resultSource === 'cached'
                    ? 'Dimuat dari hasil tersimpan untuk sesi ini. Hitung ulang untuk menggantinya.'
                    : 'Dihitung dari perbandingan yang dikirim pada proses ini. Mengubah matriks di atas tidak mengubah angka ini sampai Anda menghitung ulang.'}
                </p>
                {resultSource === 'cached' && (
                  <p className="mt-1 text-xs text-muted-foreground">
                    Formulir di atas adalah hierarki proposal. Jika bobot tersimpan berasal dari
                    penilaian yang diubah atau hierarki kustom, input persisnya tidak disimpan,
                    sehingga pohon tidak akan mereproduksinya sampai Anda memasukkan ulang dan
                    menghitung ulang.
                  </p>
                )}
              </div>

              <Panel title="Prioritas bobot kriteria global">
                <p className="mb-3 text-sm text-muted-foreground">
                  Urutan bobot akhir seluruh sub-kriteria yang akan digunakan secara otomatis
                  pada tahap pemeringkatan VIKOR.
                </p>
                <div className="mb-4">
                  <OverallConsistencyBadge levels={Object.values(consistencyLog)} />
                </div>
                <DataTable
                  headers={['Peringkat', 'Kriteria', 'Bobot', 'Proporsi']}
                  rows={rankedWeights.map((entry, index) => [
                    index + 1,
                    criterionLabel(entry.label),
                    <span className="font-mono" key={`weight-${entry.label}`}>
                      {format(entry.weight)}
                    </span>,
                    <div className="flex items-center gap-2" key={`bar-${entry.label}`}>
                      <span className="h-1.5 w-24 overflow-hidden rounded-full bg-muted">
                        <span
                          className="block h-full rounded-full bg-blue-600"
                          style={{ width: `${maxWeight > 0 ? (entry.weight / maxWeight) * 100 : 0}%` }}
                        />
                      </span>
                      <span className="text-xs text-muted-foreground">{format(entry.weight * 100, 2)}%</span>
                    </div>,
                  ])}
                />
                <p className="mt-3 text-sm leading-6 text-muted-foreground">
                  Tabel ini diurutkan dari bobot terbesar. Untuk hierarki default, aplikasi
                  menyusun urutan bobot yang dikirim ke VIKOR secara otomatis, jadi Anda tidak
                  perlu mencocokkan nomor kolom. Bar menunjukkan proporsi terhadap bobot
                  terbesar.
                </p>
              </Panel>

              <CollapsiblePanel
                description="Hanya untuk pemeriksaan teknis. Isi bagian ini tidak perlu diubah untuk hierarki default."
                title="Detail kalkulasi FAHP & uji konsistensi (Lambda maks, CI, CR)"
              >
                <section>
                  <h3 className="mb-2 text-sm font-semibold text-foreground">
                    Konsistensi per tingkat
                  </h3>
                  <DataTable
                    headers={['Tingkat', 'n', 'CR', 'Status', 'Iterasi', 'J akhir']}
                    rows={Object.entries(consistencyLog).map(([level, log]) => [
                      levelTitle(level),
                      log.n,
                      <span
                        className={log.CR <= CR_THRESHOLD ? 'font-mono text-emerald-700 dark:text-emerald-300' : 'font-mono text-red-700 dark:text-red-300'}
                        key={`cr-${level}`}
                      >
                        {format(log.CR)}
                      </span>,
                      log.is_consistent ? 'Konsisten' : 'Tidak konsisten',
                      log.n_iterations,
                      <span className="font-mono" key={`j-${level}`}>{format(log.J_final, 6)}</span>,
                    ])}
                  />
                </section>

                <section>
                  <h3 className="mb-2 text-sm font-semibold text-foreground">
                    Detail kalkulasi vektor bobot
                  </h3>
                  <p className="mb-2 text-sm leading-6 text-muted-foreground">
                    VIKOR membaca bobot dalam urutan berikut. Posisi 1 adalah kolom pertama
                    matriks keputusan. Untuk hierarki default, urutan ini sudah cocok dengan
                    delapan kolom VIKOR; hierarki kustom harus diselaraskan sendiri.
                  </p>
                  <DataTable
                    headers={['Posisi', 'Kriteria']}
                    rows={result.criteria_labels.map((label, index) => [
                      index + 1,
                      criterionLabel(label),
                    ])}
                  />
                </section>

                <section>
                  <h3 className="mb-2 text-sm font-semibold text-foreground">
                    Bobot lokal per tingkat
                  </h3>
                  <div className="rounded-md border border-border bg-muted px-4 py-3 text-sm leading-6 text-foreground">
                  <p>
                    Setiap baris adalah satu kriteria pada tingkat ini. <strong>wL</strong>,{' '}
                    <strong>wM</strong>, dan <strong>wU</strong> adalah batas bawah, tengah, dan
                    atas bobot fuzzy segitiga yang dihasilkan fuzzy LLSM termodifikasi.{' '}
                    <strong>CoA</strong> adalah defuzzifikasi pusat area dari segitiga tersebut:
                    <code className="mx-1 rounded bg-card px-1 py-0.5 text-xs">
                      (wL + wM + wU) / 3
                    </code>
                    . <strong>Ternormalisasi</strong> membagi setiap CoA dengan jumlah CoA pada
                    tingkat yang sama, sehingga bobot lokal ternormalisasi di satu tingkat
                    berjumlah 1.
                  </p>
                  <p className="mt-2">
                    <strong>Urutan input</strong> adalah posisi berbasis 1 pada matriks
                    perbandingan yang dikirim. <strong>Peringkat</strong> diurutkan berdasarkan
                    bobot ternormalisasi, sehingga urutan input dan peringkat bisa berbeda. Bobot
                    global kriteria daun di atas adalah hasil perkalian bobot lokal ternormalisasi
                    ini menurun sepanjang pohon.
                  </p>
                </div>

                  <div className="mt-4 space-y-5">
                    {Object.entries(consistencyLog).map(([level, log]) => (
                      <div key={level}>
                        <h4 className="mb-2 text-sm font-semibold text-foreground">
                          {levelTitle(level)}
                        </h4>
                        <DataTable
                          headers={['Peringkat', 'Urutan input', 'Kriteria', 'wL', 'wM', 'wU', 'CoA', 'Ternormalisasi']}
                          rows={log.weights.map((weight) => [
                            weight.rank,
                            weight.criteria_index + 1,
                            criterionLabel(weight.label),
                            <span className="font-mono" key={`l-${level}-${weight.label}`}>{format(weight.wL)}</span>,
                            <span className="font-mono" key={`m-${level}-${weight.label}`}>{format(weight.wM)}</span>,
                            <span className="font-mono" key={`u-${level}-${weight.label}`}>{format(weight.wU)}</span>,
                            <span className="font-mono" key={`c-${level}-${weight.label}`}>{format(weight.crisp)}</span>,
                            <span className="font-mono" key={`n-${level}-${weight.label}`}>{format(weight.normalized)}</span>,
                          ])}
                        />
                      </div>
                    ))}
                  </div>
                </section>
              </CollapsiblePanel>

              <Panel title="Langkah berikutnya">
                <p className="text-sm text-muted-foreground">
                  Vektor bobot disimpan untuk sesi ini. VIKOR juga memerlukan hasil clustering
                  untuk dataset yang sama; jika Anda belum menjalankan clustering, lakukan itu
                  sebelum memeringkatkan strategi.
                </p>

                {!resultMatchesVikor && (
                  <p className="mt-3 flex items-start gap-2 rounded-md border border-amber-200 dark:border-amber-900 bg-amber-50 dark:bg-amber-950/40 px-3 py-2 text-sm text-amber-800 dark:text-amber-200">
                    <AlertTriangle aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
                    Hasil ini memakai label daun kustom ({result.criteria_labels.join(', ')}).
                    Matriks keputusan default VIKOR memiliki delapan kolom tetap, sehingga halaman
                    peringkat akan menolaknya. Hitung ulang dengan delapan daun proposal agar hasil
                    ini dapat diteruskan.
                  </p>
                )}

                <div className="mt-4 flex flex-wrap gap-3">
                  {resultMatchesVikor && !busy ? (
                    <Link
                      className="inline-flex rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800"
                      to="/vikor"
                    >
                      Lanjut ke VIKOR
                    </Link>
                  ) : (
                    <span
                      aria-disabled="true"
                      className="inline-flex cursor-not-allowed rounded-md bg-muted px-4 py-2 text-sm font-medium text-muted-foreground"
                    >
                      Lanjut ke VIKOR
                    </span>
                  )}
                  <Link
                    className="inline-flex rounded-md border border-input bg-card px-4 py-2 text-sm font-medium text-foreground hover:bg-muted"
                    to="/clustering"
                  >
                    Kembali ke clustering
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

export default function FahpPage() {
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
        title="Pembobotan kriteria (FAHP)"
        description="Tentukan tingkat kepentingan antar kriteria bisnis untuk menyesuaikan prioritas pemilihan strategi pemasaran."
      />

      {sessionId ? (
        <FahpWorkspace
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
            className="mt-4 inline-flex rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800"
            to="/upload"
          >
            Unggah file lagi
          </Link>
        </Panel>
      ) : (
        <Panel title="Tidak ada sesi aktif">
          <p className="text-sm text-muted-foreground">
            Bobot FAHP terikat pada sesi analisis. Unggah file transaksi terlebih dahulu; sesi
            menyimpan data mentah dan semua hasil turunannya.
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
