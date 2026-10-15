import { useState, type FormEvent } from 'react'
import { apiRequest, getCurrentSessionId, updatePipelineStep, type SensitivityResult, type VikorResult } from '@/lib/api'
import { DataTable, ErrorNotice, Field, PageHeading, Panel } from '@/components/common/WorkflowUI'

export default function SensitivityPage() {
  const sessionId = getCurrentSessionId()
  const [cluster, setCluster] = useState('0')
  const [result, setResult] = useState<SensitivityResult | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  let clusterCount = 0
  try {
    const clustering = localStorage.getItem('clustering-result')
    if (clustering) clusterCount = (JSON.parse(clustering) as { winning_k?: number }).winning_k ?? 0
  } catch { clusterCount = 0 }
  if (!clusterCount) {
    try {
      const vikor = localStorage.getItem('vikor-result')
      if (vikor) clusterCount = (JSON.parse(vikor) as VikorResult).total_clusters
    } catch { clusterCount = 0 }
  }

  async function loadReport(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!sessionId) return
    setBusy(true)
    setError('')
    updatePipelineStep('sensitivity', 'active')
    try {
      const query = new URLSearchParams({ session_id: sessionId, cluster_index: cluster })
      const data = await apiRequest<SensitivityResult>(`/api/sensitivity/report?${query}`)
      setResult(data)
      updatePipelineStep('sensitivity', 'done')
    } catch (loadError) {
      updatePipelineStep('sensitivity', 'error')
      setError(loadError instanceof Error ? loadError.message : 'Unable to load sensitivity report.')
    } finally {
      setBusy(false)
    }
  }

  const heatmapRows = result
    ? result.v_values.map((v) => [
        <span className="font-mono" key="v">{v.toFixed(1)}</span>,
        ...result.beta_values.map((beta) => {
          const cell = result.cells.find((item) => item.v === v && item.beta === beta)
          return cell
            ? <span className={`font-mono ${cell.top_stable ? 'text-green-700' : 'text-slate-500'}`} key={`${v}-${beta}`} title={`Top strategy ${cell.top_rank_alternative}; rho ${cell.spearman_rho.toFixed(3)}`}>{cell.top_stable ? '●' : '○'}</span>
            : '—'
        }),
      ])
    : []

  return (
    <>
      <PageHeading title="Sensitivity analysis" description="Inspect stability across the backend’s v and beta parameter sweep." />
      {!sessionId && <ErrorNotice message="Start a pipeline session and run VIKOR before requesting sensitivity reports." />}
      {error && <ErrorNotice message={error} />}
      <Panel title="Select customer segment">
        <form className="flex flex-wrap items-end gap-3" onSubmit={loadReport}>
          <Field
            label="Cluster index"
            max={clusterCount ? clusterCount - 1 : undefined}
            min={0}
            onChange={(event) => setCluster(event.target.value)}
            type="number"
            value={cluster}
          />
          <button className="h-10 rounded-md bg-blue-700 px-4 text-sm font-medium text-white hover:bg-blue-800 disabled:opacity-50" disabled={!sessionId || busy} type="submit">
            {busy ? 'Loading…' : 'Load report'}
          </button>
        </form>
        {clusterCount > 0 && <p className="mt-2 text-xs text-slate-500">Available clusters: 0–{clusterCount - 1}</p>}
      </Panel>
      {result && (
        <div className="mt-5 space-y-5">
          <Panel title={`Stability summary · cluster ${cluster}`}>
            <dl className="grid gap-4 sm:grid-cols-4">
              <div><dt className="text-xs text-slate-500">Full ranking stability</dt><dd className="font-mono text-lg">{result.trs_full_percent.toFixed(1)}%</dd></div>
              <div><dt className="text-xs text-slate-500">Top strategy stability</dt><dd className="font-mono text-lg">{result.trs_unique_percent.toFixed(1)}%</dd></div>
              <div><dt className="text-xs text-slate-500">Baseline v</dt><dd className="font-mono">{result.baseline_v.toFixed(2)}</dd></div>
              <div><dt className="text-xs text-slate-500">Baseline beta</dt><dd className="font-mono">{result.baseline_beta.toFixed(2)}</dd></div>
            </dl>
          </Panel>
          <Panel title="Top strategy stability across v × beta">
            <p className="mb-3 text-xs text-slate-500">● Top-ranked strategy matches the baseline · ○ Different top-ranked strategy. Hover a cell for ranking index and Spearman correlation.</p>
            <div className="overflow-x-auto">
              <DataTable headers={['v / beta', ...result.beta_values.map((value) => value.toFixed(1))]} rows={heatmapRows} />
            </div>
          </Panel>
        </div>
      )}
    </>
  )
}
