import { useEffect, useState } from 'react'
import { apiRequest } from '@/lib/api'
import { DataTable, ErrorNotice, PageHeading, Panel } from '@/components/common/WorkflowUI'

type RunSummary = {
  run_id: string
  company_name: string
  notes: string | null
  saved_at: string
  n_customers: number | null
  winning_model: string | null
  winning_k: number | null
  winning_silhouette: number | null
}

type RunDetail = {
  run: RunSummary & { company_id: number }
  clusters: Record<string, unknown>[]
  rankings: Record<string, unknown>[]
  fahp_weights: Record<string, unknown>[]
}

export default function HistoryPage() {
  const [runs, setRuns] = useState<RunSummary[]>([])
  const [detail, setDetail] = useState<RunDetail | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function loadRuns() {
    setBusy(true)
    try {
      const data = await apiRequest<{ total: number; runs: RunSummary[] }>('/api/analysis/runs')
      setRuns(data.runs)
      setError('')
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : 'Unable to load analysis history.')
    } finally {
      setBusy(false)
    }
  }

  useEffect(() => {
    let mounted = true
    apiRequest<{ total: number; runs: RunSummary[] }>('/api/analysis/runs')
      .then((data) => { if (mounted) setRuns(data.runs) })
      .catch((loadError: unknown) => {
        if (mounted) setError(loadError instanceof Error ? loadError.message : 'Unable to load analysis history.')
      })
    return () => { mounted = false }
  }, [])

  async function viewRun(runId: string) {
    setError('')
    try {
      setDetail(await apiRequest<RunDetail>(`/api/analysis/runs/${encodeURIComponent(runId)}`))
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : 'Unable to load this run.')
    }
  }

  async function deleteRun(runId: string) {
    if (!window.confirm(`Delete analysis run ${runId}? This cannot be undone.`)) return
    setError('')
    try {
      await apiRequest(`/api/analysis/runs/${encodeURIComponent(runId)}`, { method: 'DELETE' })
      if (detail?.run.run_id === runId) setDetail(null)
      await loadRuns()
    } catch (deleteError) {
      setError(deleteError instanceof Error ? deleteError.message : 'Unable to delete this run.')
    }
  }

  return (
    <>
      <PageHeading title="Analysis history" description="Review and manage saved analyses for your company.">
        <button className="rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-700 hover:bg-slate-50" disabled={busy} onClick={() => void loadRuns()} type="button">
          {busy ? 'Refreshing…' : 'Refresh'}
        </button>
      </PageHeading>
      {error && <ErrorNotice message={error} />}
      <Panel title={`Saved runs · ${runs.length}`}>
        <DataTable
          headers={['Run ID', 'Saved', 'Model', 'Clusters', 'Customers', 'Notes', 'Actions']}
          rows={runs.map((run) => [
            <span className="font-mono" key="id">{run.run_id}</span>,
            new Date(run.saved_at).toLocaleString(),
            run.winning_model ?? '—',
            run.winning_k == null ? '—' : <span className="font-mono" key="k">{run.winning_k}</span>,
            run.n_customers == null ? '—' : <span className="font-mono" key="customers">{run.n_customers}</span>,
            run.notes || '—',
            <span className="flex gap-3" key="actions">
              <button className="text-blue-700 hover:underline" onClick={() => void viewRun(run.run_id)} type="button">View</button>
              <button className="text-red-700 hover:underline" onClick={() => void deleteRun(run.run_id)} type="button">Delete</button>
            </span>,
          ])}
        />
      </Panel>
      {detail && (
        <div className="mt-5 space-y-5">
          <Panel title={`Run details · ${detail.run.run_id}`}>
            <dl className="grid gap-4 sm:grid-cols-3">
              <div><dt className="text-xs text-slate-500">Silhouette</dt><dd className="font-mono">{detail.run.winning_silhouette?.toFixed(4) ?? '—'}</dd></div>
              <div><dt className="text-xs text-slate-500">Saved notes</dt><dd>{detail.run.notes || '—'}</dd></div>
              <div><dt className="text-xs text-slate-500">Clusters captured</dt><dd className="font-mono">{detail.clusters.length}</dd></div>
            </dl>
          </Panel>
          <Panel title="Saved strategy rankings">
            <DataTable
              headers={['Cluster', 'Rank', 'Strategy', 'Q score']}
              rows={detail.rankings.map((item) => [
                String(Number(item.cluster_index) + 1),
                String(item.rank ?? '—'),
                String(item.strategy_label ?? '—'),
                typeof item.q_modified === 'number' ? item.q_modified.toFixed(4) : '—',
              ])}
            />
          </Panel>
        </div>
      )}
    </>
  )
}
