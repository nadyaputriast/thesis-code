import { useState } from 'react'
import { Link } from 'react-router-dom'
import { apiRequest, getCurrentSessionId, updatePipelineStep, type VikorResult } from '@/lib/api'
import { DataTable, ErrorNotice, PageHeading, Panel } from '@/components/common/WorkflowUI'

export default function VikorPage() {
  const sessionId = getCurrentSessionId()
  const [result, setResult] = useState<VikorResult | null>(() => {
    const raw = localStorage.getItem('vikor-result')
    if (!raw) return null
    try { return JSON.parse(raw) as VikorResult } catch { return null }
  })
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function calculateRanking() {
    if (!sessionId) return
    setBusy(true)
    setError('')
    updatePipelineStep('vikor', 'active')
    try {
      const data = await apiRequest<VikorResult>(
        `/api/vikor/calculate?session_id=${encodeURIComponent(sessionId)}`,
        { method: 'POST', body: JSON.stringify(null) },
      )
      setResult(data)
      localStorage.setItem('vikor-result', JSON.stringify(data))
      updatePipelineStep('vikor', 'done')
    } catch (calculateError) {
      updatePipelineStep('vikor', 'error')
      setError(calculateError instanceof Error ? calculateError.message : 'VIKOR ranking failed.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <>
      <PageHeading title="VIKOR ranking" description="Rank marketing strategies for each customer segment using FAHP weights." />
      {!sessionId && <ErrorNotice message="Start a pipeline session and complete clustering and FAHP first." />}
      {error && <ErrorNotice message={error} />}
      <Panel title="Modified VIKOR analysis">
        <p className="mb-4 text-sm text-slate-600">Uses the stored clustering centroids, FAHP weights, and the thesis decision matrix. Rankings are calculated separately for each cluster.</p>
        <button className="rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800 disabled:opacity-50" disabled={!sessionId || busy} onClick={calculateRanking} type="button">
          {busy ? 'Calculating rankings…' : result ? 'Recalculate VIKOR ranking' : 'Calculate rankings'}
        </button>
      </Panel>
      {result?.cluster_evaluations.map((cluster) => (
        <Panel key={cluster.cluster_index} title={`Cluster ${cluster.cluster_index + 1} recommendations`}>
          <DataTable
            headers={['Rank', 'Marketing strategy', 'Q score', 'Compromise']}
            rows={cluster.recommended_ranking.map((item) => [
              <span className="font-mono" key="rank">{item.rank}</span>,
              item.alternative_label ?? 'Unnamed strategy',
              <span className="font-mono" key="q">{Number(item.Q).toFixed(4)}</span>,
              item.is_valid_compromise ? 'Valid' : '—',
            ])}
          />
          <p className="mt-3 text-xs text-slate-500">
            Sensitivity robustness: {cluster.sensitivity_analysis.trs_full_percent.toFixed(1)}% full ranking · {cluster.sensitivity_analysis.trs_unique_percent.toFixed(1)}% top strategy.
          </p>
        </Panel>
      ))}
      {result && <Link className="mt-5 inline-flex rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800" to="/sensitivity">Review sensitivity</Link>}
    </>
  )
}
