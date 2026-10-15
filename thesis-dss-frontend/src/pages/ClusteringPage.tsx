import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { ApiError, apiRequest, getCurrentSessionId, updatePipelineStep, type ClusteringResult } from '@/lib/api'
import { DataTable, ErrorNotice, PageHeading, Panel } from '@/components/common/WorkflowUI'

export default function ClusteringPage() {
  const sessionId = getCurrentSessionId()
  const [result, setResult] = useState<ClusteringResult | null>(() => {
    const raw = localStorage.getItem('clustering-result')
    if (!raw) return null
    try { return JSON.parse(raw) as ClusteringResult } catch { return null }
  })
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (!sessionId) return
    let mounted = true
    apiRequest<ClusteringResult>(`/api/clustering/result?session_id=${encodeURIComponent(sessionId)}`)
      .then((data) => {
        if (!mounted) return
        setResult(data)
        localStorage.setItem('clustering-result', JSON.stringify(data))
      })
      .catch((loadError: unknown) => {
        if (mounted && loadError instanceof ApiError && loadError.status !== 404) {
          setError(loadError.message)
        }
      })
    return () => { mounted = false }
  }, [sessionId])

  async function runClustering() {
    if (!sessionId) return
    setBusy(true)
    setError('')
    updatePipelineStep('clustering', 'active')
    try {
      const data = await apiRequest<ClusteringResult>(`/api/clustering/compare?session_id=${encodeURIComponent(sessionId)}`, { method: 'POST' })
      setResult(data)
      localStorage.setItem('clustering-result', JSON.stringify(data))
      updatePipelineStep('clustering', 'done')
    } catch (runError) {
      updatePipelineStep('clustering', 'error')
      setError(runError instanceof Error ? runError.message : 'Clustering failed.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <>
      <PageHeading title="Clustering" description="Compare RFM and LRFM customer segments using K-Means++." />
      {!sessionId && <ErrorNotice message="Upload a transaction file before running clustering." />}
      {error && <ErrorNotice message={error} />}
      <Panel title="RFM vs LRFM comparison">
        <p className="mb-4 text-sm text-slate-600">The backend cleans the transaction records, selects the optimal number of clusters, and compares both feature models using silhouette score.</p>
        <button
          className="rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800 disabled:opacity-50"
          disabled={!sessionId || busy}
          onClick={runClustering}
          type="button"
        >
          {busy ? 'Comparing models…' : 'Run clustering comparison'}
        </button>
      </Panel>
      {result && (
        <div className="mt-5 space-y-5">
          <Panel title="Winning model">
            <dl className="grid gap-4 sm:grid-cols-3">
              <div><dt className="text-xs text-slate-500">Feature model</dt><dd className="mt-1 font-semibold">{result.winning_model}</dd></div>
              <div><dt className="text-xs text-slate-500">Clusters</dt><dd className="mt-1 font-mono text-lg">{result.winning_k}</dd></div>
              <div><dt className="text-xs text-slate-500">Silhouette score</dt><dd className="mt-1 font-mono text-lg">{result.winning_silhouette_score.toFixed(4)}</dd></div>
            </dl>
          </Panel>
          <Panel title="Model comparison">
            <DataTable
              headers={['Model', 'Optimal k', 'Silhouette', 'WCSS']}
              rows={[
                ['RFM', String(result.rfm_details.optimal_k), result.rfm_details.silhouette_score.toFixed(4), result.rfm_details.wcss.toFixed(2)],
                ['LRFM', String(result.lrfm_details.optimal_k), result.lrfm_details.silhouette_score.toFixed(4), result.lrfm_details.wcss.toFixed(2)],
              ]}
            />
          </Panel>
          <Panel title="Cleaning report">
            <DataTable headers={['Records missing required values', 'Non-numeric amounts', 'Non-positive amounts', 'Duplicates removed']} rows={[[
              String(result.cleaning_report.missing_required ?? 0),
              String(result.cleaning_report.non_numeric ?? 0),
              String(result.cleaning_report.non_positive ?? 0),
              String(result.cleaning_report.duplicates ?? 0),
            ]]} />
          </Panel>
          <Link className="inline-flex rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800" to="/fahp">Continue to FAHP</Link>
        </div>
      )}
    </>
  )
}
