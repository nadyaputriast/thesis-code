import { useState } from 'react'
import { Link } from 'react-router-dom'
import { apiRequest, getCurrentSessionId, updatePipelineStep, type FahpResult } from '@/lib/api'
import { DataTable, ErrorNotice, PageHeading, Panel } from '@/components/common/WorkflowUI'

export default function FahpPage() {
  const sessionId = getCurrentSessionId()
  const [result, setResult] = useState<FahpResult | null>(() => {
    const raw = localStorage.getItem('fahp-result')
    if (!raw) return null
    try { return JSON.parse(raw) as FahpResult } catch { return null }
  })
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function calculateWeights() {
    if (!sessionId) return
    setBusy(true)
    setError('')
    updatePipelineStep('fahp', 'active')
    try {
      const data = await apiRequest<FahpResult>(
        `/api/fahp/calculate-hierarchy?session_id=${encodeURIComponent(sessionId)}`,
        { method: 'POST', body: JSON.stringify(null) },
      )
      setResult(data)
      localStorage.setItem('fahp-result', JSON.stringify(data))
      updatePipelineStep('fahp', 'done')
    } catch (calculateError) {
      updatePipelineStep('fahp', 'error')
      setError(calculateError instanceof Error ? calculateError.message : 'FAHP calculation failed.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <>
      <PageHeading title="FAHP weighting" description="Calculate hierarchical criterion weights using the thesis default pairwise matrices." />
      {!sessionId && <ErrorNotice message="Upload and cluster a dataset before calculating FAHP weights." />}
      {error && <ErrorNotice message={error} />}
      <Panel title="Hierarchical criteria">
        <p className="mb-4 text-sm text-slate-600">The calculation uses the configured literature-based hierarchy for the eight VIKOR leaf criteria. Results are checked and normalized by the backend.</p>
        <button className="rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800 disabled:opacity-50" disabled={!sessionId || busy} onClick={calculateWeights} type="button">
          {busy ? 'Calculating weights…' : result ? 'Recalculate FAHP weights' : 'Calculate FAHP weights'}
        </button>
      </Panel>
      {result && (
        <div className="mt-5 space-y-5">
          <Panel title="Global criterion weights">
            <DataTable
              headers={['Criterion', 'Weight']}
              rows={result.criteria_labels.map((label) => [
                label.replaceAll('_', ' '),
                <span className="font-mono" key={label}>{(result.weights_dict[label] ?? 0).toFixed(6)}</span>,
              ])}
            />
          </Panel>
          <p className="text-xs text-slate-500">Weights are ordered for VIKOR and sum to {result.vikor_weight_vector.reduce((sum, weight) => sum + weight, 0).toFixed(6)}.</p>
          <Link className="inline-flex rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800" to="/vikor">Continue to VIKOR</Link>
        </div>
      )}
    </>
  )
}
