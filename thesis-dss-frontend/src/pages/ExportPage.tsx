import { useState, type FormEvent } from 'react'
import { apiDownload, apiRequest, getCurrentSessionId, updatePipelineStep } from '@/lib/api'
import { ErrorNotice, Field, PageHeading, Panel } from '@/components/common/WorkflowUI'

type SaveResult = { run_id: string; message: string }

function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  anchor.click()
  URL.revokeObjectURL(url)
}

export default function ExportPage() {
  const sessionId = getCurrentSessionId()
  const [notes, setNotes] = useState('')
  const [saved, setSaved] = useState<SaveResult | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState('')

  async function download(format: 'excel' | 'json') {
    if (!sessionId) return
    setBusy(format)
    setError('')
    try {
      const blob = await apiDownload(`/api/export/${format}?session_id=${encodeURIComponent(sessionId)}`)
      downloadBlob(blob, `thesis-dss-export-${sessionId}.${format === 'excel' ? 'xlsx' : 'json'}`)
      updatePipelineStep('export', 'done')
    } catch (downloadError) {
      updatePipelineStep('export', 'error')
      setError(downloadError instanceof Error ? downloadError.message : 'Export failed.')
    } finally {
      setBusy('')
    }
  }

  async function saveAnalysis(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!sessionId) return
    setBusy('save')
    setError('')
    try {
      const query = new URLSearchParams({ session_id: sessionId })
      if (notes.trim()) query.set('notes', notes.trim())
      const data = await apiRequest<SaveResult>(`/api/analysis/save?${query}`, { method: 'POST' })
      setSaved(data)
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : 'Unable to save analysis.')
    } finally {
      setBusy('')
    }
  }

  return (
    <>
      <PageHeading title="Export and save" description="Download a report or save the completed analysis to your company history." />
      {!sessionId && <ErrorNotice message="Upload data and complete the pipeline before exporting or saving." />}
      {error && <ErrorNotice message={error} />}
      <div className="grid gap-5 lg:grid-cols-2">
        <Panel title="Download results">
          <p className="mb-4 text-sm text-slate-600">Exports include the full pipeline results for this session. Complete clustering, FAHP, and VIKOR first.</p>
          <div className="flex flex-wrap gap-3">
            <button className="rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800 disabled:opacity-50" disabled={!sessionId || Boolean(busy)} onClick={() => download('excel')} type="button">
              {busy === 'excel' ? 'Preparing Excel…' : 'Download Excel'}
            </button>
            <button className="rounded-md border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50" disabled={!sessionId || Boolean(busy)} onClick={() => download('json')} type="button">
              {busy === 'json' ? 'Preparing JSON…' : 'Download JSON'}
            </button>
          </div>
        </Panel>
        <Panel title="Save to analysis history">
          <form className="space-y-4" onSubmit={saveAnalysis}>
            <Field label="Notes (optional)" onChange={(event) => setNotes(event.target.value)} placeholder="Describe this analysis run" value={notes} />
            <button className="rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800 disabled:opacity-50" disabled={!sessionId || Boolean(busy)} type="submit">
              {busy === 'save' ? 'Saving…' : 'Save analysis'}
            </button>
          </form>
          {saved && <p className="mt-3 rounded-md bg-green-50 p-3 text-sm text-green-800">{saved.message}</p>}
        </Panel>
      </div>
    </>
  )
}
