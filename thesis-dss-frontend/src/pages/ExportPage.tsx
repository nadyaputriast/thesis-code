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
      downloadBlob(blob, `bank-dss-results.${format === 'excel' ? 'xlsx' : 'json'}`)
      updatePipelineStep('export', 'done')
    } catch (downloadError) {
      updatePipelineStep('export', 'error')
      setError(downloadError instanceof Error ? downloadError.message : 'Ekspor gagal.')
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
      setError(saveError instanceof Error ? saveError.message : 'Analisis tidak dapat disimpan.')
    } finally {
      setBusy('')
    }
  }

  return (
    <>
      <PageHeading title="Ekspor & simpan hasil analisis" description="Unduh laporan lengkap rekomendasi strategi pemasaran atau simpan sesi ini ke riwayat perusahaan." />
      {!sessionId && <ErrorNotice message="Unggah data dan selesaikan pipeline sebelum mengekspor atau menyimpan." />}
      {error && <ErrorNotice message={error} />}
      <div className="grid gap-5 lg:grid-cols-2">
        <Panel title="Unduh hasil">
          <p className="mb-4 text-sm text-muted-foreground">Laporan Excel mencakup ringkasan segmen nasabah, prioritas bobot kriteria, peringkat strategi VIKOR per klaster, serta hasil uji stabilitas. Format JSON disediakan untuk kebutuhan integrasi teknis.</p>
          <div className="flex flex-wrap gap-3">
            <button className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:bg-primary-hover disabled:opacity-50" disabled={!sessionId || Boolean(busy)} onClick={() => download('excel')} type="button">
              {busy === 'excel' ? 'Menyiapkan Excel…' : 'Unduh Excel'}
            </button>
            <button className="rounded-md border border-input bg-card px-4 py-2 text-sm font-medium text-foreground hover:bg-muted disabled:opacity-50" disabled={!sessionId || Boolean(busy)} onClick={() => download('json')} type="button">
              {busy === 'json' ? 'Menyiapkan JSON…' : 'Unduh JSON'}
            </button>
          </div>
        </Panel>
        <Panel title="Simpan ke riwayat analisis">
          <form className="space-y-4" onSubmit={saveAnalysis}>
            <Field label="Catatan (opsional)" onChange={(event) => setNotes(event.target.value)} placeholder="Jelaskan proses analisis ini" value={notes} />
            <button className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:bg-primary-hover disabled:opacity-50" disabled={!sessionId || Boolean(busy)} type="submit">
              {busy === 'save' ? 'Menyimpan…' : 'Simpan analisis'}
            </button>
          </form>
          {saved && <p className="mt-3 rounded-md bg-success/10 p-3 text-sm text-success-foreground">{saved.message}</p>}
        </Panel>
      </div>
    </>
  )
}
