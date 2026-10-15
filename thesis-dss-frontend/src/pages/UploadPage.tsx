import { useState, type FormEvent } from 'react'
import { useNavigate } from 'react-router-dom'
import { apiRequest, resetPipelineProgress, setSessionId, updatePipelineStep, type UploadResult } from '@/lib/api'
import { ErrorNotice, Field, PageHeading, Panel, SubmitButton, DataTable } from '@/components/common/WorkflowUI'

export default function UploadPage() {
  const navigate = useNavigate()
  const [file, setFile] = useState<File | null>(null)
  const [customerIdField, setCustomerIdField] = useState('Customer ID')
  const [dateField, setDateField] = useState('Transaction Date')
  const [amountField, setAmountField] = useState('Transaction Amount')
  const [transactionIdField, setTransactionIdField] = useState('')
  const [result, setResult] = useState<UploadResult | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!file) {
      setError('Choose a CSV or Excel transaction file.')
      return
    }
    setBusy(true)
    setError('')
    updatePipelineStep('upload', 'active')
    try {
      const body = new FormData()
      body.set('file', file)
      body.set('customer_id_field', customerIdField.trim())
      body.set('date_field', dateField.trim())
      body.set('amount_field', amountField.trim())
      if (transactionIdField.trim()) body.set('transaction_id_field', transactionIdField.trim())
      const uploaded = await apiRequest<UploadResult>('/api/upload', { method: 'POST', body })
      setSessionId(uploaded.session_id)
      for (const key of ['clustering-result', 'fahp-result', 'vikor-result']) {
        localStorage.removeItem(key)
      }
      resetPipelineProgress()
      updatePipelineStep('upload', 'done')
      setResult(uploaded)
    } catch (submitError) {
      updatePipelineStep('upload', 'error')
      setError(submitError instanceof Error ? submitError.message : 'Upload failed.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <>
      <PageHeading title="Upload transactions" description="Start a new analysis session with a transaction CSV or Excel file. Maximum file size: 50 MB." />
      {error && <ErrorNotice message={error} />}
      <Panel title="File and column mapping">
        <form className="space-y-4" onSubmit={submit}>
          <label className="block space-y-1.5 text-sm font-medium text-slate-700">
            Transaction file
            <input
              accept=".csv,.xlsx,.xls"
              className="block w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm file:mr-3 file:rounded file:border-0 file:bg-slate-100 file:px-3 file:py-1.5 file:text-sm file:font-medium"
              onChange={(event) => setFile(event.target.files?.[0] ?? null)}
              required
              type="file"
            />
          </label>
          <div className="grid gap-4 sm:grid-cols-2">
            <Field label="Customer ID column" onChange={(event) => setCustomerIdField(event.target.value)} required value={customerIdField} />
            <Field label="Transaction date column" onChange={(event) => setDateField(event.target.value)} required value={dateField} />
            <Field label="Transaction amount column" onChange={(event) => setAmountField(event.target.value)} required value={amountField} />
            <Field label="Transaction ID column (optional)" onChange={(event) => setTransactionIdField(event.target.value)} value={transactionIdField} />
          </div>
          <p className="text-xs text-slate-500">Enter the column headers exactly as they appear in your file. A minimum of 10 customers is needed for clustering.</p>
          <SubmitButton busy={busy}>Upload and preview</SubmitButton>
        </form>
      </Panel>

      {result && (
        <div className="mt-5 space-y-5">
          <Panel title="Upload summary">
            <dl className="grid gap-4 sm:grid-cols-3">
              <div><dt className="text-xs text-slate-500">Rows</dt><dd className="font-mono text-lg">{result.n_rows}</dd></div>
              <div><dt className="text-xs text-slate-500">Columns</dt><dd className="font-mono text-lg">{result.n_columns}</dd></div>
              <div><dt className="text-xs text-slate-500">Session ID</dt><dd className="truncate font-mono text-sm">{result.session_id}</dd></div>
            </dl>
            <p className="mt-3 text-xs text-slate-500">Columns found: {result.columns.join(', ')}</p>
          </Panel>
          <Panel title="Data preview">
            <DataTable
              headers={result.columns}
              rows={result.preview.map((row) => result.columns.map((column) => String(row[column] ?? '')))}
            />
          </Panel>
          <button className="rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800" onClick={() => navigate('/clustering')} type="button">
            Continue to clustering
          </button>
        </div>
      )}
    </>
  )
}
