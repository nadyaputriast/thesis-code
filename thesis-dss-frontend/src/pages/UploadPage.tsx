import { useRef, useState, type ChangeEvent, type FormEvent } from 'react'
import { useNavigate } from 'react-router-dom'
import { LoaderCircle } from 'lucide-react'
import { Button } from '@/components/ui/button'
import {
  ApiError,
  apiRequest,
  resetPipelineProgress,
  setSessionId,
  updatePipelineStep,
  type ColumnProfile,
  type UploadInspectResult,
  type UploadResult,
} from '@/lib/api'
import {
  CollapsiblePanel,
  DataTable,
  ErrorNotice,
  PageHeading,
} from '@/components/common/WorkflowUI'
import { useUploadWorkflow } from '@/components/layout/uploadWorkflow'
import { beginTask } from '@/lib/busy'

type UiError = { message: string; code: string | null }

function toUiError(error: unknown): UiError {
  if (error instanceof ApiError) return { message: error.message, code: error.code }
  if (error instanceof Error) return { message: error.message, code: null }
  return { message: 'Terjadi kesalahan tak terduga. Coba lagi.', code: null }
}

function formatInt(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '—'
  return value.toLocaleString('id-ID')
}

/** parse_rate / valid_rate arrive as 0..1, already-normalised fractions. */
function formatRate(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '—'
  if (value >= 0.9995) return '100%'
  return `${(value * 100).toFixed(1)}%`
}

/** ColumnProfile.null_percent is already 0..100. */
function formatNullPercent(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value) || value === 0) return '—'
  return `${value.toFixed(1)}%`
}

const ROLE_LABELS = {
  customerIdField: 'ID Pelanggan',
  dateField: 'Tanggal transaksi',
  amountField: 'Jumlah',
  transactionIdField: 'ID Transaksi',
  transactionTypeField: 'Tipe Transaksi',
} as const

const LOOKS_LIKE_LABELS: Record<ColumnProfile['looks_like'], string> = {
  date: 'tanggal',
  number: 'angka',
  text: 'teks',
}

/** Business-friendly labels for the quality table; the dtype stays as a subtitle. */
const DATA_TYPE_LABELS: Record<ColumnProfile['looks_like'], string> = {
  date: 'Tanggal',
  number: 'Angka',
  text: 'Teks',
}

/** Read a mapped column name from the response, falling back only when the key is absent. */
function readMappingField(mapping: Record<string, unknown>, key: string, fallback: string): string {
  if (!Object.prototype.hasOwnProperty.call(mapping, key)) return fallback
  const value = mapping[key]
  return typeof value === 'string' ? value : ''
}

/**
 * The backend reports `transaction_type_values` as a list, but the form can
 * send a comma-separated string. Accept both so the preview filter always
 * matches what was actually submitted.
 */
function splitTypeValues(value: unknown): string[] {
  if (Array.isArray(value)) {
    return value.map((item) => String(item).trim()).filter(Boolean)
  }
  if (typeof value === 'string') {
    return value.split(',').map((item) => item.trim()).filter(Boolean)
  }
  return []
}

function matchesTransactionType(
  row: Record<string, unknown>,
  field: string,
  values: string[],
): boolean {
  if (!field || values.length === 0) return true
  const raw = row[field]
  if (raw == null) return false
  const cell = String(raw).trim().toLowerCase()
  return values.some((value) => value.toLowerCase() === cell)
}

function ColumnSelect({
  label,
  columns,
  profiles,
  value,
  onChange,
  hint,
}: {
  label: string
  columns: string[]
  profiles: ColumnProfile[]
  value: string
  onChange: (value: string) => void
  hint: string
}) {
  const profile = profiles.find((item) => item.name === value)

  return (
    <label className="block space-y-1.5 text-sm font-medium text-foreground">
      <span>{label}</span>
      <select
        className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm font-normal text-foreground outline-none focus:border-ring focus:ring-2 focus:ring-ring/20"
        onChange={(event) => onChange(event.target.value)}
        value={value}
      >
        <option value="">Pilih kolom</option>
        {columns.map((column) => (
          <option key={column} value={column}>{column}</option>
        ))}
      </select>
      <span className="block text-xs font-normal leading-5 text-muted-foreground">
        {value && !profile ? 'Kolom ini tidak ada di file yang dibaca. Baca ulang file.' : hint}
        {profile && (
          <>
            {' '}
            · {LOOKS_LIKE_LABELS[profile.looks_like]}, {formatInt(profile.unique)} unik,{' '}
            {formatRate(profile.parse_rate)} dapat diurai
            {profile.null_percent > 0 ? `, ${formatNullPercent(profile.null_percent)} kosong` : ''}
          </>
        )}
      </span>
    </label>
  )
}

function Warnings({ items }: { items: string[] }) {
  if (items.length === 0) return null

  return (
    <ul className="space-y-1 rounded-md border border-warning/30 bg-warning/10 px-3 py-2 text-sm text-warning-foreground">
      {items.map((item) => (
        <li key={item}>{item}</li>
      ))}
    </ul>
  )
}

export default function UploadPage() {
  const navigate = useNavigate()
  const [workflow, setWorkflow] = useUploadWorkflow()
  const {
    file,
    inspect,
    result,
    customerIdField,
    dateField,
    amountField,
    transactionIdField,
    transactionTypeField,
    transactionTypeValue,
    dateFormat,
  } = workflow

  const [error, setError] = useState<UiError | null>(null)
  const [inspectBusy, setInspectBusy] = useState(false)
  const [uploadBusy, setUploadBusy] = useState(false)

  // Monotonic token: selecting file B while file A is still parsing must not
  // let A's response overwrite B's mapping.
  const inspectToken = useRef(0)
  /** staging_id already consumed by a successful POST /api/upload. */
  const consumedStaging = useRef<string | null>(null)

  async function inspectFile(selected: File): Promise<UploadInspectResult> {
    const body = new FormData()
    body.set('file', selected)
    return apiRequest<UploadInspectResult>('/api/upload/inspect', { method: 'POST', body })
  }

  async function runInspect(selected: File) {
    const token = ++inspectToken.current
    setInspectBusy(true)
    setError(null)
    const release = beginTask('Membaca file yang diunggah…')

    try {
      const parsed = await inspectFile(selected)
      if (token !== inspectToken.current) return

      const suggestion = parsed.suggested_mapping
      const typeField = suggestion.transaction_type_field ?? ''
      const typeValues = parsed.transaction_type_values ?? []
      // The thesis pipeline analyses Purchase rows only. Prefill that when the
      // file actually contains the value; otherwise leave the filter off and
      // let the user pick explicitly (a silent fallback to whatever value
      // happens to be first would analyse the wrong rows).
      const defaultTypeValue = typeField
        ? typeValues.includes('Purchase')
          ? 'Purchase'
          : (typeValues[0] ?? '')
        : ''

      setWorkflow((current) => ({
        ...current,
        file: selected,
        inspect: parsed,
        result: null,
        customerIdField: suggestion.customer_id_field ?? '',
        dateField: suggestion.date_field ?? '',
        amountField: suggestion.amount_field ?? '',
        transactionIdField: suggestion.transaction_id_field ?? '',
        transactionTypeField: typeField,
        transactionTypeValue: defaultTypeValue,
        // An ambiguous file (both DD/MM and MM/DD parse) must not lock in the
        // server's guess silently; leave it on auto and let the user decide.
        dateFormat:
          parsed.date_format_detected && !parsed.date_format_ambiguous
            ? parsed.date_format_detected
            : 'auto',
      }))
    } catch (inspectError: unknown) {
      if (token !== inspectToken.current) return
      setError(toUiError(inspectError))
      setWorkflow((current) => ({ ...current, file: selected, inspect: null, result: null }))
    } finally {
      release()
      if (token === inspectToken.current) setInspectBusy(false)
    }
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const selected = event.target.files?.[0] ?? null
    // Allows re-selecting the same file, which does not fire `change` otherwise.
    event.target.value = ''

    inspectToken.current += 1
    setError(null)
    setWorkflow({
      file: selected,
      inspect: null,
      result: null,
      customerIdField: '',
      dateField: '',
      amountField: '',
      transactionIdField: '',
      transactionTypeField: '',
      transactionTypeValue: '',
      dateFormat: 'auto',
    })

    if (selected) void runInspect(selected)
  }

  async function createSession(stagingId: string): Promise<UploadResult> {
    const body = new FormData()
    body.set('staging_id', stagingId)
    body.set('customer_id_field', customerIdField)
    body.set('date_field', dateField)
    body.set('amount_field', amountField)
    if (transactionIdField) body.set('transaction_id_field', transactionIdField)
    if (transactionTypeField) {
      body.set('transaction_type_field', transactionTypeField)
      // Leaving the value empty makes the backend fall back to its configured
      // default (Purchase), which is exactly what the UI label promises.
      if (transactionTypeValue) body.set('transaction_type_values', transactionTypeValue)
    }
    body.set('date_format', dateFormat || 'auto')

    return apiRequest<UploadResult>('/api/upload', { method: 'POST', body })
  }

  /**
   * POST /api/upload consumes the staged parse, so a second submit (for
   * example after changing the date format) must parse the file again. The
   * File object is still in memory, so this costs one round trip, not a
   * re-selection.
   */
  async function reparse(): Promise<UploadInspectResult> {
    if (!file) throw new Error('Pilih file transaksi terlebih dahulu.')
    const refreshed = await inspectFile(file)
    setWorkflow((current) => ({ ...current, inspect: refreshed }))
    return refreshed
  }

  function acceptUpload(uploaded: UploadResult, stagingId: string) {
    consumedStaging.current = stagingId
    setSessionId(uploaded.session_id)
    setWorkflow((current) => ({ ...current, result: uploaded }))

    // A new dataset invalidates every downstream artefact. Those live in the
    // server-side session; on the client only the progress badges survive.
    resetPipelineProgress()
    updatePipelineStep('upload', 'done')
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    if (!file || !inspect) {
      setError({ message: 'Pilih file transaksi terlebih dahulu.', code: 'file_required' })
      return
    }

    const mapped = [customerIdField, dateField, amountField]
    if (mapped.some((column) => !column)) {
      setError({
        message: 'ID pelanggan, tanggal transaksi, dan jumlah transaksi semuanya memerlukan kolom.',
        code: 'invalid_mapping',
      })
      return
    }
    if (new Set(mapped).size !== 3) {
      setError({
        message: 'ID pelanggan, tanggal transaksi, dan jumlah transaksi harus berupa tiga kolom yang berbeda.',
        code: 'invalid_mapping',
      })
      return
    }
    if (transactionIdField && mapped.includes(transactionIdField)) {
      setError({
        message: 'Kolom ID transaksi harus berbeda dari tiga kolom wajib.',
        code: 'invalid_mapping',
      })
      return
    }
    if (transactionTypeField) {
      if (mapped.includes(transactionTypeField) || transactionTypeField === transactionIdField) {
        setError({
          message: 'Kolom tipe transaksi harus berbeda dari kolom pelanggan, tanggal, jumlah, dan ID transaksi.',
          code: 'invalid_mapping',
        })
        return
      }
    }
    if (mapped.some((column) => !inspect.columns.includes(column))) {
      setError({
        message: 'Salah satu kolom yang dipilih tidak ada di file yang dibaca. Baca ulang file.',
        code: 'invalid_mapping',
      })
      return
    }

    setUploadBusy(true)
    setError(null)
    updatePipelineStep('upload', 'active')
    const release = beginTask('Mengunggah dan menyiapkan file…')

    try {
      let staged = inspect
      if (consumedStaging.current === staged.staging_id) staged = await reparse()
      acceptUpload(await createSession(staged.staging_id), staged.staging_id)
    } catch (submitError: unknown) {
      const uiError = toUiError(submitError)

      // The staged parse has a TTL and is consumed once used. The File is
      // still in memory, so re-inspecting and retrying once is invisible to
      // the user.
      if (uiError.code === 'staging_expired' || uiError.code === 'staging_evicted') {
        try {
          const refreshed = await reparse()
          acceptUpload(await createSession(refreshed.staging_id), refreshed.staging_id)
          return
        } catch (retryError: unknown) {
          updatePipelineStep('upload', 'error')
          setError(toUiError(retryError))
          setWorkflow((current) => ({ ...current, inspect: null }))
          return
        }
      }

      updatePipelineStep('upload', 'error')
      setError(uiError)
    } finally {
      release()
      setUploadBusy(false)
    }
  }

  const profiles = inspect?.column_profiles ?? []
  const suggestedTypeField = inspect?.suggested_mapping.transaction_type_field ?? ''
  // The backend only reports distinct values for the column it suggested; if
  // the user points at another column we cannot know its values, so we fall
  // back to a free-text field instead of showing wrong options. Never mutate
  // the array from `inspect` -- it is the server response object.
  const knownTypeValues: string[] =
    transactionTypeField && transactionTypeField === suggestedTypeField
      ? (inspect?.transaction_type_values ?? [])
      : []
  const typeValueOptions =
    transactionTypeValue && !knownTypeValues.includes(transactionTypeValue)
      ? [transactionTypeValue, ...knownTypeValues]
      : knownTypeValues
  const hasPurchaseValue = typeValueOptions.includes('Purchase')
  const usedAs = (column: string): string =>
    (Object.keys(ROLE_LABELS) as (keyof typeof ROLE_LABELS)[])
      .filter((key) => workflow[key] === column)
      .map((key) => ROLE_LABELS[key])
      .join(', ')

  const busy = inspectBusy || uploadBusy

  // `result.preview` is the first five rows of the raw file, taken *before* the
  // transaction-type filter. Keep only the rows that match the submitted filter
  // and only the mapped columns, so "data siap analisis" cannot contradict the
  // "Nilai yang dianalisis" selection.
  const retainedMapping = result?.field_mapping ?? {}
  const retainedTypeField = readMappingField(retainedMapping, 'transaction_type_field', '')
  const retainedTypeValues = splitTypeValues(retainedMapping.transaction_type_values)
  const retainedPreviewColumns = result
    ? [
        { key: readMappingField(retainedMapping, 'customer_id_field', ''), label: 'ID Pelanggan' },
        { key: readMappingField(retainedMapping, 'date_field', ''), label: 'Tanggal transaksi' },
        { key: readMappingField(retainedMapping, 'amount_field', ''), label: 'Jumlah transaksi' },
        { key: readMappingField(retainedMapping, 'transaction_id_field', ''), label: 'ID Transaksi' },
        { key: readMappingField(retainedMapping, 'transaction_type_field', ''), label: 'Tipe transaksi' },
      ].filter((column) => Boolean(column.key))
    : []
  const retainedPreviewRows = (result?.preview ?? [])
    .filter((row) => matchesTransactionType(row, retainedTypeField, retainedTypeValues))
    .slice(0, 5)
  const hasRetainedTypeFilter = Boolean(retainedTypeField && retainedTypeValues.length > 0)

  return (
    <>
      <PageHeading
        title="Unggah transaksi"
        description="Unggah data transaksi nasabah untuk dipetakan dan divalidasi sebelum proses segmentasi."
      />

      {error && <ErrorNotice message={error.message} />}

      <CollapsiblePanel defaultOpen title="Pilih file transaksi">
        <form className="space-y-4" onSubmit={submit}>
          <label className="block space-y-1.5 text-sm font-medium text-foreground">
            <span>Ekspor CSV atau Excel (satu baris per transaksi)</span>
            <input
              accept=".csv,.xlsx,.xls"
              className="block w-full rounded-md border border-input bg-background px-3 py-2 text-sm file:mr-3 file:rounded file:border-0 file:bg-muted file:px-3 file:py-1.5 file:text-sm file:font-medium"
              disabled={uploadBusy}
              onChange={handleFileChange}
              type="file"
            />
          </label>

          {file && (
            <p className="text-xs text-muted-foreground">
              Dipilih: <span className="font-medium text-foreground">{file.name}</span>{' '}
              ({(file.size / 1024).toFixed(0)} KB)
              {inspectBusy && ' · membaca…'}
            </p>
          )}

          {inspectBusy && (
            <p className="flex items-center gap-2 text-sm text-muted-foreground">
              <LoaderCircle aria-hidden="true" className="size-4 animate-spin" />
              Membaca file, memprofilkan kolom, dan mendeteksi format tanggal…
            </p>
          )}

          {inspect && (
            <>
              <div className="rounded-md border border-border bg-muted px-3 py-2 text-sm text-foreground">
                <span className="font-medium">{inspect.filename}</span>: {formatInt(inspect.n_rows)} baris,{' '}
                {formatInt(inspect.n_columns)} kolom. Kolom wajib sudah dipilih otomatis di bawah.
              </div>

              <Warnings items={inspect.warnings} />

              <div className="grid gap-4 sm:grid-cols-2">
                <ColumnSelect
                  columns={inspect.columns}
                  hint="Mengidentifikasi pelanggan pemilik setiap transaksi."
                  label="Kolom ID pelanggan"
                  onChange={(value) => setWorkflow((current) => ({ ...current, customerIdField: value }))}
                  profiles={profiles}
                  value={customerIdField}
                />
                <ColumnSelect
                  columns={inspect.columns}
                  hint="Digunakan untuk Recency dan Length. Tanggal tidak valid dibuang saat pembersihan, bukan di sini."
                  label="Kolom tanggal transaksi"
                  onChange={(value) =>
                    setWorkflow((current) => ({
                      ...current,
                      dateField: value,
                      // A detected format is only valid for the detected column.
                      dateFormat: 'auto',
                    }))
                  }
                  profiles={profiles}
                  value={dateField}
                />
                <ColumnSelect
                  columns={inspect.columns}
                  hint="Harus positif; baris bernilai nol, negatif, dan non-numerik dibuang saat pembersihan."
                  label="Kolom jumlah transaksi"
                  onChange={(value) => setWorkflow((current) => ({ ...current, amountField: value }))}
                  profiles={profiles}
                  value={amountField}
                />
                <ColumnSelect
                  columns={inspect.columns}
                  hint="Opsional. Tanpa kolom ini, duplikat dideteksi dengan membandingkan seluruh baris."
                  label="Kolom ID transaksi (opsional)"
                  onChange={(value) => setWorkflow((current) => ({ ...current, transactionIdField: value }))}
                  profiles={profiles}
                  value={transactionIdField}
                />
              </div>

              <div className="rounded-md border border-border bg-muted p-4">
                <p className="mb-3 text-sm font-medium text-foreground">Penyaringan tipe transaksi</p>
                <div className="grid gap-4 sm:grid-cols-2">
                  <label className="block space-y-1.5 text-sm font-medium text-foreground">
                    <span>Kolom tipe transaksi (opsional)</span>
                    <select
                      className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm font-normal text-foreground outline-none focus:border-ring focus:ring-2 focus:ring-ring/20"
                      onChange={(event) => {
                        const field = event.target.value
                        const options =
                          field && field === suggestedTypeField
                            ? (inspect.transaction_type_values ?? [])
                            : []
                        setWorkflow((current) => ({
                          ...current,
                          transactionTypeField: field,
                          // Keep the control valid: a filter without a value
                          // would silently fall back to the server default.
                          transactionTypeValue: field
                            ? options.includes('Purchase')
                              ? 'Purchase'
                              : (options[0] ?? '')
                            : '',
                        }))
                      }}
                      value={transactionTypeField}
                    >
                      <option value="">Semua tipe (tanpa penyaringan)</option>
                      {inspect.columns.map((column) => (
                        <option key={column} value={column}>{column}</option>
                      ))}
                    </select>
                    <span className="block text-xs font-normal leading-5 text-muted-foreground">
                      Analisis thesis hanya memakai transaksi <code>Purchase</code>; baris Refund,
                      Withdrawal, dan lainnya dibuang sebelum deduplikasi dan validasi.
                    </span>
                  </label>

                  {transactionTypeField && (
                    <label className="block space-y-1.5 text-sm font-medium text-foreground">
                      <span>Nilai yang dianalisis</span>
                      {typeValueOptions.length > 0 ? (
                        <select
                          className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm font-normal text-foreground outline-none focus:border-ring focus:ring-2 focus:ring-ring/20"
                          onChange={(event) =>
                            setWorkflow((current) => ({
                              ...current,
                              transactionTypeValue: event.target.value,
                            }))
                          }
                          value={transactionTypeValue}
                        >
                          {typeValueOptions.map((value) => (
                            <option key={value} value={value}>{value}</option>
                          ))}
                        </select>
                      ) : (
                        <input
                          className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm font-normal text-foreground outline-none focus:border-ring focus:ring-2 focus:ring-ring/20"
                          onChange={(event) =>
                            setWorkflow((current) => ({
                              ...current,
                              transactionTypeValue: event.target.value,
                            }))
                          }
                          placeholder="Purchase"
                          type="text"
                          value={transactionTypeValue}
                        />
                      )}
                      <span className="block text-xs font-normal leading-5 text-muted-foreground">
                        {typeValueOptions.length > 0
                          ? hasPurchaseValue
                            ? 'Hanya baris dengan nilai ini yang masuk ke deduplikasi, pembersihan, dan fitur RFM/LRFM.'
                            : "Nilai 'Purchase' tidak ada pada kolom ini. Periksa pilihan sebelum melanjutkan."
                          : 'Nilai pada kolom ini tidak terbaca saat inspeksi; tulis persis seperti di file. Kosongkan untuk memakai bawaan server (Purchase).'}
                      </span>
                    </label>
                  )}
                </div>
              </div>

              <label className="block max-w-md space-y-1.5 text-sm font-medium text-foreground">
                <span>Format tanggal</span>
                <select
                  className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm font-normal text-foreground outline-none focus:border-ring focus:ring-2 focus:ring-ring/20"
                  onChange={(event) => setWorkflow((current) => ({ ...current, dateFormat: event.target.value }))}
                  value={dateFormat}
                >
                  {inspect.supported_date_formats.map((format) => (
                    <option key={format} value={format}>
                      {format === 'auto' ? 'Deteksi otomatis (ISO dahulu, lalu DD/MM/YYYY)' : format}
                    </option>
                  ))}
                </select>
                <span className="block text-xs font-normal leading-5 text-muted-foreground">
                  {inspect.date_format_detected
                    ? `Terdeteksi dari file: ${inspect.date_format_detected}.`
                    : 'Tidak ada format yang dapat dideteksi dari sampel; deteksi otomatis tetap akan mencoba semua pola yang didukung.'}
                </span>
              </label>

              {inspect.date_format_ambiguous && (
                <div className="rounded-md border border-warning/30 bg-warning/10 px-3 py-2 text-sm text-warning-foreground">
                  <p className="font-medium">Hari dan bulan tidak dapat dibedakan pada file ini.</p>
                  <p className="mt-1">
                    Setiap nilai sampel dapat diurai sebagai <code>DD/MM/YYYY</code> maupun{' '}
                    <code>MM/DD/YYYY</code> (semua hari bernilai 12 atau kurang). Deteksi otomatis
                    mengasumsikan <code>DD/MM/YYYY</code>, misalnya <code>03/04/2024</code> = 3 April.
                    Jika ekspor Anda memakai format AS, pilih <code>MM/DD/YYYY</code> secara eksplisit —
                    baris yang gagal diurai akan dihitung sebagai tanggal tidak valid di laporan
                    pembersihan.
                  </p>
                </div>
              )}

              <div className="flex flex-wrap items-center gap-3">
                <Button
                  className="bg-primary text-primary-foreground hover:bg-primary-hover"
                  disabled={busy}
                  type="submit"
                >
                  {uploadBusy && <LoaderCircle aria-hidden="true" className="size-4 animate-spin" />}
                  {uploadBusy ? 'Membangun dataset analisis…' : 'Bangun dataset analisis'}
                </Button>
                <span className="text-xs text-muted-foreground">
                  Minimal 10 pelanggan berbeda harus bertahan setelah pembersihan. Ukuran file dan
                  jumlah baris maksimum diberlakukan oleh server.
                </span>
              </div>
            </>
          )}
        </form>
      </CollapsiblePanel>

      {inspect && (
        <div className="mt-5 space-y-5">
          <CollapsiblePanel
            defaultOpen
            description="Pemeriksaan otomatis pada sampel awal data untuk memastikan kolom wajib terbaca dengan benar."
            title="Ringkasan kualitas kolom"
          >
            <DataTable
              headers={['Kolom', 'Tipe', 'Dapat diurai', 'Kosong', 'Unik', 'Digunakan sebagai', 'Contoh nilai']}
              rows={profiles.map((profile) => [
                profile.name,
                <span className="flex flex-col leading-tight">
                  <span className="font-medium text-foreground">
                    {DATA_TYPE_LABELS[profile.looks_like]}
                  </span>
                  <span className="text-xs text-muted-foreground" title={profile.dtype}>
                    {profile.dtype}
                  </span>
                </span>,
                formatRate(profile.parse_rate),
                formatNullPercent(profile.null_percent),
                formatInt(profile.unique),
                usedAs(profile.name) || '—',
                profile.sample_values.join(' · ') || '—',
              ])}
            />
          </CollapsiblePanel>

          <CollapsiblePanel title="Pratinjau data mentah (5 baris pertama)">
            <DataTable
              headers={inspect.columns}
              rows={inspect.preview.map((row) =>
                inspect.columns.map((column) => String(row[column] ?? '')),
              )}
            />
          </CollapsiblePanel>
        </div>
      )}

      {result && (
        <div className="mt-5 space-y-5">
          <CollapsiblePanel defaultOpen title="Sesi siap">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {[
                { label: 'Baris dalam file', value: formatInt(result.n_rows) },
                { label: 'Kolom', value: formatInt(result.n_columns) },
                {
                  label: 'Tanggal dapat diurai',
                  value: formatRate(result.quality.date_parse_rate),
                },
                {
                  label: 'Jumlah valid',
                  value: formatRate(result.quality.amount_valid_rate),
                },
              ].map((metric) => (
                <div className="rounded-lg border border-border bg-card p-4" key={metric.label}>
                  <p className="text-xs font-medium text-muted-foreground">{metric.label}</p>
                  <p className="mt-2 text-xl font-semibold text-card-foreground">{metric.value}</p>
                </div>
              ))}
            </div>

            <dl className="mt-4 grid gap-2 text-sm text-muted-foreground sm:grid-cols-2">
              <div>
                <dt className="text-xs font-medium text-muted-foreground">Kolom yang dipetakan</dt>
                <dd>
                  ID pelanggan <code>{String(result.field_mapping.customer_id_field ?? '—')}</code>, tanggal{' '}
                  <code>{String(result.field_mapping.date_field ?? '—')}</code>, jumlah{' '}
                  <code>{String(result.field_mapping.amount_field ?? '—')}</code>
                  {result.field_mapping.transaction_id_field
                    ? `, ID transaksi ${String(result.field_mapping.transaction_id_field)}`
                    : ' (tanpa ID transaksi: deteksi duplikat seluruh baris)'}
                  {result.field_mapping.transaction_type_field
                    ? `, tipe transaksi ${String(result.field_mapping.transaction_type_field)} = ${
                        Array.isArray(result.field_mapping.transaction_type_values)
                          ? (result.field_mapping.transaction_type_values as string[]).join(', ')
                          : 'Purchase'
                      }`
                    : ' (tanpa penyaringan tipe transaksi)'}
                </dd>
              </div>
              <div>
                <dt className="text-xs font-medium text-muted-foreground">Format tanggal dan retensi</dt>
                <dd>
                  <code>{String(result.field_mapping.date_format ?? 'auto')}</code> ·{' '}
                  {formatInt(result.quality.distinct_customers_in_sample)} pelanggan dalam sampel{' '}
                  {formatInt(result.quality.sample_rows)} baris · {result.quality.kept_columns.length} kolom
                  dipertahankan untuk pembersihan
                </dd>
              </div>
            </dl>

            <div className="mt-4">
              <Warnings items={result.warnings} />
            </div>

            <button
              className="mt-4 inline-flex rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:bg-primary-hover"
              onClick={() => navigate('/clustering')}
              type="button"
            >
              Lanjut ke clustering
            </button>
          </CollapsiblePanel>

          <CollapsiblePanel
            defaultOpen
            description="Menampilkan sampel baris dan kolom terpilih yang akan diproses pada tahap clustering."
            title="Pratinjau data siap analisis"
          >
            {hasRetainedTypeFilter && (
              <p className="text-xs text-muted-foreground">
                Sampel diambil dari 5 baris pertama file sebelum penyaringan; hanya baris dengan
                tipe{' '}
                <span className="font-medium text-foreground">
                  {retainedTypeValues.join(', ')}
                </span>{' '}
                yang ditampilkan.
              </p>
            )}
            <DataTable
              headers={retainedPreviewColumns.map((column) => column.label)}
              rows={retainedPreviewRows.map((row) =>
                retainedPreviewColumns.map((column) => String(row[column.key] ?? '')),
              )}
            />
            {hasRetainedTypeFilter && retainedPreviewRows.length === 0 && (
              <p className="mt-3 rounded-md border border-warning/30 bg-warning/10 px-3 py-2 text-sm text-warning-foreground">
                Tidak ada baris bertipe {retainedTypeValues.join(', ')} pada 5 baris pertama file.
                Dataset analisis tetap memproses seluruh baris yang cocok saat clustering
                dijalankan.
              </p>
            )}
          </CollapsiblePanel>
        </div>
      )}
    </>
  )
}