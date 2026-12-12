import { afterEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import UploadPage from '@/pages/UploadPage'
import { UploadWorkflowProvider } from '@/components/layout/UploadWorkflowProvider'
import type { UploadInspectResult, UploadResult } from '@/lib/api'

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

const INSPECT: UploadInspectResult = {
  n_rows: 100,
  n_columns: 4,
  columns: ['customer_id', 'txn_date', 'amount', 'txn_id'],
  preview: [
    { customer_id: 'C1', txn_date: '2024-01-01', amount: 1000, txn_id: 'T1' },
    { customer_id: 'C2', txn_date: '2024-01-02', amount: 2000, txn_id: 'T2' },
  ],
  staging_id: 'stage-1',
  filename: 'transactions.csv',
  column_profiles: [
    {
      name: 'customer_id',
      dtype: 'object',
      sample_size: 100,
      non_null: 100,
      null_percent: 0,
      unique: 20,
      looks_like: 'text',
      parse_rate: 1,
      sample_values: ['C1', 'C2'],
    },
    {
      name: 'txn_date',
      dtype: 'object',
      sample_size: 100,
      non_null: 98,
      null_percent: 2,
      unique: 40,
      looks_like: 'date',
      parse_rate: 0.98,
      sample_values: ['2024-01-01', '2024-01-02'],
    },
    {
      name: 'amount',
      dtype: 'float64',
      sample_size: 100,
      non_null: 100,
      null_percent: 0,
      unique: 90,
      looks_like: 'number',
      parse_rate: 1,
      sample_values: ['1000', '2000'],
    },
    {
      name: 'txn_id',
      dtype: 'object',
      sample_size: 100,
      non_null: 100,
      null_percent: 0,
      unique: 100,
      looks_like: 'text',
      parse_rate: 1,
      sample_values: ['T1', 'T2'],
    },
  ],
  suggested_mapping: {
    customer_id_field: 'customer_id',
    date_field: 'txn_date',
    amount_field: 'amount',
    transaction_id_field: 'txn_id',
  },
  date_format_detected: 'DD/MM/YYYY',
  date_format_ambiguous: false,
  supported_date_formats: ['auto', 'DD/MM/YYYY', 'MM/DD/YYYY'],
  warnings: ['Sebagian tanggal tidak valid.'],
}

const UPLOADED: UploadResult = {
  n_rows: 100,
  n_columns: 4,
  columns: ['customer_id', 'txn_date', 'amount', 'txn_id'],
  preview: [{ customer_id: 'C1', txn_date: '2024-01-01', amount: 1000, txn_id: 'T1' }],
  status: 'ready',
  session_id: 'session-99',
  filename: 'transactions.csv',
  field_mapping: {
    customer_id_field: 'customer_id',
    date_field: 'txn_date',
    amount_field: 'amount',
    transaction_id_field: 'txn_id',
    date_format: 'DD/MM/YYYY',
  },
  quality: {
    date_parse_rate: 0.98,
    amount_valid_rate: 1,
    distinct_customers_in_sample: 20,
    sample_rows: 100,
    kept_columns: ['customer_id', 'txn_date', 'amount'],
  },
  warnings: ['Satu baris dibuang.'],
}

function makeFetch(
  handlers: {
    inspect?: () => Promise<Response>
    upload?: () => Promise<Response>
  } = {},
) {
  return vi.fn(async (url: string, init?: RequestInit) => {
    if (url.includes('/api/upload/inspect')) {
      return handlers.inspect ? handlers.inspect() : json(INSPECT)
    }
    if (url.includes('/api/upload')) {
      return handlers.upload ? handlers.upload() : json(UPLOADED)
    }
    throw new Error(`Unexpected request: ${init?.method ?? 'GET'} ${url}`)
  })
}

function renderPage() {
  return render(
    <MemoryRouter initialEntries={['/upload']}>
      <Routes>
        <Route
          element={
            <UploadWorkflowProvider>
              <UploadPage />
            </UploadWorkflowProvider>
          }
          path="/upload"
        />
        <Route element={<p>clustering page</p>} path="/clustering" />
      </Routes>
    </MemoryRouter>,
  )
}

async function selectFile(
  user: ReturnType<typeof userEvent.setup>,
  name = 'transactions.csv',
  expectSuccess = true,
) {
  const file = new File(['a,b\n1,2'], name, { type: 'text/csv' })
  await user.upload(screen.getByLabelText(/Ekspor CSV atau Excel/), file)
  if (expectSuccess) await screen.findByText(/Kolom wajib sudah dipilih otomatis/)
  return file
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('UploadPage inspection', () => {
  it('inspects the selected file, applies suggestions and renders profiles', async () => {
    const user = userEvent.setup()
    const fetchMock = makeFetch()
    vi.stubGlobal('fetch', fetchMock)
    renderPage()

    await selectFile(user)

    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(fetchMock.mock.calls[0][0]).toBe('/api/upload/inspect')
    expect((fetchMock.mock.calls[0][1] as RequestInit).body).toBeInstanceOf(FormData)

    expect(screen.getAllByText(/transactions\.csv/).length).toBeGreaterThan(0)
    expect(screen.getByText(/100 baris/)).toBeInTheDocument()
    expect(screen.getByText('Sebagian tanggal tidak valid.')).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: /Kolom ID pelanggan/ })).toHaveValue('customer_id')
    expect(screen.getByRole('combobox', { name: /Kolom tanggal transaksi/ })).toHaveValue('txn_date')
    expect(screen.getByRole('combobox', { name: /Kolom jumlah transaksi/ })).toHaveValue('amount')
    expect(screen.getByRole('combobox', { name: /Kolom ID transaksi/ })).toHaveValue('txn_id')
    expect(screen.getByRole('combobox', { name: /Format tanggal/ })).toHaveValue('DD/MM/YYYY')

    // Profiles: business-friendly type label with the technical dtype as a subtitle.
    const qualityPanel = screen
      .getByRole('button', { name: /Ringkasan kualitas kolom/ })
      .closest('section') as HTMLElement
    expect(
      within(qualityPanel).getByText(
        'Pemeriksaan otomatis pada sampel awal data untuk memastikan kolom wajib terbaca dengan benar.',
      ),
    ).toBeInTheDocument()
    expect(within(qualityPanel).getByText('Tanggal')).toBeInTheDocument()
    expect(within(qualityPanel).getByText('Angka')).toBeInTheDocument()
    expect(within(qualityPanel).getAllByText('Teks').length).toBeGreaterThan(0)
    expect(within(qualityPanel).getAllByTitle('object').length).toBeGreaterThan(0)
    expect(within(qualityPanel).getByTitle('float64')).toBeInTheDocument()
    expect(within(qualityPanel).getByText('98.0%')).toBeInTheDocument()
    expect(within(qualityPanel).getByText('2.0%')).toBeInTheDocument()
    expect(within(qualityPanel).getByText('C1 · C2')).toBeInTheDocument()
    expect(screen.getByText(/ID Pelanggan/)).toBeInTheDocument()

    // The raw preview is collapsed by default but keeps its honest title.
    const rawPreview = screen.getByRole('button', {
      name: /Pratinjau data mentah \(5 baris pertama\)/,
    })
    expect(rawPreview).toHaveAttribute('aria-expanded', 'false')

    await user.click(rawPreview)
    expect(rawPreview).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByRole('columnheader', { name: 'customer_id' })).toBeInTheDocument()
    expect(screen.getByText('2024-01-01')).toBeInTheDocument()
  })

  it('leaves the date format on auto when the detected format is ambiguous', async () => {
    const user = userEvent.setup()
    vi.stubGlobal(
      'fetch',
      makeFetch({
        inspect: async () =>
          json({ ...INSPECT, date_format_ambiguous: true, date_format_detected: 'DD/MM/YYYY' }),
      }),
    )
    renderPage()

    await selectFile(user)

    expect(screen.getByRole('combobox', { name: /Format tanggal/ })).toHaveValue('auto')
    expect(screen.getByText(/Hari dan bulan tidak dapat dibedakan/)).toBeInTheDocument()
  })

  it('resets the date format when the date column changes', async () => {
    const user = userEvent.setup()
    vi.stubGlobal('fetch', makeFetch())
    renderPage()
    await selectFile(user)

    await user.selectOptions(screen.getByRole('combobox', { name: /Kolom tanggal transaksi/ }), 'txn_id')
    expect(screen.getByRole('combobox', { name: /Format tanggal/ })).toHaveValue('auto')
  })

  it('shows inspect failures and clears the staged result', async () => {
    const user = userEvent.setup()
    vi.stubGlobal(
      'fetch',
      makeFetch({
        inspect: async () =>
          json({ detail: 'File tidak dapat dibaca', code: 'invalid_file' }, 400),
      }),
    )
    renderPage()

    await selectFile(user, 'transactions.csv', false)

    expect(screen.getByRole('alert')).toHaveTextContent('File tidak dapat dibaca')
    expect(screen.queryByText(/Kolom wajib sudah dipilih otomatis/)).not.toBeInTheDocument()
    expect(screen.getByText(/Dipilih:/)).toBeInTheDocument()
  })

  it('reports unexpected inspect failures with a friendly message', async () => {
    const user = userEvent.setup()
    vi.stubGlobal(
      'fetch',
      makeFetch({
        inspect: async () => {
          throw 'boom'
        },
      }),
    )
    renderPage()

    await selectFile(user, 'transactions.csv', false)

    expect(screen.getByRole('alert')).toHaveTextContent('Terjadi kesalahan tak terduga. Coba lagi.')
  })
})

describe('UploadPage submit', () => {
  it('creates the session, stores the id and advances to clustering', async () => {
    const user = userEvent.setup()
    const fetchMock = makeFetch()
    vi.stubGlobal('fetch', fetchMock)
    renderPage()
    await selectFile(user)

    await user.click(screen.getByRole('button', { name: /Bangun dataset analisis/ }))

    await waitFor(() => expect(screen.getByText('Sesi siap')).toBeInTheDocument())
    const uploadCall = fetchMock.mock.calls.find(([url]) => url === '/api/upload')
    expect(uploadCall).toBeTruthy()
    const body = (uploadCall?.[1] as RequestInit).body as FormData
    expect(body.get('staging_id')).toBe('stage-1')
    expect(body.get('customer_id_field')).toBe('customer_id')
    expect(body.get('date_field')).toBe('txn_date')
    expect(body.get('amount_field')).toBe('amount')
    expect(body.get('transaction_id_field')).toBe('txn_id')
    expect(body.get('date_format')).toBe('DD/MM/YYYY')

    expect(window.localStorage.getItem('session_id')).toBe('session-99')
    expect(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}')).toEqual({
      upload: 'done',
    })
    expect(screen.getByText('Tanggal dapat diurai')).toBeInTheDocument()
    // 98.0% also appears in the column-quality table; 1.0 is formatted as 100%.
    expect(screen.getAllByText('98.0%').length).toBeGreaterThan(0)
    expect(screen.getAllByText('100%').length).toBeGreaterThan(0)
    expect(screen.getByText('Satu baris dibuang.')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Lanjut ke clustering' }))
    expect(await screen.findByText('clustering page')).toBeInTheDocument()
  })

  it('submits an updated customer column and date format', async () => {
    const user = userEvent.setup()
    const fetchMock = makeFetch()
    vi.stubGlobal('fetch', fetchMock)
    renderPage()
    await selectFile(user)

    await user.selectOptions(screen.getByRole('combobox', { name: /Kolom ID pelanggan/ }), 'txn_id')
    await user.selectOptions(screen.getByRole('combobox', { name: /Kolom ID transaksi/ }), 'customer_id')
    await user.selectOptions(screen.getByRole('combobox', { name: /Format tanggal/ }), 'MM/DD/YYYY')
    await user.click(screen.getByRole('button', { name: /Bangun dataset analisis/ }))

    await waitFor(() => expect(screen.getByText('Sesi siap')).toBeInTheDocument())
    const uploadCall = fetchMock.mock.calls.find(([url]) => url === '/api/upload')
    const body = (uploadCall?.[1] as RequestInit).body as FormData
    expect(body.get('customer_id_field')).toBe('txn_id')
    expect(body.get('transaction_id_field')).toBe('customer_id')
    expect(body.get('date_format')).toBe('MM/DD/YYYY')
  })

  it('validates that all three required mappings are present', async () => {
    const user = userEvent.setup()
    vi.stubGlobal('fetch', makeFetch())
    renderPage()
    await selectFile(user)

    await user.selectOptions(screen.getByRole('combobox', { name: /Kolom jumlah transaksi/ }), '')
    await user.click(screen.getByRole('button', { name: /Bangun dataset analisis/ }))

    expect(screen.getByRole('alert')).toHaveTextContent(
      'ID pelanggan, tanggal transaksi, dan jumlah transaksi semuanya memerlukan kolom.',
    )
  })

  it('rejects duplicate required columns', async () => {
    const user = userEvent.setup()
    vi.stubGlobal('fetch', makeFetch())
    renderPage()
    await selectFile(user)

    await user.selectOptions(screen.getByRole('combobox', { name: /Kolom jumlah transaksi/ }), 'customer_id')
    await user.click(screen.getByRole('button', { name: /Bangun dataset analisis/ }))

    expect(screen.getByRole('alert')).toHaveTextContent(
      'ID pelanggan, tanggal transaksi, dan jumlah transaksi harus berupa tiga kolom yang berbeda.',
    )
  })

  it('rejects a transaction id that collides with a required column', async () => {
    const user = userEvent.setup()
    vi.stubGlobal('fetch', makeFetch())
    renderPage()
    await selectFile(user)

    await user.selectOptions(screen.getByRole('combobox', { name: /Kolom ID transaksi/ }), 'amount')
    await user.click(screen.getByRole('button', { name: /Bangun dataset analisis/ }))

    expect(screen.getByRole('alert')).toHaveTextContent(
      'Kolom ID transaksi harus berbeda dari tiga kolom wajib.',
    )
  })

  it('rejects a suggested column that is absent from the file', async () => {
    const user = userEvent.setup()
    vi.stubGlobal(
      'fetch',
      makeFetch({
        inspect: async () =>
          json({
            ...INSPECT,
            suggested_mapping: { ...INSPECT.suggested_mapping, customer_id_field: 'ghost' },
          }),
      }),
    )
    renderPage()
    await selectFile(user)

    await user.click(screen.getByRole('button', { name: /Bangun dataset analisis/ }))

    expect(screen.getByRole('alert')).toHaveTextContent(
      'Salah satu kolom yang dipilih tidak ada di file yang dibaca. Baca ulang file.',
    )
  })

  it('re-inspects a staging id that was already consumed before a second upload', async () => {
    const user = userEvent.setup()
    const fetchMock = makeFetch()
    vi.stubGlobal('fetch', fetchMock)
    renderPage()
    await selectFile(user)

    await user.click(screen.getByRole('button', { name: /Bangun dataset analisis/ }))
    await screen.findByText('Sesi siap')
    expect(fetchMock.mock.calls.filter(([url]) => url === '/api/upload')).toHaveLength(1)

    await user.click(screen.getByRole('button', { name: /Bangun dataset analisis/ }))
    await waitFor(() =>
      expect(fetchMock.mock.calls.filter(([url]) => url === '/api/upload')).toHaveLength(2),
    )
    expect(fetchMock.mock.calls.filter(([url]) => url === '/api/upload/inspect')).toHaveLength(2)
  })

  it('retries once after an expired staging id', async () => {
    const user = userEvent.setup()
    let uploadAttempts = 0
    const fetchMock = makeFetch({
      upload: async () => {
        uploadAttempts += 1
        return uploadAttempts === 1
          ? json({ detail: 'Staging sudah kedaluwarsa', code: 'staging_expired' }, 410)
          : json(UPLOADED)
      },
    })
    vi.stubGlobal('fetch', fetchMock)
    renderPage()
    await selectFile(user)

    await user.click(screen.getByRole('button', { name: /Bangun dataset analisis/ }))

    await screen.findByText('Sesi siap')
    expect(uploadAttempts).toBe(2)
    expect(fetchMock.mock.calls.filter(([url]) => url === '/api/upload/inspect')).toHaveLength(2)
    expect(window.localStorage.getItem('session_id')).toBe('session-99')
  })

  it('surfaces a failed retry and drops the unusable staged parse', async () => {
    const user = userEvent.setup()
    const fetchMock = makeFetch({
      upload: async () => json({ detail: 'Gagal lagi', code: 'staging_expired' }, 410),
    })
    vi.stubGlobal('fetch', fetchMock)
    renderPage()
    await selectFile(user)

    await user.click(screen.getByRole('button', { name: /Bangun dataset analisis/ }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Gagal lagi')
    expect(screen.queryByText(/Kolom wajib sudah dipilih otomatis/)).not.toBeInTheDocument()
    expect(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}')).toEqual({
      upload: 'error',
    })
  })

  it('marks the pipeline as failed for a generic upload error', async () => {
    const user = userEvent.setup()
    vi.stubGlobal(
      'fetch',
      makeFetch({
        upload: async () => json({ detail: 'Terlalu sedikit pelanggan', code: 'too_few_customers' }, 400),
      }),
    )
    renderPage()
    await selectFile(user)

    await user.click(screen.getByRole('button', { name: /Bangun dataset analisis/ }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Terlalu sedikit pelanggan')
    expect(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}')).toEqual({
      upload: 'error',
    })
    expect(window.localStorage.getItem('session_id')).toBeNull()
  })

  it('resets the workflow when the file input is cleared', async () => {
    const user = userEvent.setup()
    vi.stubGlobal('fetch', makeFetch())
    renderPage()
    await selectFile(user)
    expect(screen.getByText(/Kolom wajib sudah dipilih otomatis/)).toBeInTheDocument()

    // handleFileChange resets input.value after every selection, so the
    // browser's FileList is already empty and user.upload(input, []) would
    // short-circuit without firing change. Emit the change directly.
    const input = screen.getByLabelText(/Ekspor CSV atau Excel/) as HTMLInputElement
    Object.defineProperty(input, 'files', { configurable: true, value: [] })
    fireEvent.change(input)
    expect(screen.queryByText(/Kolom wajib sudah dipilih otomatis/)).not.toBeInTheDocument()
    expect(screen.queryByText(/Dipilih:/)).not.toBeInTheDocument()
  })

  it('keeps the latest inspect result when an older request finishes later', async () => {
    const user = userEvent.setup()
    let resolveFirst: ((response: Response) => void) | undefined
    const first = new Promise<Response>((resolve) => {
      resolveFirst = resolve
    })
    let inspectCount = 0
    const fetchMock = makeFetch({
      inspect: async () => {
        inspectCount += 1
        return inspectCount === 1 ? first : json({ ...INSPECT, staging_id: 'stage-2', filename: 'second.csv' })
      },
    })
    vi.stubGlobal('fetch', fetchMock)
    renderPage()

    const input = screen.getByLabelText(/Ekspor CSV atau Excel/)
    await user.upload(input, new File(['a'], 'first.csv', { type: 'text/csv' }))
    await user.upload(input, new File(['b'], 'second.csv', { type: 'text/csv' }))

    expect((await screen.findAllByText(/second\.csv/)).length).toBeGreaterThan(0)
    resolveFirst?.(json({ ...INSPECT, staging_id: 'stage-1', filename: 'first.csv' }))
    await waitFor(() => expect(screen.queryAllByText(/first\.csv/)).toHaveLength(0))
    expect(screen.getAllByText(/second\.csv/).length).toBeGreaterThan(0)
  })
})

describe('UploadPage transaction-type filter', () => {
  const INSPECT_WITH_TYPE: UploadInspectResult = {
    ...INSPECT,
    n_columns: 5,
    columns: [...INSPECT.columns, 'txn_type'],
    suggested_mapping: { ...INSPECT.suggested_mapping, transaction_type_field: 'txn_type' },
    transaction_type_values: ['Purchase', 'Refund', 'Withdrawal'],
  }

  it('prefills the suggested type column with Purchase and sends both fields', async () => {
    const user = userEvent.setup()
    const fetchMock = makeFetch({ inspect: async () => json(INSPECT_WITH_TYPE) })
    vi.stubGlobal('fetch', fetchMock)
    renderPage()
    await selectFile(user)

    expect(screen.getByRole('combobox', { name: /Kolom tipe transaksi/ })).toHaveValue('txn_type')
    expect(screen.getByRole('combobox', { name: /Nilai yang dianalisis/ })).toHaveValue('Purchase')

    await user.click(screen.getByRole('button', { name: /Bangun dataset analisis/ }))
    await waitFor(() => expect(screen.getByText('Sesi siap')).toBeInTheDocument())

    const uploadCall = fetchMock.mock.calls.find(([url]) => url === '/api/upload')
    const body = (uploadCall?.[1] as RequestInit).body as FormData
    expect(body.get('transaction_type_field')).toBe('txn_type')
    expect(body.get('transaction_type_values')).toBe('Purchase')
  })

  it('sends no type fields when the filter is disabled', async () => {
    const user = userEvent.setup()
    const fetchMock = makeFetch({ inspect: async () => json(INSPECT_WITH_TYPE) })
    vi.stubGlobal('fetch', fetchMock)
    renderPage()
    await selectFile(user)

    await user.selectOptions(
      screen.getByRole('combobox', { name: /Kolom tipe transaksi/ }),
      '',
    )
    expect(screen.queryByRole('combobox', { name: /Nilai yang dianalisis/ })).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: /Bangun dataset analisis/ }))
    await waitFor(() => expect(screen.getByText('Sesi siap')).toBeInTheDocument())

    const uploadCall = fetchMock.mock.calls.find(([url]) => url === '/api/upload')
    const body = (uploadCall?.[1] as RequestInit).body as FormData
    expect(body.get('transaction_type_field')).toBeNull()
    expect(body.get('transaction_type_values')).toBeNull()
  })

  it('falls back to the first available value when the file has no Purchase rows', async () => {
    const user = userEvent.setup()
    vi.stubGlobal(
      'fetch',
      makeFetch({
        inspect: async () =>
          json({ ...INSPECT_WITH_TYPE, transaction_type_values: ['Refund', 'Withdrawal'] }),
      }),
    )
    renderPage()
    await selectFile(user)

    expect(screen.getByRole('combobox', { name: /Nilai yang dianalisis/ })).toHaveValue('Refund')
    expect(screen.getByText(/Nilai 'Purchase' tidak ada pada kolom ini/)).toBeInTheDocument()
  })

  it('rejects a type column that collides with a required column', async () => {
    const user = userEvent.setup()
    vi.stubGlobal('fetch', makeFetch({ inspect: async () => json(INSPECT_WITH_TYPE) }))
    renderPage()
    await selectFile(user)

    await user.selectOptions(
      screen.getByRole('combobox', { name: /Kolom tipe transaksi/ }),
      'amount',
    )
    await user.click(screen.getByRole('button', { name: /Bangun dataset analisis/ }))

    expect(screen.getByRole('alert')).toHaveTextContent(
      'Kolom tipe transaksi harus berbeda dari kolom pelanggan, tanggal, jumlah, dan ID transaksi.',
    )
  })

  it('filters the analysis preview to the selected type and mapped columns', async () => {
    const user = userEvent.setup()
    const uploadedWithType: UploadResult = {
      ...UPLOADED,
      n_columns: 5,
      columns: [...UPLOADED.columns, 'txn_type'],
      preview: [
        { customer_id: 'C1', txn_date: '2024-01-01', amount: 1000, txn_id: 'T1', txn_type: 'Refund' },
        { customer_id: 'C2', txn_date: '2024-01-02', amount: 2000, txn_id: 'T2', txn_type: 'Purchase' },
        { customer_id: 'C3', txn_date: '2024-01-03', amount: 3000, txn_id: 'T3', txn_type: 'Withdrawal' },
      ],
      field_mapping: {
        ...UPLOADED.field_mapping,
        transaction_type_field: 'txn_type',
        transaction_type_values: ['Purchase'],
      },
    }
    vi.stubGlobal(
      'fetch',
      makeFetch({
        inspect: async () => json(INSPECT_WITH_TYPE),
        upload: async () => json(uploadedWithType),
      }),
    )
    renderPage()
    await selectFile(user)

    await user.click(screen.getByRole('button', { name: /Bangun dataset analisis/ }))
    await screen.findByText('Pratinjau data siap analisis')

    const panel = screen
      .getByRole('button', { name: /Pratinjau data siap analisis/ })
      .closest('section') as HTMLElement

    expect(
      within(panel).getByText(
        'Menampilkan sampel baris dan kolom terpilih yang akan diproses pada tahap clustering.',
      ),
    ).toBeInTheDocument()
    expect(within(panel).getByRole('columnheader', { name: 'ID Pelanggan' })).toBeInTheDocument()
    expect(within(panel).getByRole('columnheader', { name: 'Tanggal transaksi' })).toBeInTheDocument()
    expect(within(panel).getByRole('columnheader', { name: 'Jumlah transaksi' })).toBeInTheDocument()
    expect(within(panel).getByRole('columnheader', { name: 'ID Transaksi' })).toBeInTheDocument()
    expect(within(panel).getByRole('columnheader', { name: 'Tipe transaksi' })).toBeInTheDocument()
    // Unmapped raw columns are not echoed back in the analysis preview.
    expect(within(panel).queryByRole('columnheader', { name: 'customer_id' })).not.toBeInTheDocument()
    // Only the Purchase row survives the frontend filter.
    expect(within(panel).getAllByText('Purchase').length).toBeGreaterThan(0)
    expect(within(panel).getByText('2000')).toBeInTheDocument()
    expect(within(panel).queryByText('Refund')).not.toBeInTheDocument()
    expect(within(panel).queryByText('Withdrawal')).not.toBeInTheDocument()
  })

  it('explains when the first five raw rows contain no matching type', async () => {
    const user = userEvent.setup()
    const uploadedOnlyRefunds: UploadResult = {
      ...UPLOADED,
      n_columns: 5,
      columns: [...UPLOADED.columns, 'txn_type'],
      preview: [
        { customer_id: 'C1', txn_date: '2024-01-01', amount: 1000, txn_id: 'T1', txn_type: 'Refund' },
        { customer_id: 'C2', txn_date: '2024-01-02', amount: 2000, txn_id: 'T2', txn_type: 'Refund' },
      ],
      field_mapping: {
        ...UPLOADED.field_mapping,
        transaction_type_field: 'txn_type',
        transaction_type_values: ['Purchase'],
      },
    }
    vi.stubGlobal(
      'fetch',
      makeFetch({
        inspect: async () => json(INSPECT_WITH_TYPE),
        upload: async () => json(uploadedOnlyRefunds),
      }),
    )
    renderPage()
    await selectFile(user)

    await user.click(screen.getByRole('button', { name: /Bangun dataset analisis/ }))
    await screen.findByText('Pratinjau data siap analisis')

    const panel = screen
      .getByRole('button', { name: /Pratinjau data siap analisis/ })
      .closest('section') as HTMLElement

    expect(within(panel).getByText(/Tidak ada baris bertipe/)).toBeInTheDocument()
    expect(within(panel).queryByText('Refund')).not.toBeInTheDocument()
    expect(within(panel).getByText(/5 baris pertama file sebelum penyaringan/)).toBeInTheDocument()
  })
})

describe('UploadPage formatting', () => {
  it('shows em dashes for missing profile values', async () => {
    const user = userEvent.setup()
    vi.stubGlobal(
      'fetch',
      makeFetch({
        inspect: async () =>
          json({
            ...INSPECT,
            column_profiles: [
              {
                ...INSPECT.column_profiles[0],
                parse_rate: Number.NaN,
                null_percent: 0,
                unique: Number.NaN,
              },
            ],
          }),
      }),
    )
    renderPage()
    await selectFile(user)

    const table = screen.getByRole('button', { name: /Ringkasan kualitas kolom/ })
      .closest('section') as HTMLElement
    expect(within(table).getAllByText('—').length).toBeGreaterThanOrEqual(2)
  })
})
