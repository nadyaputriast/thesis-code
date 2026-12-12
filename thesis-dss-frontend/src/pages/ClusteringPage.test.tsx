import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import ClusteringPage from '@/pages/ClusteringPage'
import type { ClusteringResult, SessionInfo, StageReport } from '@/lib/api'

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

const TRACE = {
  feature: 'Recency',
  skewness_before: 1.5,
  log1p_applied: true,
  skewness_after: 0.4,
  iqr_lower: 0,
  iqr_upper: 50,
  capped_count: 2,
  capped_percent: 2,
  mean_before_zscore: 10,
  std_before_zscore: 5,
  raw_min: 0,
  raw_max: 60,
  raw_mean: 12,
  histogram_before: { bin_edges: [0, 10, 20], counts: [5, 3], mean: 10, std: 5, n: 8 },
  histogram_after: { bin_edges: [0, 1, 2], counts: [6, 2], mean: 1, std: 0.5, n: 8 },
}

const STAGES: StageReport[] = [
  {
    key: 'cleaning',
    title: 'Pembersihan data',
    applied: true,
    summary: 'Baris tidak valid dibuang.',
    rows_before: 100,
    rows_after: 95,
    metrics: [
      { label: 'Duplikat', value: 2 },
      { label: 'Tanggal tidak valid', value: 3 },
    ],
  },
  {
    key: 'integration',
    title: 'Integrasi data',
    applied: false,
    summary: 'Satu file transaksi.',
    rows_before: null,
    rows_after: null,
    metrics: [],
  },
  {
    key: 'reduction',
    title: 'Reduksi data',
    applied: true,
    summary: 'Agregasi per pelanggan.',
    rows_before: 95,
    rows_after: 8,
    metrics: [{ label: 'Fitur', value: 'RFM/LRFM' }],
  },
  {
    key: 'transformation',
    title: 'Transformasi data',
    applied: true,
    summary: 'log1p, IQR, z-score.',
    rows_before: null,
    rows_after: null,
    metrics: [],
    models: {
      RFM: {
        k_range: { min: 2, max: 6 },
        silhouette_sampled: true,
        silhouette_sample_size: 8,
        features: [TRACE],
      },
      LRFM: {
        k_range: { min: 2, max: 6 },
        silhouette_sampled: false,
        silhouette_sample_size: null,
        features: [TRACE],
      },
    },
  },
]

const RFM_DETAILS = {
  optimal_k: 3,
  silhouette_score: 0.42,
  silhouette_sampled: false,
  silhouette_sample_size: null,
  wcss: 120,
  centroids_raw: [
    [3, 9, 900],
    [40, 2, 120],
    [15, 5, 400],
  ],
  labels: [0, 0, 1, 2, 2, 2, 0, 1],
  cluster_sizes: [3, 2, 3],
  data_min: [0, 0, 0],
  data_max: [50, 12, 1200],
  k_range: { min: 2, max: 6 },
  elbow_curve: [
    { k: 2, wcss: 300 },
    { k: 3, wcss: 120 },
    { k: 4, wcss: 90 },
  ],
  preprocessing_trace: {
    log_method: 'log1p',
    skewness_threshold: 1,
    skewness_rule: 'abs(skew) > threshold',
    iqr_factor: 1.5,
    features: [TRACE],
  },
  feature_correlation: {
    features: ['Recency', 'Frequency', 'Monetary'],
    matrix: [
      [1, 0.2, 0.3],
      [0.2, 1, 0.8],
      [0.3, 0.8, 1],
    ],
  },
}

const LRFM_DETAILS = {
  ...RFM_DETAILS,
  optimal_k: 4,
  silhouette_score: 0.3,
  centroids_raw: [
    [300, 3, 9, 900],
    [40, 40, 2, 120],
    [90, 15, 5, 400],
  ],
  cluster_sizes: [4, 2, 2],
  labels: [0, 0, 1, 2, 2, 0, 0, 1],
  feature_correlation: {
    features: ['Length', 'Recency', 'Frequency', 'Monetary'],
    matrix: [
      [1, 0.1, 0.2, 0.3],
      [0.1, 1, 0.2, 0.3],
      [0.2, 0.2, 1, 0.8],
      [0.3, 0.3, 0.8, 1],
    ],
  },
}

const RESULT: ClusteringResult = {
  status: 'ok',
  winning_model: 'RFM',
  winning_k: 3,
  winning_silhouette_score: 0.42,
  centroids_raw: RFM_DETAILS.centroids_raw,
  data_min: [0, 0, 0],
  data_max: [50, 12, 1200],
  cleaning_report: {
    missing_required: 0,
    invalid_date: 3,
    non_numeric: 0,
    non_positive: 0,
    duplicates: 2,
    total_rows: 100,
    kept_rows: 95,
    dropped_rows: 5,
    dedupe_key: 'txn_id',
  },
  preprocessing: {
    input_transaction_count: 100,
    valid_transaction_count: 95,
    duplicate_transaction_count: 2,
    unique_transaction_count: 93,
    transaction_count_after_deduplication: 95,
    customer_count: 8,
    reference_date: '2024-12-31',
    reference_date_source: 'max',
    date_range: { min: '2024-01-01', max: '2024-12-31', span_days: 365 },
    reduction: {
      input_transaction_rows: 100,
      analysis_ready_transaction_rows: 95,
      customer_feature_rows: 8,
      rfm_feature_count: 3,
      lrfm_feature_count: 4,
      row_reduction_percent: 92,
    },
    feature_preview: [
      { customer_id: 'C1', rfm: [3, 9, 900], lrfm: [300, 3, 9, 900] },
    ],
    stages: STAGES,
    timings: { cleaning_ms: 1500, total_ms: 500 },
  },
  rfm_details: RFM_DETAILS,
  lrfm_details: LRFM_DETAILS,
}

function jobStart(overrides: Record<string, unknown> = {}) {
  return {
    job_id: 'job-1',
    session_id: 'session-1',
    status: 'running',
    step: 'queued',
    progress_percent: 1,
    message: 'Proses clustering diantrekan dan akan segera dijalankan.',
    created_at: 1,
    updated_at: 1,
    ...overrides,
  }
}

function jobStatus(overrides: Record<string, unknown> = {}) {
  return {
    ...jobStart(),
    status: 'completed',
    step: 'completed',
    progress_percent: 100,
    message: 'Clustering selesai.',
    error: null,
    result: RESULT,
    finished_at: 2,
    ...overrides,
  }
}

function sessionInfo(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    session_id: 'session-1',
    valid: true,
    created_at: 1,
    last_activity: 2,
    expires_in_seconds: 600,
    stages: {
      upload: true,
      clustering: true,
      fahp: false,
      vikor: false,
      sensitivity: false,
    },
    upload: {
      ...{
        n_rows: 100,
        n_columns: 4,
        columns: ['customer_id'],
        preview: [],
        status: 'ready',
        session_id: 'session-1',
        filename: 'transactions.csv',
        field_mapping: {},
        quality: {
          date_parse_rate: 1,
          amount_valid_rate: 1,
          distinct_customers_in_sample: 8,
          sample_rows: 100,
          kept_columns: ['customer_id'],
        },
        warnings: [],
      },
    },
    ...overrides,
  }
}

function installFetch(
  overrides: {
    session?: () => Promise<Response>
    result?: () => Promise<Response>
    run?: () => Promise<Response>
    status?: () => Promise<Response>
    active?: () => Promise<Response>
  } = {},
) {
  const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
    if (url.startsWith('/api/session/')) {
      return overrides.session ? overrides.session() : json(sessionInfo())
    }
    if (url.startsWith('/api/clustering/active')) {
      return (
        overrides.active ??
        (() =>
          json(
            { detail: 'No active clustering job.', code: 'no_active_job' },
            404,
          ))
      )()
    }
    if (url.startsWith('/api/clustering/status/')) {
      return overrides.status ? overrides.status() : json(jobStatus())
    }
    if (url.startsWith('/api/clustering/result')) {
      return overrides.result ? overrides.result() : json(RESULT)
    }
    if (url.startsWith('/api/clustering/compare') && init?.method === 'POST') {
      return overrides.run ? overrides.run() : json(jobStart())
    }
    throw new Error(`Unexpected request: ${init?.method ?? 'GET'} ${url}`)
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

function renderPage() {
  return render(
    <MemoryRouter>
      <ClusteringPage />
    </MemoryRouter>,
  )
}

function technicalDetailsButton() {
  return screen.getByRole('button', { name: /Detail statistik & validasi model/ })
}

const JOB_STORAGE_KEY = 'clustering_job_id:session-1'

afterEach(() => {
  vi.unstubAllGlobals()
  window.localStorage.clear()
  window.sessionStorage.clear()
})

describe('ClusteringPage session states', () => {
  it('prompts for an upload when no session exists', () => {
    renderPage()

    expect(screen.getByRole('heading', { name: 'Tidak ada sesi aktif' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Ke halaman unggah' })).toBeInTheDocument()
  })

  it('renders a checking state while the session validates', async () => {
    window.localStorage.setItem('session_id', 'session-1')
    installFetch({ session: () => new Promise<Response>(() => {}) })
    renderPage()

    expect(screen.getByText(/Memvalidasi sesi/)).toBeInTheDocument()
  })

  it('clears an expired session and offers a fresh upload', async () => {
    window.localStorage.setItem('session_id', 'session-1')
    window.localStorage.setItem('pipeline_status', '{"clustering":"done"}')
    installFetch({
      session: async () => json({ detail: 'Sesi hilang', code: 'session_expired' }, 410),
    })
    renderPage()

    expect(await screen.findByRole('heading', { name: 'Sesi berakhir' })).toBeInTheDocument()
    expect(window.localStorage.getItem('session_id')).toBeNull()
    expect(window.localStorage.getItem('pipeline_status')).toBeNull()
  })

  it('shows a regular error for non-session failures', async () => {
    window.localStorage.setItem('session_id', 'session-1')
    installFetch({ session: async () => json({ detail: 'Server sibuk' }, 500) })
    renderPage()

    expect(await screen.findByRole('alert')).toHaveTextContent('Server sibuk')
    expect(screen.getByText(/Server sibuk/)).toBeInTheDocument()
  })

  it('handles a cached result that disappears between calls', async () => {
    window.localStorage.setItem('session_id', 'session-1')
    installFetch({
      result: async () => json({ detail: 'Belum siap', code: 'result_not_ready' }, 404),
    })
    renderPage()

    expect(await screen.findByRole('button', { name: 'Jalankan perbandingan clustering' })).toBeInTheDocument()
    // The page remains usable and advertises the inconsistency.
    expect(screen.getByText(/Hasil tersimpan ada tetapi tidak dapat dimuat/)).toBeInTheDocument()
  })

  it('shows result load errors other than result_not_ready', async () => {
    window.localStorage.setItem('session_id', 'session-1')
    installFetch({ result: async () => json({ detail: 'Korup' }, 500) })
    renderPage()

    expect(await screen.findByRole('alert')).toHaveTextContent('Korup')
  })

  it('uses the message from a plain Error session failure', async () => {
    window.localStorage.setItem('session_id', 'session-1')
    installFetch({
      session: async () => {
        throw new Error('Soket putus')
      },
    })
    renderPage()

    expect(await screen.findByRole('alert')).toHaveTextContent('Soket putus')
  })

  it('uses a generic message for a non-Error session failure', async () => {
    window.localStorage.setItem('session_id', 'session-1')
    installFetch({
      session: async () => {
        throw 'boom'
      },
    })
    renderPage()

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Terjadi kesalahan tak terduga. Coba lagi.',
    )
  })

  it('clears the session when the cached result read expires', async () => {
    window.localStorage.setItem('session_id', 'session-1')
    installFetch({
      result: async () => json({ detail: 'Sesi hilang', code: 'session_expired' }, 410),
    })
    renderPage()

    expect(await screen.findByRole('heading', { name: 'Sesi berakhir' })).toBeInTheDocument()
    expect(window.localStorage.getItem('session_id')).toBeNull()
  })

  it('reacts to session changes across tabs and unmounts the workspace', async () => {
    window.localStorage.setItem('session_id', 'session-1')
    installFetch()
    renderPage()
    await screen.findByRole('heading', { name: 'Segmentasi nasabah (Clustering)' })

    window.localStorage.removeItem('session_id')
    window.dispatchEvent(new Event('session-updated'))

    expect(await screen.findByRole('heading', { name: 'Tidak ada sesi aktif' })).toBeInTheDocument()
  })
})

describe('ClusteringPage cached result', () => {
  beforeEach(() => {
    window.localStorage.setItem('session_id', 'session-1')
  })

  it('shows the main segmentation result first and keeps technical details collapsed', async () => {
    installFetch()
    const user = userEvent.setup()
    renderPage()

    expect(
      await screen.findByRole('heading', { name: 'Hasil segmentasi nasabah' }),
    ).toBeInTheDocument()
    expect(screen.getByText(/Ringkasan pembagian segmen nasabah/)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Ringkasan hasil segmentasi' })).toBeInTheDocument()
    expect(screen.getByText('Metode terpilih')).toBeInTheDocument()
    expect(screen.getByText('Jumlah klaster terpilih')).toBeInTheDocument()
    expect(screen.getByText('Total nasabah terklaster')).toBeInTheDocument()
    expect(screen.getByText('Skor kualitas klaster (Silhouette)')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Proporsi ukuran klaster' })).toBeInTheDocument()
    expect(
      screen.getByRole('heading', { name: 'Peta distribusi klaster 3D (R, F, M)' }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole('heading', {
        name: 'Profil karakteristik tiap klaster (Rata-rata RFM)',
      }),
    ).toBeInTheDocument()
    expect(screen.getByText(/Cluster 1:/)).toBeInTheDocument()
    expect(
      screen.getByRole('link', { name: 'Lanjut ke pembobotan FAHP' }),
    ).toBeInTheDocument()
    expect(screen.getByText(/Dataset:/)).toBeInTheDocument()
    expect(screen.getByText('transactions.csv')).toBeInTheDocument()

    const technical = technicalDetailsButton()
    expect(technical).toHaveAttribute('aria-expanded', 'false')
    expect(
      screen.queryByRole('heading', {
        name: 'Langkah 1 · Ringkasan pra-pemrosesan & audit pembersihan',
      }),
    ).not.toBeInTheDocument()

    await user.click(technical)

    expect(technical).toHaveAttribute('aria-expanded', 'true')
    expect(
      screen.getByRole('heading', {
        name: 'Langkah 1 · Ringkasan pra-pemrosesan & audit pembersihan',
      }),
    ).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Aturan parameter fitur RFM' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Analisis data eksploratif' })).toBeInTheDocument()
    expect(
      screen.getByRole('heading', {
        name: 'Langkah 2 · Perbandingan evaluasi jumlah klaster (k = 3–8)',
      }),
    ).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Validasi model terpilih' })).toBeInTheDocument()

    // Profile and cleaning evidence.
    expect(screen.getByText('Transaksi dalam file')).toBeInTheDocument()
    expect(screen.getByText('2024-01-01 → 2024-12-31')).toBeInTheDocument()
    expect(screen.getByText('365 hari')).toBeInTheDocument()
    expect(screen.getByText(/duplikat 2/)).toBeInTheDocument()
    expect(screen.getByText(/tanggal tidak valid 3/)).toBeInTheDocument()

    // Correlation heatmaps.
    expect(screen.getByText('Korelasi RFM')).toBeInTheDocument()
    expect(screen.getByText('Korelasi LRFM')).toBeInTheDocument()
  })

  it('switches preprocessing stages and shows stage evidence', async () => {
    installFetch()
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole('heading', { name: 'Hasil segmentasi nasabah' })
    await user.click(technicalDetailsButton())

    expect(
      screen.getByRole('heading', {
        name: 'Langkah 1 · Ringkasan pra-pemrosesan & audit pembersihan',
      }),
    ).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: /1 · Pembersihan data/ })).toBeInTheDocument()
    expect(screen.getByText(/Baris sebelum:/)).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: /Integrasi data/ }))
    expect(screen.getByText(/tidak dijalankan untuk dataset ini/)).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: /Transformasi data/ }))
    expect(screen.getByText(/Diterapkan per fitur/)).toBeInTheDocument()
    expect(screen.getByText(/Kemiringan sebelum dan sesudah transformasi/)).toBeInTheDocument()
    expect(screen.getByText(/Silhouette untuk RFM diperkirakan/)).toBeInTheDocument()
    expect(screen.getByText('Distribusi fitur')).toBeInTheDocument()
  })

  it('opens the elbow evidence and technical detail panels', async () => {
    installFetch()
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole('heading', { name: 'Hasil segmentasi nasabah' })
    await user.click(technicalDetailsButton())

    await user.click(screen.getByRole('button', { name: /Bukti langkah 2/ }))
    expect(screen.getByRole('img', { name: /^RFM — Metode elbow/ })).toBeInTheDocument()
    expect(screen.getByRole('img', { name: /^LRFM — Metode elbow/ })).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: /Detail teknis/ }))
    expect(screen.getByRole('heading', { name: 'Profil cluster RFM (model terpilih)' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Sampel fitur (mentah, sebelum transformasi)' })).toBeInTheDocument()
  })

  it('opens the timing detail', async () => {
    installFetch()
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole('heading', { name: 'Hasil segmentasi nasabah' })
    await user.click(technicalDetailsButton())

    await user.click(screen.getByRole('button', { name: /Rincian waktu proses/ }))
    expect(screen.getAllByText('Pembersihan data').length).toBeGreaterThanOrEqual(2)
    expect(screen.getByText('1.50 s')).toBeInTheDocument()
    expect(screen.getByText('500 ms')).toBeInTheDocument()
  })

  it('warns when the winning silhouette overlaps substantially', async () => {
    installFetch({
      result: async () =>
        json({ ...RESULT, winning_silhouette_score: 0.1, rfm_details: { ...RFM_DETAILS, silhouette_score: 0.1 } }),
    })
    const user = userEvent.setup()
    renderPage()

    await screen.findByRole('heading', { name: 'Hasil segmentasi nasabah' })
    await user.click(technicalDetailsButton())

    expect(await screen.findByText(/Skor silhouette di bawah 0,25/)).toBeInTheDocument()
  })

  it('explains older cached results without EDA fields', async () => {
    installFetch({
      result: async () =>
        json({
          ...RESULT,
          preprocessing: { ...RESULT.preprocessing, date_range: null },
          rfm_details: { ...RFM_DETAILS, feature_correlation: null },
          lrfm_details: { ...LRFM_DETAILS, feature_correlation: null },
        }),
    })
    const user = userEvent.setup()
    renderPage()

    await screen.findByRole('heading', { name: 'Hasil segmentasi nasabah' })
    await user.click(technicalDetailsButton())

    expect(
      await screen.findByText(/Hasil tersimpan ini dibuat sebelum kolom EDA ditambahkan/),
    ).toBeInTheDocument()
    expect(screen.getAllByText(/Korelasi RFM tidak tersedia/).length).toBeGreaterThan(0)
  })

  it('renders the LRFM dashboard and profile when LRFM wins', async () => {
    installFetch({
      result: async () =>
        json({
          ...RESULT,
          winning_model: 'LRFM',
          winning_k: 4,
          winning_silhouette_score: 0.3,
          centroids_raw: LRFM_DETAILS.centroids_raw,
          data_min: [0, 0, 0, 0],
          data_max: [365, 50, 12, 1200],
        }),
    })
    renderPage()

    expect(await screen.findByRole('heading', { name: 'Ringkasan hasil segmentasi' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Proporsi ukuran klaster' })).toBeInTheDocument()
    expect(
      screen.getByRole('heading', {
        name: 'Profil karakteristik tiap klaster (Rata-rata LRFM)',
      }),
    ).toBeInTheDocument()
  })

  it('ignores a stale stored job id when a cached result exists', async () => {
    window.sessionStorage.setItem(JOB_STORAGE_KEY, 'job-stale')
    installFetch({
      status: async () =>
        json({ detail: 'Clustering job tidak ditemukan.', code: 'job_not_found' }, 404),
    })
    renderPage()

    expect(
      await screen.findByRole('heading', { name: 'Hasil segmentasi nasabah' }),
    ).toBeInTheDocument()
    await waitFor(() => expect(window.sessionStorage.getItem(JOB_STORAGE_KEY)).toBeNull())
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(
      screen.getByRole('button', { name: 'Jalankan ulang perbandingan clustering' }),
    ).toBeEnabled()
  })

  it('renders cleaning reasons and correlation fallbacks from partial results', async () => {
    installFetch({
      result: async () =>
        json({
          ...RESULT,
          cleaning_report: {
            ...RESULT.cleaning_report,
            missing_required: 1,
            non_numeric: 2,
            non_positive: 3,
          },
          rfm_details: {
            ...RFM_DETAILS,
            feature_correlation: {
              features: ['Recency', 'Frequency', 'Monetary'],
              matrix: [
                [1, null, 0.01],
                [null, 1, -0.5],
                [0.01, -0.5, 1],
              ],
            },
          },
          lrfm_details: {
            ...LRFM_DETAILS,
            feature_correlation: {
              features: ['Length', 'Recency', 'Frequency', 'Monetary'],
              matrix: [
                [1, null, 0.01, -0.5],
                [null, 1, 0.01, -0.5],
                [0.01, 0.01, 1, -0.5],
                [-0.5, -0.5, -0.5, 1],
              ],
            },
          },
        }),
    })
    const user = userEvent.setup()
    renderPage()

    await screen.findByRole('heading', { name: 'Hasil segmentasi nasabah' })
    await user.click(technicalDetailsButton())

    expect(await screen.findByText(/hilang 1/)).toBeInTheDocument()
    expect(screen.getByText(/non-numerik 2/)).toBeInTheDocument()
    expect(screen.getByText(/non-positif 3/)).toBeInTheDocument()
    expect(screen.getAllByTitle(/Tidak terdefinisi/).length).toBeGreaterThan(0)
    expect(screen.getAllByText('0,01').length).toBeGreaterThan(0)
    expect(screen.getAllByText('-0,50').length).toBeGreaterThan(0)
  })

  it('shows fallbacks for missing or unplottable EDA evidence', async () => {
    const missingHistogramTrace = {
      ...TRACE,
      feature: 'Recency',
      histogram_before: undefined,
      histogram_after: undefined,
    }
    const unplottableTrace = {
      ...TRACE,
      feature: 'Frequency',
      histogram_before: { ...TRACE.histogram_before, mean: null, std: null },
      histogram_after: { ...TRACE.histogram_after, mean: null, std: null },
    }
    const stages = STAGES.map((stage) =>
      stage.key === 'transformation'
        ? {
            ...stage,
            models: {
              RFM: { ...stage.models!.RFM, features: [missingHistogramTrace, unplottableTrace] },
              LRFM: { ...stage.models!.LRFM, features: [missingHistogramTrace, unplottableTrace] },
            },
          }
        : stage,
    )

    installFetch({
      result: async () =>
        json({
          ...RESULT,
          preprocessing: { ...RESULT.preprocessing, stages },
          rfm_details: {
            ...RFM_DETAILS,
            elbow_curve: [],
            preprocessing_trace: {
              ...RFM_DETAILS.preprocessing_trace,
              features: [missingHistogramTrace, unplottableTrace],
            },
          },
          lrfm_details: {
            ...LRFM_DETAILS,
            elbow_curve: [],
            preprocessing_trace: {
              ...LRFM_DETAILS.preprocessing_trace,
              features: [missingHistogramTrace, unplottableTrace],
            },
          },
        }),
    })
    const user = userEvent.setup()
    renderPage()

    await screen.findByRole('heading', { name: 'Hasil segmentasi nasabah' })
    await user.click(technicalDetailsButton())
    await user.click(screen.getByRole('button', { name: /Transformasi data/ }))

    expect(
      screen.getAllByText(/Hasil tersimpan ini tidak memiliki histogram/).length,
    ).toBeGreaterThan(0)
    expect(screen.getAllByText(/Histogram mentah tidak tersedia/).length).toBeGreaterThan(0)
    expect(screen.getAllByText('Tidak ada nilai berhingga untuk diplot.').length).toBeGreaterThan(0)

    await user.click(screen.getByRole('button', { name: /Bukti langkah 2/ }))
    expect(
      screen.getAllByText(/Kurva elbow tidak tersedia untuk proses ini/).length,
    ).toBeGreaterThan(0)
  })

  it('explains when the winning model has no centroid table', async () => {
    installFetch({
      result: async () =>
        json({
          ...RESULT,
          rfm_details: { ...RFM_DETAILS, centroids_raw: [] },
        }),
    })
    const user = userEvent.setup()
    renderPage()

    await screen.findByRole('heading', { name: 'Hasil segmentasi nasabah' })
    await user.click(technicalDetailsButton())
    await user.click(screen.getByRole('button', { name: /Detail teknis/ }))

    expect(screen.getByText('Data centroid tidak ada dalam respons ini.')).toBeInTheDocument()
  })
})

describe('ClusteringPage run', () => {
  beforeEach(() => {
    window.localStorage.setItem('session_id', 'session-1')
  })

  it('runs the comparison and stores the completed progress', async () => {
    const fetchMock = installFetch({
      session: async () => json(sessionInfo({ stages: { ...sessionInfo().stages, clustering: false } })),
    })
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole('button', { name: 'Jalankan perbandingan clustering' }))

    expect(
      await screen.findByRole('heading', { name: 'Hasil segmentasi nasabah' }),
    ).toBeInTheDocument()
    expect(fetchMock.mock.calls.some(([url]) => url.startsWith('/api/clustering/compare'))).toBe(true)
    expect(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}')).toEqual({
      clustering: 'done',
    })
  })

  it('retries a transient start failure without duplicating the job', async () => {
    let runCalls = 0
    installFetch({
      session: async () => json(sessionInfo({ stages: { ...sessionInfo().stages, clustering: false } })),
      run: async () => {
        runCalls += 1
        if (runCalls === 1) throw new Error('Koneksi terputus')
        return json(jobStart())
      },
    })
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole('button', { name: 'Jalankan perbandingan clustering' }))

    expect(await screen.findByText(/Mencoba memulai clustering lagi/)).toHaveTextContent(
      'percobaan 1/3',
    )
    expect(
      await screen.findByRole(
        'heading',
        { name: 'Hasil segmentasi nasabah' },
        { timeout: 4000 },
      ),
    ).toBeInTheDocument()
    expect(runCalls).toBe(2)
  }, 8000)

  it('reports a failed start request and stores the error badge', async () => {
    installFetch({
      session: async () => json(sessionInfo({ stages: { ...sessionInfo().stages, clustering: false } })),
      run: async () => json({ detail: 'Clustering gagal', code: 'pipeline_error' }, 400),
    })
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole('button', { name: 'Jalankan perbandingan clustering' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Clustering gagal')
    expect(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}')).toEqual({
      clustering: 'error',
    })
  })

  it('shows the backend error when the background job fails', async () => {
    installFetch({
      session: async () => json(sessionInfo({ stages: { ...sessionInfo().stages, clustering: false } })),
      status: async () =>
        json(
          jobStatus({
            status: 'failed',
            step: 'failed',
            progress_percent: 40,
            message: 'Clustering gagal.',
            error: 'Hanya 1 pelanggan ditemukan.',
            result: null,
          }),
        ),
    })
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole('button', { name: 'Jalankan perbandingan clustering' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Hanya 1 pelanggan ditemukan.')
    expect(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}')).toEqual({
      clustering: 'error',
    })
  })

  it('shows the polling progress and disables the run button while the job runs', async () => {
    const pendingPoll = new Promise<Response>(() => {})
    installFetch({
      session: async () => json(sessionInfo({ stages: { ...sessionInfo().stages, clustering: false } })),
      status: () => pendingPoll,
    })
    const user = userEvent.setup()
    renderPage()

    const button = await screen.findByRole('button', {
      name: 'Jalankan perbandingan clustering',
    })
    await user.click(button)

    expect(await screen.findByRole('progressbar', { name: 'Progres clustering' })).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('Proses clustering diantrekan')
    expect(screen.getByRole('button', { name: 'Clustering sedang berjalan…' })).toBeDisabled()
  })

  it('persists the active job id and resumes polling after a remount', async () => {
    const pendingPoll = new Promise<Response>(() => {})
    installFetch({
      session: async () => json(sessionInfo({ stages: { ...sessionInfo().stages, clustering: false } })),
      status: () => pendingPoll,
    })
    const user = userEvent.setup()
    const first = renderPage()

    await user.click(await screen.findByRole('button', { name: 'Jalankan perbandingan clustering' }))
    await waitFor(() => expect(window.sessionStorage.getItem(JOB_STORAGE_KEY)).toBe('job-1'))
    first.unmount()

    installFetch({
      session: async () => json(sessionInfo({ stages: { ...sessionInfo().stages, clustering: false } })),
      status: async () =>
        json(
          jobStatus({
            status: 'running',
            step: 'cleaning',
            progress_percent: 30,
            message: 'Membersihkan data.',
            result: null,
            finished_at: null,
          }),
        ),
    })
    renderPage()

    expect(
      await screen.findByRole('progressbar', { name: 'Progres clustering' }),
    ).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('Membersihkan data.')
    expect(
      screen.getByRole('button', { name: 'Clustering sedang berjalan…' }),
    ).toBeDisabled()
    expect(window.sessionStorage.getItem(JOB_STORAGE_KEY)).toBe('job-1')
  })

  it('keeps the job id and retries after a transient polling failure', async () => {
    installFetch({
      session: async () => json(sessionInfo({ stages: { ...sessionInfo().stages, clustering: false } })),
      status: async () => {
        throw new Error('Koneksi terputus')
      },
    })
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole('button', { name: 'Jalankan perbandingan clustering' }))

    expect(await screen.findByText(/Mencoba lagi otomatis/)).toHaveTextContent(
      'percobaan 1/4',
    )
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Clustering sedang berjalan…' })).toBeDisabled()
    expect(window.sessionStorage.getItem(JOB_STORAGE_KEY)).toBe('job-1')
  })

  it('recovers from a transient polling failure without a refresh', async () => {
    let statusCalls = 0
    installFetch({
      session: async () => json(sessionInfo({ stages: { ...sessionInfo().stages, clustering: false } })),
      status: async () => {
        statusCalls += 1
        if (statusCalls === 1) throw new Error('Koneksi terputus')
        return json(jobStatus())
      },
    })
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole('button', { name: 'Jalankan perbandingan clustering' }))

    expect(await screen.findByText(/Mencoba lagi otomatis/)).toBeInTheDocument()
    expect(
      await screen.findByRole(
        'heading',
        { name: 'Hasil segmentasi nasabah' },
        { timeout: 7000 },
      ),
    ).toBeInTheDocument()
    expect(statusCalls).toBeGreaterThanOrEqual(2)
    expect(window.sessionStorage.getItem(JOB_STORAGE_KEY)).toBeNull()
  }, 10000)

  it('checks immediately when the browser comes back online', async () => {
    let statusCalls = 0
    installFetch({
      session: async () => json(sessionInfo({ stages: { ...sessionInfo().stages, clustering: false } })),
      status: async () => {
        statusCalls += 1
        if (statusCalls === 1) throw new Error('Koneksi terputus')
        return json(jobStatus())
      },
    })
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole('button', { name: 'Jalankan perbandingan clustering' }))
    expect(await screen.findByText(/Mencoba lagi otomatis/)).toBeInTheDocument()

    window.dispatchEvent(new Event('online'))

    expect(
      await screen.findByRole(
        'heading',
        { name: 'Hasil segmentasi nasabah' },
        { timeout: 2000 },
      ),
    ).toBeInTheDocument()
    expect(statusCalls).toBeGreaterThanOrEqual(2)
  })

  it('clears the stored job id once the job completes', async () => {
    installFetch({
      session: async () => json(sessionInfo({ stages: { ...sessionInfo().stages, clustering: false } })),
    })
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole('button', { name: 'Jalankan perbandingan clustering' }))

    expect(
      await screen.findByRole('heading', { name: 'Hasil segmentasi nasabah' }),
    ).toBeInTheDocument()
    expect(window.sessionStorage.getItem(JOB_STORAGE_KEY)).toBeNull()
  })

  it('clears the session when a run reports expiration', async () => {
    installFetch({
      session: async () => json(sessionInfo({ stages: { ...sessionInfo().stages, clustering: false } })),
      run: async () => json({ detail: 'Sesi hilang', code: 'session_expired' }, 404),
    })
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole('button', { name: 'Jalankan perbandingan clustering' }))

    expect(await screen.findByRole('heading', { name: 'Sesi berakhir' })).toBeInTheDocument()
    expect(window.localStorage.getItem('session_id')).toBeNull()
  })

  it('ignores a run result if the active session changed mid-flight', async () => {
    let resolveRun: ((response: Response) => void) | undefined
    const pending = new Promise<Response>((resolve) => {
      resolveRun = resolve
    })
    installFetch({
      session: async () => json(sessionInfo({ stages: { ...sessionInfo().stages, clustering: false } })),
      run: () => pending,
    })
    const user = userEvent.setup()
    renderPage()
    await user.click(await screen.findByRole('button', { name: 'Jalankan perbandingan clustering' }))

    window.localStorage.setItem('session_id', 'other-session')
    resolveRun?.(json(jobStart()))

    await waitFor(() =>
      expect(
        screen.queryByRole('heading', { name: 'Hasil segmentasi nasabah' }),
      ).not.toBeInTheDocument(),
    )
  })
})

describe('ClusteringPage cross-tab resume', () => {
  beforeEach(() => {
    window.localStorage.setItem('session_id', 'session-1')
  })

  it('attaches to a running job discovered from the server in a new tab', async () => {
    installFetch({
      session: async () => json(sessionInfo({ stages: { ...sessionInfo().stages, clustering: false } })),
      active: async () =>
        json(
          jobStatus({
            status: 'running',
            step: 'cleaning',
            progress_percent: 30,
            message: 'Membersihkan data.',
            result: null,
            finished_at: null,
          }),
        ),
      status: async () =>
        json(
          jobStatus({
            status: 'running',
            step: 'cleaning',
            progress_percent: 30,
            message: 'Membersihkan data.',
            result: null,
            finished_at: null,
          }),
        ),
    })
    renderPage()

    expect(
      await screen.findByRole('progressbar', { name: 'Progres clustering' }),
    ).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('Membersihkan data.')
    expect(
      screen.getByRole('button', { name: 'Clustering sedang berjalan…' }),
    ).toBeDisabled()
    expect(window.sessionStorage.getItem(JOB_STORAGE_KEY)).toBe('job-1')
  })

  it('does not surface an error when there is no active job to attach to', async () => {
    installFetch({
      session: async () => json(sessionInfo({ stages: { ...sessionInfo().stages, clustering: false } })),
    })
    renderPage()

    expect(
      await screen.findByRole('button', { name: 'Jalankan perbandingan clustering' }),
    ).toBeEnabled()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(
      screen.queryByRole('progressbar', { name: 'Progres clustering' }),
    ).not.toBeInTheDocument()
  })

  it('clears the session when active-job lookup reports expiration', async () => {
    installFetch({
      session: async () => json(sessionInfo({ stages: { ...sessionInfo().stages, clustering: false } })),
      active: async () =>
        json({ detail: 'Sesi hilang', code: 'session_expired' }, 404),
    })
    renderPage()

    expect(await screen.findByRole('heading', { name: 'Sesi berakhir' })).toBeInTheDocument()
    expect(window.localStorage.getItem('session_id')).toBeNull()
  })
})
