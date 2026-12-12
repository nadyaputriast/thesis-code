import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import VikorPage from '@/pages/VikorPage'
import { resetTasks } from '@/lib/busy'
import type {
  ClusteringResult,
  FahpResult,
  SessionInfo,
  VikorClusterEvaluation,
  VikorResult,
  VikorScenarioResult,
} from '@/lib/api'

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

const VIKOR_LABELS = [
  'Keuntungan',
  'Biaya',
  'Kemudahan',
  'Risiko_Finansial',
  'Risiko_Operasional',
  'Risiko_Reputasi',
  'Hubungan_NilaiEksklusif',
  'Hubungan_RetensiNasabah',
]

const CLUSTERING = {
  winning_model: 'RFM',
  winning_k: 2,
  winning_silhouette_score: 0.42,
  rfm_details: { cluster_sizes: [10, 20] },
  lrfm_details: { cluster_sizes: [10, 20] },
} as unknown as ClusteringResult

const FAHP: FahpResult = {
  weights_dict: Object.fromEntries(VIKOR_LABELS.map((label) => [label, 0.125])),
  vikor_weight_vector: VIKOR_LABELS.map((_, index) => 0.2 - index * 0.01),
  criteria_labels: VIKOR_LABELS,
  consistency_log: {},
}

function cluster(index: number, labels: string[]): VikorClusterEvaluation {
  return {
    cluster_index: index,
    centroid_norm: [0.2, 0.5, 0.8],
    strategy_distances: [0.4, 0.3, 0.2],
    recommended_ranking: labels.map((label, position) => ({
      alternative_index: position,
      alternative_label: label,
      rank: position + 1,
      Q: 0.1 * (position + 1),
      is_valid_compromise: position === 0,
    })),
    valid_compromise_solutions: [0],
    sensitivity_analysis: {
      trs_full_percent: 80,
      trs_unique_percent: 60,
      baseline_v: 0.5,
      baseline_beta: 0,
    },
  }
}

const VIKOR_RESULT: VikorResult = {
  v: 0.5,
  beta: 0.7,
  total_clusters: 2,
  cluster_evaluations: [
    cluster(0, ['Diskon', 'Cashback', 'Loyalty']),
    cluster(1, ['Cashback', 'Diskon', 'Loyalty']),
  ],
}

const SCENARIO_RESULT: VikorScenarioResult = {
  v: 0.8,
  beta: 0.7,
  total_clusters: 2,
  cluster_evaluations: [
    {
      cluster_index: 0,
      v: 0.8,
      beta: 0.7,
      strategy_distances: [0.4, 0.3, 0.2],
      top_1_alternative_index: 1,
      top_1_alternative_label: 'Cashback',
      full_ranking: [
        { alternative_index: 1, rank: 1, Q: 0.1, is_valid_compromise: true },
        { alternative_index: 0, rank: 2, Q: 0.2, is_valid_compromise: false },
        { alternative_index: 2, rank: 3, Q: 0.3, is_valid_compromise: false },
      ],
      compromise_solutions: [1],
    },
    {
      cluster_index: 1,
      v: 0.8,
      beta: 0.7,
      strategy_distances: [0.2, 0.3, 0.4],
      top_1_alternative_index: 1,
      top_1_alternative_label: 'Cashback',
      full_ranking: [
        { alternative_index: 1, rank: 1, Q: 0.1, is_valid_compromise: true },
        { alternative_index: 0, rank: 2, Q: 0.2, is_valid_compromise: false },
        { alternative_index: 2, rank: 3, Q: 0.3, is_valid_compromise: false },
      ],
      compromise_solutions: [1],
    },
  ],
}

function sessionInfo(): SessionInfo {
  return {
    session_id: 'session-1',
    valid: true,
    created_at: 1,
    last_activity: 2,
    expires_in_seconds: 600,
    stages: {
      upload: true,
      clustering: true,
      fahp: true,
      vikor: true,
      sensitivity: false,
    },
    upload: {
      n_rows: 100,
      n_columns: 4,
      columns: ['customer_id', 'txn_date', 'amount', 'txn_id'],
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
        kept_columns: ['customer_id', 'txn_date', 'amount', 'txn_id'],
      },
      warnings: [],
    },
  }
}

async function missing() {
  return json({ detail: 'Not ready', code: 'result_not_ready' }, 404)
}

type FetchOverrides = {
  session?: () => Promise<Response>
  clustering?: () => Promise<Response>
  fahp?: () => Promise<Response>
  result?: () => Promise<Response>
  calculate?: () => Promise<Response>
  scenario?: () => Promise<Response>
}

function installFetch(overrides: FetchOverrides = {}) {
  const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
    if (url.startsWith('/api/session/')) {
      return overrides.session ? overrides.session() : json(sessionInfo())
    }
    if (url.startsWith('/api/clustering/result')) {
      return overrides.clustering ? overrides.clustering() : json(CLUSTERING)
    }
    if (url.startsWith('/api/fahp/result')) {
      return overrides.fahp ? overrides.fahp() : json(FAHP)
    }
    if (url.startsWith('/api/vikor/result')) {
      return overrides.result ? overrides.result() : json(VIKOR_RESULT)
    }
    if (url.startsWith('/api/vikor/calculate') && init?.method === 'POST') {
      return overrides.calculate ? overrides.calculate() : json(VIKOR_RESULT)
    }
    if (url.startsWith('/api/vikor/scenario/all')) {
      return overrides.scenario ? overrides.scenario() : json(SCENARIO_RESULT)
    }
    throw new Error(`Unexpected request: ${init?.method ?? 'GET'} ${url}`)
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

function renderPage() {
  return render(
    <MemoryRouter>
      <VikorPage />
    </MemoryRouter>,
  )
}

beforeEach(() => {
  window.localStorage.setItem('session_id', 'session-1')
})

afterEach(() => {
  vi.unstubAllGlobals()
  resetTasks()
})

describe('VikorPage session states', () => {
  it('asks for an upload when no session exists', () => {
    window.localStorage.clear()
    renderPage()

    expect(screen.getByRole('heading', { name: 'Tidak ada sesi aktif' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Ke halaman unggah' })).toBeInTheDocument()
  })

  it('shows a checking state while validating', () => {
    installFetch({ session: () => new Promise<Response>(() => {}) })
    renderPage()

    expect(screen.getByText(/Memvalidasi sesi/)).toBeInTheDocument()
  })

  it('clears an expired session', async () => {
    window.localStorage.setItem('pipeline_status', '{"vikor":"done"}')
    installFetch({
      session: async () => json({ detail: 'Sesi hilang', code: 'session_expired' }, 410),
    })
    renderPage()

    expect(await screen.findByRole('heading', { name: 'Sesi berakhir' })).toBeInTheDocument()
    expect(window.localStorage.getItem('session_id')).toBeNull()
    expect(window.localStorage.getItem('pipeline_status')).toBeNull()
  })

  it('reports a non-session load failure', async () => {
    installFetch({ session: async () => json({ detail: 'Server sibuk' }, 500) })
    renderPage()

    expect(await screen.findByRole('alert')).toHaveTextContent('Server sibuk')
  })

  it('uses the message from a plain Error session failure', async () => {
    installFetch({
      session: async () => {
        throw new Error('Soket putus')
      },
    })
    renderPage()

    expect(await screen.findByRole('alert')).toHaveTextContent('Soket putus')
  })

  it('uses a generic message for a non-Error session failure', async () => {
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

  it('surfaces a session expiry from any optional cache read', async () => {
    installFetch({
      result: async () => json({ detail: 'Sesi hilang', code: 'session_expired' }, 410),
    })
    renderPage()

    expect(await screen.findByRole('heading', { name: 'Sesi berakhir' })).toBeInTheDocument()
    expect(window.localStorage.getItem('session_id')).toBeNull()
  })

  it('surfaces non-404 errors from optional cache reads', async () => {
    installFetch({
      clustering: async () => json({ detail: 'Cache clustering rusak' }, 500),
    })
    renderPage()

    expect(await screen.findByRole('alert')).toHaveTextContent('Cache clustering rusak')
  })
})

describe('VikorPage prerequisites', () => {
  it('disables the run and links to both missing steps', async () => {
    installFetch({
      clustering: missing,
      fahp: missing,
      result: missing,
    })
    renderPage()

    expect(await screen.findByRole('heading', { name: 'Prasyarat' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Jalankan clustering' })).toHaveAttribute(
      'href',
      '/clustering',
    )
    expect(screen.getByRole('link', { name: 'Hitung bobot' })).toHaveAttribute('href', '/fahp')
    expect(screen.getByText(/Kedua prasyarat diperlukan/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Hitung peringkat VIKOR' })).toBeDisabled()
  })

  it('rejects a FAHP leaf set that does not match the decision matrix', async () => {
    installFetch({
      fahp: async () => json({ ...FAHP, criteria_labels: ['A', 'B', 'C'] }),
      result: missing,
    })
    renderPage()

    expect(await screen.findByText(/Label daun kustom/)).toBeInTheDocument()
    expect(screen.getByText(/matriks keputusan default memiliki delapan kolom tetap/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Hitung peringkat VIKOR' })).toBeDisabled()
  })
})

describe('VikorPage calculation', () => {
  it('runs VIKOR at the base beta and renders the ranking', async () => {
    const user = userEvent.setup()
    const fetchMock = installFetch({ result: missing })
    renderPage()

    const button = await screen.findByRole('button', { name: 'Hitung peringkat VIKOR' })
    expect(button).toBeEnabled()
    await user.click(button)

    expect(await screen.findByRole('heading', { name: 'Hasil VIKOR termodifikasi' })).toBeInTheDocument()
    const post = fetchMock.mock.calls.find(
      ([url, init]) => String(url).startsWith('/api/vikor/calculate') && init?.method === 'POST',
    )
    expect(post?.[0]).toBe('/api/vikor/calculate?session_id=session-1&beta=0.8')
    expect(screen.getByText(/Dihitung dari hasil clustering dan FAHP saat ini/)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Cluster 1 · peringkat kompromi' })).toBeInTheDocument()
    expect(screen.getAllByText('Diskon').length).toBeGreaterThan(0)
    expect(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}')).toMatchObject({
      vikor: 'done',
    })
  })

  it('maps invalid_scenario to a slider-specific message and marks the step failed', async () => {
    const user = userEvent.setup()
    installFetch({
      result: missing,
      calculate: async () => json({ detail: 'bad beta', code: 'invalid_scenario' }, 400),
    })
    renderPage()

    await user.click(await screen.findByRole('button', { name: 'Hitung peringkat VIKOR' }))

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Parameter β tidak valid. Gunakan kelipatan 0,1 antara 0 dan 1.',
    )
    expect(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}')).toMatchObject({
      vikor: 'error',
    })
  })

  it('handles the session expiring during calculation', async () => {
    const user = userEvent.setup()
    installFetch({
      result: missing,
      calculate: async () => json({ detail: 'Sesi hilang', code: 'session_expired' }, 410),
    })
    renderPage()

    await user.click(await screen.findByRole('button', { name: 'Hitung peringkat VIKOR' }))

    expect(await screen.findByRole('heading', { name: 'Sesi berakhir' })).toBeInTheDocument()
    expect(window.localStorage.getItem('session_id')).toBeNull()
  })

  it('shows a generic calculation failure and marks the step failed', async () => {
    const user = userEvent.setup()
    installFetch({
      result: missing,
      calculate: async () => json({ detail: 'Perhitungan gagal' }, 500),
    })
    renderPage()

    await user.click(await screen.findByRole('button', { name: 'Hitung peringkat VIKOR' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Perhitungan gagal')
    expect(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}')).toMatchObject({
      vikor: 'error',
    })
  })
})

describe('VikorPage cached result', () => {
  it('loads the saved ranking, cluster chips and all-cluster table', async () => {
    installFetch()
    renderPage()

    expect(await screen.findByRole('heading', { name: 'Hasil VIKOR termodifikasi' })).toBeInTheDocument()
    expect(screen.getByText(/Dimuat dari hasil tersimpan untuk sesi ini/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Hitung ulang peringkat VIKOR' })).toBeInTheDocument()

    const chips = screen.getByRole('heading', { name: 'Pilih cluster' }).closest('section')
    expect(chips).not.toBeNull()
    expect(within(chips as HTMLElement).getAllByRole('button')).toHaveLength(2)
    expect(within(chips as HTMLElement).getByText('20 pelanggan')).toBeInTheDocument()

    expect(screen.getByRole('heading', { name: 'Semua cluster' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Lihat detail cluster 2' })).toBeInTheDocument()
  })

  it('switches to another cluster without refetching', async () => {
    const user = userEvent.setup()
    const fetchMock = installFetch()
    renderPage()

    await screen.findByRole('heading', { name: 'Cluster 1 · peringkat kompromi' })
    const before = fetchMock.mock.calls.length
    await user.click(screen.getByRole('button', { name: 'Lihat detail cluster 2' }))

    expect(screen.getByRole('heading', { name: 'Cluster 2 · peringkat kompromi' })).toBeInTheDocument()
    expect(fetchMock.mock.calls.length).toBe(before)
  })

  it('selects another cluster from the chip list', async () => {
    const user = userEvent.setup()
    installFetch()
    renderPage()

    await screen.findByRole('heading', { name: 'Cluster 1 · peringkat kompromi' })
    const section = screen.getByRole('heading', { name: 'Pilih cluster' }).closest('section') as HTMLElement
    const chip = within(section).getByRole('button', { name: /Cluster 2/ })

    await user.click(chip)

    expect(chip).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByRole('heading', { name: 'Cluster 2 · peringkat kompromi' })).toBeInTheDocument()
  })

  it('warns when an old cached result has no recorded base scenario', async () => {
    installFetch({
      result: async () => json({ ...VIKOR_RESULT, v: undefined, beta: undefined }),
    })
    renderPage()

    expect(
      await screen.findByText(/Hasil tersimpan ini dibuat sebelum skenario dasar dicatat/),
    ).toBeInTheDocument()
    expect(screen.getByText(/bawaan v = 0,5 dan β = 0,8/)).toBeInTheDocument()
  })
})

describe('VikorPage scenario explorer', () => {
  it('debounces a slider change into the cached scenario endpoint and merges the ranking', async () => {
    const fetchMock = installFetch()
    renderPage()

    await screen.findByRole('heading', { name: /Simulasi skenario keputusan/ })
    fireEvent.change(screen.getByLabelText(/^v \(bobot mayoritas\)/), { target: { value: '0.8' } })

    expect(
      await screen.findByText(/Menampilkan skenario v = 0,8, β = 0,7/),
    ).toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/vikor/scenario/all?session_id=session-1&v=0.8&beta=0.7',
      expect.anything(),
    )
    // The scenario response only reorders; labels are merged from the base result.
    expect(screen.getAllByText('Cashback').length).toBeGreaterThan(0)
  })

  it('returns to the base result when both sliders are back at their base values', async () => {
    installFetch()
    renderPage()

    await screen.findByRole('heading', { name: /Simulasi skenario keputusan/ })
    const v = screen.getByLabelText(/^v \(bobot mayoritas\)/)

    fireEvent.change(v, { target: { value: '0.8' } })
    await screen.findByText(/Menampilkan skenario v = 0,8, β = 0,7/)
    fireEvent.change(v, { target: { value: '0.5' } })

    expect(await screen.findByText(/Menampilkan hasil utama v = 0,5, β = 0,7/)).toBeInTheDocument()
  })

  it('returns to the base result when beta is moved back to its base value', async () => {
    installFetch({
      scenario: async () => json({ ...SCENARIO_RESULT, v: 0.5, beta: 0.5 }),
    })
    renderPage()

    await screen.findByRole('heading', { name: /Simulasi skenario keputusan/ })
    const beta = screen.getByLabelText(/^β \(komponen cluster\)/)

    fireEvent.change(beta, { target: { value: '0.5' } })
    await screen.findByText(/Menampilkan skenario v = 0,5, β = 0,5/)
    fireEvent.change(beta, { target: { value: '0.7' } })

    expect(await screen.findByText(/Menampilkan hasil utama v = 0,5, β = 0,7/)).toBeInTheDocument()
  })

  it('translates cached-scenario errors', async () => {
    installFetch({
      scenario: async () => json({ detail: 'result not ready', code: 'result_not_ready' }, 404),
    })
    renderPage()

    await screen.findByRole('heading', { name: /Simulasi skenario keputusan/ })
    fireEvent.change(screen.getByLabelText(/^β \(komponen cluster\)/), { target: { value: '0.5' } })

    expect(
      await screen.findByText(
        'Sapuan skenario belum tersedia untuk sesi ini. Hitung ulang VIKOR untuk membangun cache.',
      ),
    ).toBeInTheDocument()
  })

  it('clears the session when a scenario request expires mid-flight', async () => {
    installFetch({
      scenario: async () => json({ detail: 'Sesi hilang', code: 'session_expired' }, 410),
    })
    renderPage()

    await screen.findByRole('heading', { name: /Simulasi skenario keputusan/ })
    fireEvent.change(screen.getByLabelText(/^v \(bobot mayoritas\)/), { target: { value: '0.8' } })

    expect(await screen.findByRole('heading', { name: 'Sesi berakhir' })).toBeInTheDocument()
    expect(window.localStorage.getItem('session_id')).toBeNull()
  })

  it('translates invalid scenario, invalid cache and unexpected scenario errors', async () => {
    let response: () => Promise<Response> = async () =>
      json({ detail: 'bad', code: 'invalid_scenario' }, 400)
    installFetch({ scenario: () => response() })
    renderPage()

    await screen.findByRole('heading', { name: /Simulasi skenario keputusan/ })
    const v = screen.getByLabelText(/^v \(bobot mayoritas\)/)

    fireEvent.change(v, { target: { value: '0.8' } })
    expect(await screen.findByText(/Skenario v\/β tidak valid/)).toBeInTheDocument()

    response = async () => json({ detail: 'bad cache', code: 'invalid_cache' }, 500)
    fireEvent.change(v, { target: { value: '0.9' } })
    expect(await screen.findByText(/Cache VIKOR tidak konsisten/)).toBeInTheDocument()

    response = async () => json({ detail: 'Sapuan gagal total' }, 500)
    fireEvent.change(v, { target: { value: '1' } })
    expect(await screen.findByText('Sapuan gagal total')).toBeInTheDocument()
  })
})
