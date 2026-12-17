import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import SensitivityPage from '@/pages/SensitivityPage'
import type { SessionInfo, SensitivityResult, VikorResult } from '@/lib/api'

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

const VIKOR: VikorResult = {
  v: 0.5,
  beta: 0.7,
  total_clusters: 2,
  cluster_evaluations: [
    {
      cluster_index: 0,
      centroid_norm: [0.2, 0.5, 0.8],
      strategy_distances: [0.4, 0.3, 0.2],
      recommended_ranking: [
        { alternative_index: 0, alternative_label: 'Diskon', rank: 1, Q: 0.1, is_valid_compromise: true },
        { alternative_index: 1, alternative_label: 'Cashback', rank: 2, Q: 0.2, is_valid_compromise: false },
        { alternative_index: 2, alternative_label: 'Loyalty', rank: 3, Q: 0.3, is_valid_compromise: false },
      ],
      valid_compromise_solutions: [0],
      sensitivity_analysis: {
        trs_full_percent: 80,
        trs_unique_percent: 60,
        baseline_v: 0.5,
        baseline_beta: 0,
      },
    },
    {
      cluster_index: 1,
      centroid_norm: [0.8, 0.5, 0.2],
      strategy_distances: [0.2, 0.3, 0.4],
      recommended_ranking: [
        { alternative_index: 1, alternative_label: 'Cashback', rank: 1, Q: 0.1, is_valid_compromise: true },
        { alternative_index: 0, alternative_label: 'Diskon', rank: 2, Q: 0.2, is_valid_compromise: false },
        { alternative_index: 2, alternative_label: 'Loyalty', rank: 3, Q: 0.3, is_valid_compromise: false },
      ],
      valid_compromise_solutions: [1],
      sensitivity_analysis: {
        trs_full_percent: 70,
        trs_unique_percent: 50,
        baseline_v: 0.5,
        baseline_beta: 0,
      },
    },
  ],
}

const V_VALUES = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
const BETA_VALUES = [...V_VALUES]

function buildReport(clusterIndex = 0): SensitivityResult {
  const cells: SensitivityResult['cells'] = []
  for (const v of V_VALUES) {
    for (const beta of BETA_VALUES) {
      const top = beta <= 0.3 ? 0 : 1
      const baselineTop = 0
      cells.push({
        v,
        beta,
        top_rank_alternative: top,
        spearman_rho: top === baselineTop ? 1 : 0.25,
        top_stable: top === baselineTop,
      })
    }
  }

  // The reference cell must exist at exactly (0.5, 0) for the UI to summarise it.
  const baseline = cells.find((cell) => cell.v === 0.5 && cell.beta === 0)
  if (baseline) {
    baseline.top_rank_alternative = 0
    baseline.top_stable = true
    baseline.spearman_rho = 1
  }

  return {
    trs_full_percent: clusterIndex === 0 ? 80 : 70,
    trs_unique_percent: clusterIndex === 0 ? 60 : 50,
    baseline_v: 0.5,
    baseline_beta: 0,
    v_values: V_VALUES,
    beta_values: BETA_VALUES,
    cells,
  }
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
      sensitivity: true,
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

type FetchOverrides = {
  session?: () => Promise<Response>
  vikor?: () => Promise<Response>
  report?: (url: string) => Promise<Response>
}

function installFetch(overrides: FetchOverrides = {}) {
  const fetchMock = vi.fn(async (url: string) => {
    if (url.startsWith('/api/session/')) {
      return overrides.session ? overrides.session() : json(sessionInfo())
    }
    if (url.startsWith('/api/vikor/result')) {
      return overrides.vikor ? overrides.vikor() : json(VIKOR)
    }
    if (url.startsWith('/api/sensitivity/report')) {
      if (overrides.report) return overrides.report(url)
      const cluster = new URLSearchParams(url.split('?')[1] ?? '').get('cluster_index')
      return json(buildReport(cluster === '1' ? 1 : 0))
    }
    throw new Error(`Unexpected request: ${url}`)
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

function renderPage() {
  return render(
    <MemoryRouter>
      <SensitivityPage />
    </MemoryRouter>,
  )
}

beforeEach(() => {
  window.localStorage.setItem('session_id', 'session-1')
})

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('SensitivityPage session states', () => {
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
    installFetch({
      session: async () => json({ detail: 'Sesi hilang', code: 'session_expired' }, 410),
    })
    renderPage()

    expect(await screen.findByRole('heading', { name: 'Sesi berakhir' })).toBeInTheDocument()
    expect(window.localStorage.getItem('session_id')).toBeNull()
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

  it('asks for a VIKOR run when no cached ranking exists', async () => {
    installFetch({ vikor: async () => json({ detail: 'Not ready', code: 'result_not_ready' }, 404) })
    renderPage()

    expect(await screen.findByRole('heading', { name: 'Hasil VIKOR diperlukan' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Jalankan peringkat VIKOR' })).toHaveAttribute(
      'href',
      '/vikor',
    )
  })

  it('surfaces a session expiry from the VIKOR read', async () => {
    installFetch({
      vikor: async () => json({ detail: 'Sesi hilang', code: 'session_expired' }, 410),
    })
    renderPage()

    expect(await screen.findByRole('heading', { name: 'Sesi berakhir' })).toBeInTheDocument()
    expect(window.localStorage.getItem('session_id')).toBeNull()
  })

  it('surfaces non-404 errors from the VIKOR read', async () => {
    installFetch({ vikor: async () => json({ detail: 'Cache VIKOR rusak' }, 500) })
    renderPage()

    expect(await screen.findByRole('alert')).toHaveTextContent('Cache VIKOR rusak')
  })
})

describe('SensitivityPage report', () => {
  it('renders the baseline metrics, distribution and the full 11×11 heatmap', async () => {
    const user = userEvent.setup()
    installFetch()
    renderPage()

    expect(await screen.findByText('Titik referensi')).toBeInTheDocument()
    expect(screen.getByText('v 0,5 · β 0,0')).toBeInTheDocument()
    expect(screen.getByText('#1 tetap')).toBeInTheDocument()
    expect(screen.getByText('80,0%')).toBeInTheDocument()
    expect(screen.getByText('60,0%')).toBeInTheDocument()

    expect(
      screen.getByRole('heading', { name: 'Kapan #1 berubah? · cluster 1' }),
    ).toBeInTheDocument()
    expect(screen.getByText(/menempatkan/)).toBeInTheDocument()
    expect(screen.getByText('referensi #1')).toBeInTheDocument()

    expect(screen.getByText('Jelajahi sapuan lengkap 11×11')).toBeInTheDocument()
    await user.click(
      screen.getByRole('button', { name: 'Jelajahi sapuan lengkap 11×11' }),
    )
    const cells = screen.getAllByRole('button', { name: /^v .* · β .* · #1/ })
    expect(cells).toHaveLength(121)
    expect(cells.some((cell) => cell.getAttribute('title')?.includes('#1 tetap'))).toBe(true)
    expect(cells.some((cell) => cell.getAttribute('title')?.includes('#1 berubah'))).toBe(true)

    expect(screen.getByRole('link', { name: 'Kembali ke peringkat VIKOR' })).toHaveAttribute(
      'href',
      '/vikor',
    )
    expect(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}')).toMatchObject({
      sensitivity: 'done',
    })
  })

  it('leaves a gap when the sensitivity matrix is incomplete', async () => {
    const user = userEvent.setup()
    installFetch({
      report: async () => {
        const report = buildReport()
        report.cells = report.cells.filter((cell) => !(cell.v === 0.3 && cell.beta === 0.4))
        return json(report)
      },
    })
    renderPage()

    await screen.findByText('Titik referensi')
    await user.click(
      screen.getByRole('button', { name: 'Jelajahi sapuan lengkap 11×11' }),
    )
    expect(screen.getAllByRole('button', { name: /^v .* · β .* · #1/ })).toHaveLength(120)
  })

  it('selects a heatmap cell and shows its detail', async () => {
    const user = userEvent.setup()
    installFetch()
    renderPage()

    await screen.findByText('Titik referensi')
    await user.click(
      screen.getByRole('button', { name: 'Jelajahi sapuan lengkap 11×11' }),
    )
    // The reference cell is selected by default.
    expect(screen.getByText('Tetap')).toBeInTheDocument()

    const changing = screen.getAllByRole('button', { name: /#1 berubah/ })[0]
    await user.click(changing)

    expect(screen.getByText('Berubah')).toBeInTheDocument()
    const detail = screen.getByText('0,2500').closest('dl')
    expect(detail).not.toBeNull()
    expect(within(detail as HTMLElement).getByText('Spearman ρ')).toBeInTheDocument()
    expect(within(detail as HTMLElement).getByText('Berubah')).toBeInTheDocument()
  })

  it('refetches the report when another cluster is selected', async () => {
    const user = userEvent.setup()
    const fetchMock = installFetch()
    renderPage()

    await screen.findByText('Titik referensi')
    await user.click(screen.getByRole('button', { name: 'Cluster 2' }))

    expect(
      await screen.findByRole('heading', { name: 'Kapan #1 berubah? · cluster 2' }),
    ).toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/sensitivity/report?session_id=session-1&cluster_index=1',
      expect.anything(),
    )
    expect(await screen.findByText('70,0%')).toBeInTheDocument()
  })

  it('reports a report failure and keeps the cluster selector usable', async () => {
    installFetch({
      report: async () => json({ detail: 'Cache rusak' }, 500),
    })
    renderPage()

    expect(await screen.findByRole('alert')).toHaveTextContent('Cache rusak')
    expect(screen.getByText(/Sapuan tersimpan bersifat per cluster/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Cluster 2' })).toBeInTheDocument()
    expect(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}')).toMatchObject({
      sensitivity: 'error',
    })
  })

  it('handles the session expiring during the report load', async () => {
    installFetch({
      report: async () => json({ detail: 'Sesi hilang', code: 'session_expired' }, 410),
    })
    renderPage()

    expect(await screen.findByRole('heading', { name: 'Sesi berakhir' })).toBeInTheDocument()
    expect(window.localStorage.getItem('session_id')).toBeNull()
  })
})
