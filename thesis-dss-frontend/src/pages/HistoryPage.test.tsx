import { afterEach, describe, expect, it, vi } from 'vitest'
import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import HistoryPage from '@/pages/HistoryPage'

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

const RUNS = {
  total: 2,
  runs: [
    {
      run_id: 'run-1',
      company_name: 'Bank ABC',
      notes: 'Analisis pertama',
      saved_at: '2024-01-02T03:04:05Z',
      n_customers: 25,
      winning_model: 'RFM',
      winning_k: 3,
      winning_silhouette: 0.42,
    },
    {
      run_id: 'run-2',
      company_name: 'Bank ABC',
      notes: null,
      saved_at: '2024-02-02T03:04:05Z',
      n_customers: null,
      winning_model: null,
      winning_k: null,
      winning_silhouette: null,
    },
  ],
}

const DETAIL = {
  run: { ...RUNS.runs[0], company_id: 1 },
  clusters: [{ cluster_index: 0 }],
  rankings: [
    { cluster_index: 0, rank: 1, strategy_label: 'Strategi A', q_modified: 0.123456 },
    { cluster_index: 1, rank: 2, strategy_label: null, q_modified: 'not-a-number' },
  ],
  fahp_weights: [],
}

afterEach(() => {
  vi.unstubAllGlobals()
})

function installFetch(overrides: Record<string, () => Promise<Response>> = {}) {
  const mock = vi.fn(async (url: string, init?: RequestInit) => {
    if (overrides[url]) return overrides[url]()
    if (url === '/api/analysis/runs' && (!init || !init.method || init.method === 'GET')) {
      return json(RUNS)
    }
    if (url === '/api/analysis/runs/run-1') return json(DETAIL)
    if (url === '/api/analysis/runs/run-2' && init?.method === 'DELETE') {
      return json({ deleted: true })
    }
    throw new Error(`Unexpected request: ${init?.method ?? 'GET'} ${url}`)
  })
  vi.stubGlobal('fetch', mock)
  return mock
}

describe('HistoryPage', () => {
  it('loads and renders saved runs with placeholder values', async () => {
    installFetch()
    render(<HistoryPage />)

    expect(await screen.findByText('run-1')).toBeInTheDocument()
    expect(screen.getByText('Proses tersimpan · 2')).toBeInTheDocument()
    expect(screen.getByText('RFM')).toBeInTheDocument()
    expect(screen.getByText('Analisis pertama')).toBeInTheDocument()
    expect(screen.getByText('25')).toBeInTheDocument()
    // run-2 has no model, k, customers or notes.
    expect(screen.getAllByText('—').length).toBeGreaterThanOrEqual(4)
  })

  it('shows an error when the initial load fails', async () => {
    installFetch({ '/api/analysis/runs': async () => json({ detail: 'Token kedaluwarsa' }, 401) })
    render(<HistoryPage />)

    expect(await screen.findByRole('alert')).toHaveTextContent('Token kedaluwarsa')
  })

  it('uses a friendly fallback for a non-Error rejection', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue('boom'))
    render(<HistoryPage />)

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Riwayat analisis tidak dapat dimuat.',
    )
  })

  it('refreshes the list and reports busy state', async () => {
    let calls = 0
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        if (url !== '/api/analysis/runs') throw new Error(`Unexpected request: ${url}`)
        calls += 1
        if (calls === 1) return json(RUNS)
        return new Promise<Response>(() => {})
      }),
    )
    const user = userEvent.setup()
    render(<HistoryPage />)
    await screen.findByText('run-1')

    await user.click(screen.getByRole('button', { name: 'Segarkan' }))
    expect(screen.getByRole('button', { name: 'Menyegarkan…' })).toBeDisabled()
  })

  it('uses a friendly fallback when a manual refresh fails with a non-Error value', async () => {
    let calls = 0
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        if (url !== '/api/analysis/runs') throw new Error(`Unexpected request: ${url}`)
        calls += 1
        if (calls === 1) return json(RUNS)
        throw 'boom'
      }),
    )
    const user = userEvent.setup()
    render(<HistoryPage />)
    await screen.findByText('run-1')

    await user.click(screen.getByRole('button', { name: 'Segarkan' }))

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Riwayat analisis tidak dapat dimuat.',
    )
  })

  it('loads and renders a run detail', async () => {
    installFetch()
    const user = userEvent.setup()
    render(<HistoryPage />)
    await screen.findByText('run-1')

    await user.click(screen.getAllByRole('button', { name: 'Lihat' })[0])

    expect(await screen.findByText('Detail proses · run-1')).toBeInTheDocument()
    expect(screen.getByText('0.1235')).toBeInTheDocument()
    expect(screen.getAllByText('Strategi A')[0]).toBeInTheDocument()
    expect(screen.getByText('Rekomendasi #1')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Sedang dilihat' })).toBeInTheDocument()

    // Test cluster filtering tabs
    await user.click(screen.getByRole('button', { name: 'Cluster 1' }))
    expect(screen.getAllByText('Strategi A')[0]).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Cluster 2' }))
    const detailPanel = screen.getByRole('heading', { name: 'Peringkat strategi tersimpan' })
      .closest('section') as HTMLElement
    expect(within(detailPanel).queryByText('Strategi A')).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Semua Cluster' }))
    expect(screen.getAllByText('Strategi A')[0]).toBeInTheDocument()
    expect(within(detailPanel).getAllByText('—').length).toBeGreaterThan(0)
  })

  it('deletes a run after confirmation, clears its detail and reloads', async () => {
    const fetchMock = installFetch()
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    const user = userEvent.setup()
    render(<HistoryPage />)
    await screen.findByText('run-1')
    await user.click(screen.getAllByRole('button', { name: 'Lihat' })[0])
    await screen.findByText('Detail proses · run-1')

    const deleteButtons = screen.getAllByRole('button', { name: 'Hapus' })
    await user.click(deleteButtons[0])

    await waitFor(() =>
      expect(screen.queryByText('Detail proses · run-1')).not.toBeInTheDocument(),
    )
    expect(window.confirm).toHaveBeenCalledWith(
      'Hapus proses analisis run-1? Tindakan ini tidak dapat dibatalkan.',
    )
    const deleteCall = fetchMock.mock.calls.find(
      ([url, init]) => url === '/api/analysis/runs/run-1' && init?.method === 'DELETE',
    )
    expect(deleteCall).toBeTruthy()
    expect(fetchMock.mock.calls.filter(([url]) => url === '/api/analysis/runs').length).toBeGreaterThanOrEqual(2)
  })

  it('does not delete when the confirmation is cancelled', async () => {
    const fetchMock = installFetch()
    vi.spyOn(window, 'confirm').mockReturnValue(false)
    const user = userEvent.setup()
    render(<HistoryPage />)
    await screen.findByText('run-1')

    await user.click(screen.getAllByRole('button', { name: 'Hapus' })[0])

    expect(fetchMock.mock.calls.some(([, init]) => init?.method === 'DELETE')).toBe(false)
  })

  it('reports delete failures', async () => {
    installFetch({
      '/api/analysis/runs/run-1': async () => json({ detail: 'Tidak diizinkan' }, 403),
    })
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    const user = userEvent.setup()
    render(<HistoryPage />)
    await screen.findByText('run-1')

    await user.click(screen.getAllByRole('button', { name: 'Hapus' })[0])

    expect(await screen.findByRole('alert')).toHaveTextContent('Tidak diizinkan')
  })

  it('reports detail load failures', async () => {
    installFetch({
      '/api/analysis/runs/run-1': async () => json({ detail: 'Proses hilang' }, 404),
    })
    const user = userEvent.setup()
    render(<HistoryPage />)
    await screen.findByText('run-1')

    await user.click(screen.getAllByRole('button', { name: 'Lihat' })[0])

    expect(await screen.findByRole('alert')).toHaveTextContent('Proses hilang')
  })

  it('uses a friendly fallback when detail loading fails with a non-Error value', async () => {
    installFetch({
      '/api/analysis/runs/run-1': async () => {
        throw 'boom'
      },
    })
    const user = userEvent.setup()
    render(<HistoryPage />)
    await screen.findByText('run-1')

    await user.click(screen.getAllByRole('button', { name: 'Lihat' })[0])

    expect(await screen.findByRole('alert')).toHaveTextContent('Proses ini tidak dapat dimuat.')
  })

  it('uses a friendly fallback when deletion fails with a non-Error value', async () => {
    installFetch({
      '/api/analysis/runs/run-1': async () => {
        throw 'boom'
      },
    })
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    const user = userEvent.setup()
    render(<HistoryPage />)
    await screen.findByText('run-1')

    await user.click(screen.getAllByRole('button', { name: 'Hapus' })[0])

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Proses ini tidak dapat dihapus.',
    )
  })

  it('renders placeholders for missing detail fields', async () => {
    installFetch({
      '/api/analysis/runs/run-1': async () =>
        json({
          ...DETAIL,
          run: { ...DETAIL.run, winning_silhouette: null, notes: null },
          rankings: [
            { cluster_index: 0, rank: null, strategy_label: null, q_modified: null },
          ],
        }),
    })
    const user = userEvent.setup()
    render(<HistoryPage />)
    await screen.findByText('run-1')

    await user.click(screen.getAllByRole('button', { name: 'Lihat' })[0])

    const detailPanel = screen.getByRole('heading', { name: 'Peringkat strategi tersimpan' })
      .closest('section') as HTMLElement
    expect(within(detailPanel).getAllByText('—').length).toBeGreaterThanOrEqual(3)
  })
})
