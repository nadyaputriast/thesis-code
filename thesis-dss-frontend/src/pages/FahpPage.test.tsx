import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import FahpPage from '@/pages/FahpPage'
import { resetTasks } from '@/lib/busy'
import type { FahpResult, SessionInfo } from '@/lib/api'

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

function consistencyLevel(n: number, labels: string[], weight: number) {
  return {
    n,
    CR: 0.02,
    is_consistent: true,
    n_iterations: 4,
    J_final: 0.001,
    weights: labels.map((label, index) => ({
      rank: index + 1,
      label,
      criteria_index: index,
      wL: weight * 0.9,
      wM: weight,
      wU: weight * 1.1,
      crisp: weight,
      normalized: weight,
    })),
  }
}

const FAHP_RESULT: FahpResult = {
  weights_dict: Object.fromEntries(VIKOR_LABELS.map((label, index) => [label, 0.1 + index / 100])),
  vikor_weight_vector: VIKOR_LABELS.map((_, index) => 0.1 + index / 100),
  criteria_labels: VIKOR_LABELS,
  consistency_log: {
    root: consistencyLevel(5, ['Risiko', 'Biaya', 'Keuntungan', 'Kemudahan', 'Hubungan'], 0.2),
    Risiko: consistencyLevel(3, ['Risiko_Reputasi', 'Risiko_Finansial', 'Risiko_Operasional'], 0.33),
    Hubungan: consistencyLevel(2, ['Hubungan_RetensiNasabah', 'Hubungan_NilaiEksklusif'], 0.5),
  },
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
    ...overrides,
  }
}

type FetchOverrides = {
  session?: () => Promise<Response>
  result?: () => Promise<Response>
  calculate?: () => Promise<Response>
}

function installFetch(overrides: FetchOverrides = {}) {
  const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
    if (url.startsWith('/api/session/')) {
      return overrides.session ? overrides.session() : json(sessionInfo())
    }
    if (url.startsWith('/api/fahp/result')) {
      return overrides.result ? overrides.result() : json(FAHP_RESULT)
    }
    if (url.startsWith('/api/fahp/calculate-hierarchy') && init?.method === 'POST') {
      return overrides.calculate ? overrides.calculate() : json(FAHP_RESULT)
    }
    throw new Error(`Unexpected request: ${init?.method ?? 'GET'} ${url}`)
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

function renderPage() {
  return render(
    <MemoryRouter>
      <FahpPage />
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

describe('FahpPage session states', () => {
  it('asks for an upload when no session exists', () => {
    window.localStorage.clear()
    renderPage()

    expect(screen.getByRole('heading', { name: 'Tidak ada sesi aktif' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Ke halaman unggah' })).toBeInTheDocument()
  })

  it('shows a checking state while the session validates', () => {
    installFetch({ session: () => new Promise<Response>(() => {}) })
    renderPage()

    expect(screen.getByText(/Memvalidasi sesi/)).toBeInTheDocument()
  })

  it('reports a non-session load failure', async () => {
    installFetch({ session: async () => json({ detail: 'Server sibuk' }, 500) })
    renderPage()

    expect(await screen.findByRole('alert')).toHaveTextContent('Server sibuk')
  })

  it('clears an expired session and offers a re-upload', async () => {
    window.localStorage.setItem('pipeline_status', '{"fahp":"done"}')
    installFetch({
      session: async () => json({ detail: 'Sesi hilang', code: 'session_expired' }, 410),
    })
    renderPage()

    expect(await screen.findByRole('heading', { name: 'Sesi berakhir' })).toBeInTheDocument()
    expect(window.localStorage.getItem('session_id')).toBeNull()
    expect(window.localStorage.getItem('pipeline_status')).toBeNull()
  })
})

describe('FahpPage form', () => {
  it('loads the session, renders every level and keeps the default hierarchy consistent', async () => {
    installFetch()
    renderPage()

    expect(await screen.findByRole('heading', { name: 'Pembobotan kriteria (FAHP)' })).toBeInTheDocument()
    expect(screen.getByText(/transactions\.csv/)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Kriteria utama' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Subkriteria Risiko' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Subkriteria Hubungan' })).toBeInTheDocument()

    // Default hierarchy has 8 leaves and 5 + 3 + 1 comparisons.
    expect(screen.getAllByText('daun')).toHaveLength(8)
    expect(screen.getByRole('button', { name: 'Hitung bobot FAHP' })).toBeEnabled()
    expect(screen.queryByText(/bukan delapan label default/)).not.toBeInTheDocument()
  })

  it('posts the editable tree and renders the returned weights', async () => {
    const user = userEvent.setup()
    const fetchMock = installFetch()
    renderPage()

    await screen.findByRole('heading', { name: 'Kriteria utama' })
    await user.click(screen.getByRole('button', { name: 'Hitung bobot FAHP' }))

    expect(await screen.findByRole('heading', { name: 'Bobot hasil perhitungan' })).toBeInTheDocument()
    const post = fetchMock.mock.calls.find(
      ([url, init]) => String(url).startsWith('/api/fahp/calculate-hierarchy') && init?.method === 'POST',
    )
    expect(post).toBeDefined()
    expect(post?.[0]).toBe('/api/fahp/calculate-hierarchy?session_id=session-1')

    const payload = JSON.parse(String(post?.[1]?.body)) as {
      label: string
      children: { label: string; children: unknown[] }[]
    }
    expect(payload.label).toBe('root')
    expect(payload.children.map((child) => child.label)).toEqual([
      'Risiko',
      'Biaya',
      'Keuntungan',
      'Kemudahan',
      'Hubungan',
    ])
    expect(payload.children[0].children).toHaveLength(3)

    expect(screen.getByText(/Dihitung dari perbandingan yang dikirim/)).toBeInTheDocument()
    expect(screen.getByText('Konsistensi penilaian valid (CR < 0,10)')).toBeInTheDocument()
    await user.click(
      screen.getByRole('button', { name: /Detail kalkulasi FAHP & uji konsistensi/ }),
    )
    expect(screen.getByText('Konsistensi per tingkat')).toBeInTheDocument()
    expect(screen.getByText('Bobot lokal per tingkat')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Lanjut ke VIKOR' })).toHaveAttribute('href', '/vikor')
    expect(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}')).toMatchObject({
      fahp: 'done',
    })
  })

  it('shows the backend error and marks the step as failed', async () => {
    const user = userEvent.setup()
    installFetch({
      calculate: async () => json({ detail: 'Matriks tidak konsisten' }, 400),
    })
    renderPage()

    await screen.findByRole('heading', { name: 'Kriteria utama' })
    await user.click(screen.getByRole('button', { name: 'Hitung bobot FAHP' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Matriks tidak konsisten')
    expect(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}')).toMatchObject({
      fahp: 'error',
    })
    expect(screen.queryByRole('heading', { name: 'Bobot hasil perhitungan' })).not.toBeInTheDocument()
  })

  it('handles the session expiring during calculation', async () => {
    const user = userEvent.setup()
    installFetch({
      calculate: async () => json({ detail: 'Sesi hilang', code: 'session_expired' }, 410),
    })
    renderPage()

    await screen.findByRole('heading', { name: 'Kriteria utama' })
    await user.click(screen.getByRole('button', { name: 'Hitung bobot FAHP' }))

    expect(await screen.findByRole('heading', { name: 'Sesi berakhir' })).toBeInTheDocument()
    expect(window.localStorage.getItem('session_id')).toBeNull()
  })
})

describe('FahpPage cached result', () => {
  it('loads a saved result and links to VIKOR when the leaf set matches', async () => {
    const fetchMock = installFetch({
      session: async () => json(sessionInfo({
        stages: {
          upload: true,
          clustering: true,
          fahp: true,
          vikor: false,
          sensitivity: false,
        },
      })),
    })
    renderPage()

    expect(await screen.findByRole('heading', { name: 'Bobot hasil perhitungan' })).toBeInTheDocument()
    expect(screen.getByText(/Dimuat dari hasil tersimpan untuk sesi ini/)).toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalledWith('/api/fahp/result?session_id=session-1', expect.anything())
    expect(screen.getByRole('link', { name: 'Lanjut ke VIKOR' })).toHaveAttribute('href', '/vikor')
  })

  it('warns when a cached result has a level at or above the CR threshold', async () => {
    installFetch({
      session: async () => json(sessionInfo({
        stages: {
          upload: true,
          clustering: true,
          fahp: true,
          vikor: false,
          sensitivity: false,
        },
      })),
      result: async () => json({
        ...FAHP_RESULT,
        consistency_log: {
          ...FAHP_RESULT.consistency_log,
          root: {
            ...consistencyLevel(
              5,
              ['Risiko', 'Biaya', 'Keuntungan', 'Kemudahan', 'Hubungan'],
              0.2,
            ),
            CR: 0.15,
            is_consistent: false,
          },
        },
      }),
    })
    renderPage()

    expect(
      await screen.findByText('Perlu penyesuaian: terdapat perbandingan dengan CR ≥ 0,10'),
    ).toBeInTheDocument()
    expect(screen.queryByText('Konsistensi penilaian valid (CR < 0,10)')).not.toBeInTheDocument()
    // The technical accordion stays closed by default.
    expect(screen.queryByText('Konsistensi per tingkat')).not.toBeInTheDocument()
  })

  it('ignores result_not_ready and leaves the form usable', async () => {
    installFetch({
      session: async () => json(sessionInfo({
        stages: {
          upload: true,
          clustering: true,
          fahp: true,
          vikor: false,
          sensitivity: false,
        },
      })),
      result: async () => json({ detail: 'No FAHP result cached', code: 'result_not_ready' }, 404),
    })
    renderPage()

    await screen.findByRole('heading', { name: 'Kriteria utama' })
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Bobot hasil perhitungan' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Hitung bobot FAHP' })).toBeEnabled()
  })

  it('clears the session when loading the cached result returns 410', async () => {
    installFetch({
      session: async () => json(sessionInfo({
        stages: {
          upload: true,
          clustering: true,
          fahp: true,
          vikor: false,
          sensitivity: false,
        },
      })),
      result: async () => json({ detail: 'Sesi hilang', code: 'session_expired' }, 410),
    })
    renderPage()

    expect(await screen.findByRole('heading', { name: 'Sesi berakhir' })).toBeInTheDocument()
    expect(window.localStorage.getItem('session_id')).toBeNull()
  })
})

describe('FahpPage editing', () => {
  it('renames a leaf, blocks duplicate and empty labels, and warns about a custom leaf set', async () => {
    const user = userEvent.setup()
    installFetch()
    renderPage()

    await screen.findByRole('heading', { name: 'Kriteria utama' })
    await user.click(screen.getByRole('button', { name: 'Ubah hierarki' }))
    expect(screen.getByRole('button', { name: 'Selesai mengubah' })).toBeInTheDocument()

    const biaya = screen.getByDisplayValue('Biaya')
    await user.clear(biaya)
    await user.type(biaya, 'Keuntungan')
    await user.keyboard('{Enter}')
    expect(screen.getByText('Label "Keuntungan" sudah digunakan.')).toBeInTheDocument()

    await user.clear(biaya)
    await user.keyboard('{Enter}')
    expect(screen.getByText('Label tidak boleh kosong.')).toBeInTheDocument()

    await user.clear(biaya)
    await user.type(biaya, 'Biaya Baru')
    await user.keyboard('{Enter}')
    expect(screen.getByDisplayValue('Biaya Baru')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Selesai mengubah' }))
    expect(screen.getAllByText('Biaya Baru').length).toBeGreaterThan(0)
    expect(screen.getByText(/bukan delapan label default/)).toBeInTheDocument()
  })

  it('removes a leaf and recalculates the root comparison count', async () => {
    const user = userEvent.setup()
    installFetch()
    renderPage()

    await screen.findByRole('heading', { name: 'Kriteria utama' })
    await user.click(screen.getByRole('button', { name: 'Ubah hierarki' }))

    const biayaInput = screen.getByDisplayValue('Biaya')
    const biayaRow = biayaInput.closest('li')
    expect(biayaRow).not.toBeNull()
    await user.click(within(biayaRow as HTMLElement).getByRole('button', { name: 'hapus' }))

    expect(screen.queryByDisplayValue('Biaya')).not.toBeInTheDocument()
    // Root now compares four criteria instead of five.
    expect(screen.getByText(/4 kriteria · 6 perbandingan/)).toBeInTheDocument()
  })

  it('zeroes every judgment with "Samakan semua perbandingan"', async () => {
    const user = userEvent.setup()
    installFetch()
    renderPage()

    await screen.findByRole('heading', { name: 'Kriteria utama' })
    await user.click(screen.getByRole('button', { name: 'Samakan semua perbandingan' }))

    const sliders = screen.getAllByRole('slider')
    expect(sliders.length).toBeGreaterThan(0)
    for (const slider of sliders) {
      expect(slider).toHaveValue('0')
    }
    expect(screen.getAllByText('Sama penting').length).toBe(sliders.length)
  })
})

describe('FahpPage interactions', () => {
  it('updates a judgment for equal, first-side and second-side slider values', async () => {
    installFetch()
    renderPage()

    await screen.findByRole('heading', { name: 'Kriteria utama' })
    const slider = screen.getAllByRole('slider')[0]
    expect(slider).toHaveAttribute('aria-valuetext', 'Risiko 7× lebih penting')

    fireEvent.change(slider, { target: { value: '0' } })
    expect(slider).toHaveAttribute('aria-valuetext', 'Sama penting')

    fireEvent.change(slider, { target: { value: '5' } })
    expect(slider).toHaveAttribute('aria-valuetext', 'Risiko 5× lebih penting')

    fireEvent.change(slider, { target: { value: '-4' } })
    expect(slider).toHaveAttribute('aria-valuetext', 'Biaya 4× lebih penting')
  })

  it('adds unique children, expands a collapsed group and labels deeper levels', async () => {
    const user = userEvent.setup()
    installFetch()
    renderPage()

    await screen.findByRole('heading', { name: 'Kriteria utama' })
    await user.click(screen.getByRole('button', { name: 'Ubah hierarki' }))

    await user.click(screen.getByRole('button', { name: 'Tutup Tujuan' }))
    expect(screen.queryAllByText('daun')).toHaveLength(0)

    const rootRow = () => screen.getByText('Tujuan').closest('li') as HTMLElement
    await user.click(within(rootRow()).getAllByRole('button', { name: '+ anak' })[0])
    expect(screen.getByDisplayValue('Kriteria baru')).toBeInTheDocument()

    await user.click(within(rootRow()).getAllByRole('button', { name: '+ anak' })[0])
    expect(screen.getByDisplayValue('Kriteria baru 2')).toBeInTheDocument()

    const firstNewRow = screen.getByDisplayValue('Kriteria baru').closest('li') as HTMLElement
    await user.click(within(firstNewRow).getByRole('button', { name: '+ anak' }))
    expect(screen.getByDisplayValue('Kriteria baru 3')).toBeInTheDocument()

    const nestedRow = screen.getByDisplayValue('Kriteria baru 3').closest('li') as HTMLElement
    await user.click(within(nestedRow).getByRole('button', { name: '+ anak' }))

    expect(screen.getByText('Tingkat 3')).toBeInTheDocument()
    expect(screen.getByText(/bukan delapan label default/)).toBeInTheDocument()
  })

  it('collapses individual groups and toggles every group at once', async () => {
    const user = userEvent.setup()
    installFetch()
    renderPage()

    await screen.findByRole('heading', { name: 'Kriteria utama' })
    expect(screen.getAllByText('daun')).toHaveLength(8)

    await user.click(screen.getByRole('button', { name: 'Tutup Risiko' }))
    expect(screen.getAllByText('daun')).toHaveLength(5)

    await user.click(screen.getByRole('button', { name: 'Tutup semua' }))
    expect(screen.queryAllByText('daun')).toHaveLength(0)
    expect(screen.getByRole('button', { name: 'Buka semua' })).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Buka semua' }))
    expect(screen.getAllByText('daun')).toHaveLength(8)
  })

  it('keeps an unchanged label and reverts an edit on Escape', async () => {
    const user = userEvent.setup()
    installFetch()
    renderPage()

    await screen.findByRole('heading', { name: 'Kriteria utama' })
    await user.click(screen.getByRole('button', { name: 'Ubah hierarki' }))

    const biaya = screen.getByDisplayValue('Biaya')
    await user.click(biaya)
    await user.keyboard('{Enter}')
    expect(screen.queryByText('Label tidak boleh kosong.')).not.toBeInTheDocument()
    expect(screen.getByDisplayValue('Biaya')).toBeInTheDocument()

    await user.clear(biaya)
    await user.type(biaya, 'Sementara')
    await user.keyboard('{Escape}')

    expect(screen.getByDisplayValue('Biaya')).toBeInTheDocument()
    expect(screen.queryByDisplayValue('Sementara')).not.toBeInTheDocument()
  })

  it('keeps a group when its removal is not confirmed', async () => {
    const user = userEvent.setup()
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false)
    installFetch()
    renderPage()

    await screen.findByRole('heading', { name: 'Kriteria utama' })
    await user.click(screen.getByRole('button', { name: 'Ubah hierarki' }))

    const risiko = screen.getByDisplayValue('Risiko')
    const row = risiko.closest('li') as HTMLElement
    await user.click(within(row).getAllByRole('button', { name: 'hapus' })[0])

    expect(confirm).toHaveBeenCalled()
    expect(screen.getByDisplayValue('Risiko')).toBeInTheDocument()
  })

  it('requires at least two root criteria before calculating', async () => {
    const user = userEvent.setup()
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    installFetch()
    renderPage()

    await screen.findByRole('heading', { name: 'Kriteria utama' })
    await user.click(screen.getByRole('button', { name: 'Ubah hierarki' }))

    const remove = async (label: string) => {
      const input = screen.getByDisplayValue(label)
      const row = input.closest('li') as HTMLElement
      await user.click(within(row).getAllByRole('button', { name: 'hapus' })[0])
    }

    await remove('Biaya')
    await remove('Keuntungan')
    await remove('Kemudahan')
    await remove('Hubungan')

    expect(
      screen.getAllByText(/Hierarki membutuhkan minimal dua kriteria utama/).length,
    ).toBeGreaterThan(0)
    expect(screen.getByRole('button', { name: 'Hitung bobot FAHP' })).toBeDisabled()
  })

  it('rejects a group that is left with a single child', async () => {
    const user = userEvent.setup()
    installFetch()
    renderPage()

    await screen.findByRole('heading', { name: 'Kriteria utama' })
    await user.click(screen.getByRole('button', { name: 'Ubah hierarki' }))

    const remove = async (label: string) => {
      const input = screen.getByDisplayValue(label)
      const row = input.closest('li') as HTMLElement
      await user.click(within(row).getAllByRole('button', { name: 'hapus' })[0])
    }

    await remove('Risiko_Reputasi')
    await remove('Risiko_Finansial')

    expect(
      screen.getAllByText(/"Risiko" hanya memiliki satu anak/).length,
    ).toBeGreaterThan(0)
  })

  it('restores the proposal hierarchy after edits', async () => {
    const user = userEvent.setup()
    installFetch()
    renderPage()

    await screen.findByRole('heading', { name: 'Kriteria utama' })
    await user.click(screen.getByRole('button', { name: 'Ubah hierarki' }))
    const biaya = screen.getByDisplayValue('Biaya')
    await user.clear(biaya)
    await user.type(biaya, 'Biaya Baru')
    await user.keyboard('{Enter}')
    await user.click(screen.getByRole('button', { name: 'Selesai mengubah' }))

    expect(screen.getAllByText('Biaya Baru').length).toBeGreaterThan(0)

    await user.click(screen.getByRole('button', { name: 'Atur ulang hierarki ke proposal' }))

    expect(screen.getAllByText('Biaya').length).toBeGreaterThan(0)
    expect(screen.queryByText('Biaya Baru')).not.toBeInTheDocument()
  })

  it('reports a cached result read failure that is not a missing result', async () => {
    installFetch({
      session: async () => json(sessionInfo({
        stages: {
          upload: true,
          clustering: true,
          fahp: true,
          vikor: false,
          sensitivity: false,
        },
      })),
      result: async () => json({ detail: 'Gagal memuat hasil' }, 500),
    })
    renderPage()

    expect(await screen.findByRole('alert')).toHaveTextContent('Gagal memuat hasil')
  })

  it('uses the message from a plain Error thrown during the session check', async () => {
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
})
