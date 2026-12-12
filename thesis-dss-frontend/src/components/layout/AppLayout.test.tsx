import { act, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import AppLayout from '@/components/layout/AppLayout'
import { ThemeProvider } from '@/components/layout/ThemeProvider'
import { beginTask, resetTasks } from '@/lib/busy'

function renderLayout(initialPath = '/upload') {
  return render(
    <MemoryRouter initialEntries={[initialPath]}>
      <ThemeProvider>
        <Routes>
          <Route
            element={
              <AppLayout
                pipelineState={{ clustering: 'active', fahp: 'error', vikor: 'done' }}
              />
            }
          >
            <Route element={<p>child page</p>} path="/upload" />
            <Route element={<p>settings page</p>} path="/settings" />
          </Route>
          <Route element={<p>login page</p>} path="/login" />
        </Routes>
      </ThemeProvider>
    </MemoryRouter>,
  )
}

afterEach(() => {
  resetTasks()
})

describe('AppLayout', () => {
  it('renders the navigation, outlet and pipeline badges', () => {
    renderLayout()

    expect(screen.getByText('Bank DSS')).toBeInTheDocument()
    expect(screen.getByText('child page')).toBeInTheDocument()
    expect(screen.getByRole('navigation', { name: 'Navigasi utama' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Unggah' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Clustering' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'FAHP: Gagal' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'VIKOR: Selesai' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Clustering: Aktif' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Unggah: Menunggu' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Ekspor: Menunggu' })).toBeInTheDocument()
  })

  /**
   * Base UI's menu trigger opens on pointerdown and then treats the synthetic
   * click from userEvent as a toggle, so userEvent.click opens and immediately
   * closes the menu. A plain click (like a browser keyboard activation) keeps
   * it open.
   */
  function openUserMenu() {
    fireEvent.click(screen.getByRole('button', { name: 'Buka menu pengguna' }))
  }

  it('prefers the bank-dss-session user, then falls back to the legacy user key', () => {
    window.localStorage.setItem(
      'bank-dss-session',
      JSON.stringify({
        user: { email: 'session@bank.test', display_name: 'Nadya Putri', company_name: 'Bank ABC' },
      }),
    )

    renderLayout()
    expect(screen.getByText('Bank ABC')).toBeInTheDocument()

    openUserMenu()
    expect(screen.getByText('Masuk sebagai session@bank.test')).toBeInTheDocument()
    expect(screen.getByText('NP')).toBeInTheDocument()
  })

  it('falls back to the legacy user key and email initial', () => {
    window.localStorage.setItem('bank-dss-session', 'not-json')
    window.localStorage.setItem('user', JSON.stringify({ email: 'legacy@bank.test' }))

    renderLayout()
    expect(screen.getByText('L')).toBeInTheDocument()
  })

  it('renders safely with malformed or missing user data', () => {
    window.localStorage.setItem('user', '{not-json')
    renderLayout()

    expect(screen.getByText('Bank DSS')).toBeInTheDocument()
    expect(screen.queryByText(/Masuk sebagai/)).not.toBeInTheDocument()
  })

  it('merges stored pipeline progress and reacts to progress events', async () => {
    window.localStorage.setItem(
      'pipeline_status',
      JSON.stringify({ upload: 'done', sensitivity: 'active' }),
    )
    renderLayout()

    expect(screen.getByRole('button', { name: 'Unggah: Selesai' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Sensitivitas: Aktif' })).toBeInTheDocument()
    // Explicit props win over stored values.
    expect(screen.getByRole('button', { name: 'Clustering: Aktif' })).toBeInTheDocument()

    await act(async () => {
      window.localStorage.setItem('pipeline_status', JSON.stringify({ export: 'done' }))
      window.dispatchEvent(new Event('pipeline-progress'))
    })

    expect(screen.getByRole('button', { name: 'Ekspor: Selesai' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Unggah: Menunggu' })).toBeInTheDocument()
  })

  it('falls back to default progress when stored progress is malformed', async () => {
    window.localStorage.setItem('pipeline_status', '{not-json')
    renderLayout()

    expect(screen.getByRole('button', { name: 'Unggah: Menunggu' })).toBeInTheDocument()

    await act(async () => {
      window.localStorage.setItem('pipeline_status', 'still-not-json')
      window.dispatchEvent(new Event('pipeline-progress'))
    })

    expect(screen.getByRole('button', { name: 'Unggah: Menunggu' })).toBeInTheDocument()
  })

  it('shows the busy label and disables navigation while a task runs', async () => {
    let release = () => {}
    renderLayout()

    act(() => {
      release = beginTask('Menjalankan clustering…')
    })

    expect(screen.getByRole('status')).toHaveTextContent('Menjalankan clustering…')
    expect(screen.getByRole('main')).toHaveAttribute('aria-busy', 'true')
    const clusteringLink = screen.getByRole('link', { name: 'Clustering' })
    expect(clusteringLink).toHaveAttribute('aria-disabled', 'true')
    expect(clusteringLink).toHaveAttribute('tabindex', '-1')

    fireEvent.click(clusteringLink)
    expect(screen.getByText('child page')).toBeInTheDocument()

    act(() => {
      release()
    })
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
    expect(screen.getByRole('main')).toHaveAttribute('aria-busy', 'false')
  })

  it('shows a generic busy label when a task has no label', () => {
    renderLayout()
    act(() => {
      beginTask('')
    })

    expect(screen.getByRole('status')).toHaveTextContent('Memproses…')
  })

  it('signs out by clearing every client key and navigating to login', async () => {
    window.localStorage.setItem('token', 'token')
    window.localStorage.setItem('access_token', 'access')
    window.localStorage.setItem('user', '{}')
    window.localStorage.setItem('bank-dss-session', '{}')
    window.localStorage.setItem('session_id', 'session')
    window.localStorage.setItem('pipeline_status', '{}')

    renderLayout()
    openUserMenu()
    fireEvent.click(screen.getByRole('menuitem', { name: 'Keluar' }))

    expect(await screen.findByText('login page')).toBeInTheDocument()
    for (const key of ['token', 'access_token', 'user', 'bank-dss-session', 'session_id', 'pipeline_status']) {
      expect(window.localStorage.getItem(key)).toBeNull()
    }
  })

  it('navigates to company settings from the user menu', async () => {
    renderLayout()

    openUserMenu()
    fireEvent.click(screen.getByRole('menuitem', { name: 'Pengaturan Perusahaan' }))

    expect(await screen.findByText('settings page')).toBeInTheDocument()
  })

  it('marks the active navigation entry', () => {
    renderLayout('/upload')
    const link = screen.getByRole('link', { name: 'Unggah' })
    expect(link).toHaveAttribute('aria-current', 'page')
  })

  it('shows the current user email in the menu', () => {
    renderLayout()

    openUserMenu()
    const menu = screen.getByRole('menu')
    expect(within(menu).getByText('Masuk sebagai Pengguna')).toBeInTheDocument()
  })
})
