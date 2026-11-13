import { afterEach, describe, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Outlet } from 'react-router-dom'
import App from '@/App'
import type { AuthUser } from '@/pages/LoginPage'

vi.mock('@/components/layout/AppLayout', () => ({
  default: () => (
    <div>
      <span>app layout</span>
      <Outlet />
    </div>
  ),
}))

vi.mock('@/pages/LoginPage', () => ({
  default: ({ onLogin }: { onLogin: (payload: { token: string; user: AuthUser }) => void }) => (
    <button
      onClick={() =>
        onLogin({
          token: 'token-123',
          user: {
            user_id: 1,
            company_id: 2,
            company_name: 'Bank ABC',
            email: 'analyst@bank.test',
            display_name: 'Analis',
          },
        })
      }
      type="button"
    >
      fake login submit
    </button>
  ),
}))

vi.mock('@/pages/UploadPage', () => ({ default: () => <div>upload page</div> }))
vi.mock('@/pages/ClusteringPage', () => ({ default: () => <div>clustering page</div> }))
vi.mock('@/pages/FahpPage', () => ({ default: () => <div>fahp page</div> }))
vi.mock('@/pages/VikorPage', () => ({ default: () => <div>vikor page</div> }))
vi.mock('@/pages/SensitivityPage', () => ({ default: () => <div>sensitivity page</div> }))
vi.mock('@/pages/ExportPage', () => ({ default: () => <div>export page</div> }))
vi.mock('@/pages/HistoryPage', () => ({ default: () => <div>history page</div> }))
vi.mock('@/pages/CompanySettingsPage', () => ({ default: () => <div>settings page</div> }))

afterEach(() => {
  window.localStorage.clear()
})

function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <App />
    </MemoryRouter>,
  )
}

describe('App routing', () => {
  it('redirects an unauthenticated visitor from / to /login', () => {
    renderAt('/login')

    expect(screen.getByRole('button', { name: 'fake login submit' })).toBeInTheDocument()
    expect(screen.queryByText('app layout')).not.toBeInTheDocument()
  })

  it('redirects an unauthenticated visitor away from protected routes', () => {
    renderAt('/clustering')

    expect(screen.getByRole('button', { name: 'fake login submit' })).toBeInTheDocument()
    expect(screen.queryByText('clustering page')).not.toBeInTheDocument()
  })

  it('sends a token holder away from /login and renders the layout', () => {
    window.localStorage.setItem('token', 'token-123')
    renderAt('/login')

    expect(screen.getByText('app layout')).toBeInTheDocument()
    expect(screen.getByText('upload page')).toBeInTheDocument()
  })

  it('renders every protected route inside the layout', () => {
    window.localStorage.setItem('token', 'token-123')
    const routes: [string, string][] = [
      ['/upload', 'upload page'],
      ['/clustering', 'clustering page'],
      ['/fahp', 'fahp page'],
      ['/vikor', 'vikor page'],
      ['/sensitivity', 'sensitivity page'],
      ['/export', 'export page'],
      ['/history', 'history page'],
      ['/settings', 'settings page'],
    ]

    for (const [path, text] of routes) {
      const view = renderAt(path)
      expect(screen.getByText('app layout')).toBeInTheDocument()
      expect(screen.getByText(text)).toBeInTheDocument()
      view.unmount()
    }
  })

  it('redirects an unknown path to /upload when authenticated', () => {
    window.localStorage.setItem('token', 'token-123')
    renderAt('/does-not-exist')

    expect(screen.getByText('upload page')).toBeInTheDocument()
  })

  it('stores the token and user on login, then navigates to /upload', async () => {
    const user = userEvent.setup()
    renderAt('/login')

    await user.click(screen.getByRole('button', { name: 'fake login submit' }))

    expect(await screen.findByText('upload page')).toBeInTheDocument()
    expect(window.localStorage.getItem('token')).toBe('token-123')
    expect(JSON.parse(window.localStorage.getItem('user') ?? '{}')).toMatchObject({
      email: 'analyst@bank.test',
      company_name: 'Bank ABC',
    })
  })
})
