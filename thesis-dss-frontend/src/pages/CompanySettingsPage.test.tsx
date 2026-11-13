import { afterEach, describe, expect, it, vi } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import CompanySettingsPage from '@/pages/CompanySettingsPage'
import type { CompanyProfile } from '@/lib/api'

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

const PROFILE: CompanyProfile = {
  company_id: 12,
  company_name: 'Bank ABC',
  join_code: 'ABCDEFGHIJ',
  members: [
    {
      user_id: 1,
      email: 'you@bank.test',
      display_name: 'Nadya',
      created_at: '2024-01-02T03:04:05Z',
      is_you: true,
    },
    {
      user_id: 2,
      email: 'peer@bank.test',
      display_name: null,
      created_at: '2024-02-02T03:04:05Z',
      is_you: false,
    },
  ],
}

afterEach(() => {
  vi.unstubAllGlobals()
})

function installFetch(response: Response | Promise<Response>) {
  const mock = vi.fn().mockResolvedValue(response)
  vi.stubGlobal('fetch', mock)
  return mock
}

describe('CompanySettingsPage', () => {
  it('loads and renders the company profile and members', async () => {
    installFetch(json(PROFILE))
    render(<CompanySettingsPage />)

    expect(await screen.findByText('Bank ABC')).toBeInTheDocument()
    expect(screen.getByText('12')).toBeInTheDocument()
    expect(screen.getByText('ABCDEFGHIJ')).toBeInTheDocument()
    expect(screen.getByText('Anggota · 2')).toBeInTheDocument()
    expect(screen.getByText('Nadya')).toBeInTheDocument()
    // "Anggota" is both the column header and the fallback display name for
    // the member with no display_name.
    expect(screen.getAllByText('Anggota')).toHaveLength(2)
    expect(screen.getByText('peer@bank.test')).toBeInTheDocument()
    expect(screen.getByText('Anda')).toBeInTheDocument()
  })

  it('hides the join code block when the profile has none', async () => {
    installFetch(json({ ...PROFILE, join_code: null }))
    render(<CompanySettingsPage />)

    await screen.findByText('Bank ABC')
    expect(screen.queryByText('Kode bergabung tim')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Salin kode/ })).not.toBeInTheDocument()
  })

  it('copies the join code and resets the label after two seconds', async () => {
    installFetch(json(PROFILE))
    // userEvent.setup() installs its own navigator.clipboard stub, so override
    // the property afterwards to assert on our mock.
    const user = userEvent.setup()
    const writeText = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    })
    render(<CompanySettingsPage />)
    await screen.findByText('Bank ABC')

    await user.click(screen.getByRole('button', { name: /Salin kode/ }))
    expect(writeText).toHaveBeenCalledWith('ABCDEFGHIJ')
    expect(screen.getByRole('button', { name: /Tersalin/ })).toBeInTheDocument()

    // The 2s reset is a real timeout in the component. Fake timers break
    // Testing Library's polling under Vitest because it does not detect them
    // as fake, so wait for the real deadline instead.
    await waitFor(
      () => expect(screen.getByRole('button', { name: /Salin kode/ })).toBeInTheDocument(),
      { timeout: 3000 },
    )
  })

  it('reports clipboard failures', async () => {
    installFetch(json(PROFILE))
    const user = userEvent.setup()
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText: vi.fn().mockRejectedValue(new Error('denied')) },
    })
    render(<CompanySettingsPage />)
    await screen.findByText('Bank ABC')

    await user.click(screen.getByRole('button', { name: /Salin kode/ }))

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Kode bergabung tidak dapat disalin. Pilih dan salin secara manual.',
    )
  })

  it('reports load failures with the backend message', async () => {
    installFetch(json({ detail: 'Sesi tidak valid' }, 401))
    render(<CompanySettingsPage />)

    expect(await screen.findByRole('alert')).toHaveTextContent('Sesi tidak valid')
    expect(screen.queryByText('Profil perusahaan')).not.toBeInTheDocument()
  })

  it('uses a friendly fallback for a non-Error rejection', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue('boom'))
    render(<CompanySettingsPage />)

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Pengaturan perusahaan tidak dapat dimuat.',
    )
  })
})
