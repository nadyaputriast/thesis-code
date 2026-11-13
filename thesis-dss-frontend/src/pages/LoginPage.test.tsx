import { afterEach, describe, expect, it, vi } from 'vitest'
import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import LoginPage, { type AuthUser } from '@/pages/LoginPage'

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

const AUTH_BODY = {
  access_token: 'token-1',
  user_id: 7,
  company_id: 3,
  company_name: 'Bank ABC',
  email: 'user@bank.test',
  display_name: 'Nadya',
}

function installFetch(mock: ReturnType<typeof vi.fn>) {
  vi.stubGlobal('fetch', mock)
  return mock
}

afterEach(() => {
  vi.unstubAllGlobals()
})

async function fillSignIn(user: ReturnType<typeof userEvent.setup>) {
  await user.type(screen.getByLabelText('Alamat email'), 'user@bank.test')
  await user.type(screen.getByLabelText('Kata sandi'), 'secret123')
}

describe('LoginPage sign in', () => {
  it('submits credentials and calls onLogin with the returned user', async () => {
    const user = userEvent.setup()
    const onLogin = vi.fn<(session: { token: string; user: AuthUser }) => void>()
    const fetchMock = installFetch(vi.fn().mockResolvedValue(json(AUTH_BODY)))

    render(<LoginPage onLogin={onLogin} />)
    await fillSignIn(user)
    await user.click(screen.getByRole('button', { name: 'Masuk' }))

    await waitFor(() => expect(onLogin).toHaveBeenCalledTimes(1))
    expect(fetchMock.mock.calls[0][0]).toBe('/api/auth/login')
    expect(JSON.parse(String((fetchMock.mock.calls[0][1] as RequestInit).body))).toEqual({
      email: 'user@bank.test',
      password: 'secret123',
    })
    expect(onLogin).toHaveBeenCalledWith({
      token: 'token-1',
      user: {
        user_id: 7,
        company_id: 3,
        company_name: 'Bank ABC',
        email: 'user@bank.test',
        display_name: 'Nadya',
      },
    })
  })

  it('trims the email before submitting', async () => {
    const user = userEvent.setup()
    const fetchMock = installFetch(vi.fn().mockResolvedValue(json(AUTH_BODY)))
    render(<LoginPage onLogin={vi.fn()} />)

    await user.type(screen.getByLabelText('Alamat email'), '  user@bank.test  ')
    await user.type(screen.getByLabelText('Kata sandi'), 'secret123')
    await user.click(screen.getByRole('button', { name: 'Masuk' }))

    await waitFor(() => expect(fetchMock).toHaveBeenCalled())
    expect(JSON.parse(String((fetchMock.mock.calls[0][1] as RequestInit).body)).email).toBe(
      'user@bank.test',
    )
  })

  it('shows the wrong-credentials message for a 401', async () => {
    const user = userEvent.setup()
    installFetch(vi.fn().mockResolvedValue(json({ detail: 'bad credentials' }, 401)))

    render(<LoginPage onLogin={vi.fn()} />)
    await fillSignIn(user)
    await user.click(screen.getByRole('button', { name: 'Masuk' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Email atau kata sandi salah.')
  })

  it('shows a generic validation message for a 422', async () => {
    const user = userEvent.setup()
    installFetch(
      vi.fn().mockResolvedValue(json({ detail: [{ msg: 'value is not a valid email' }] }, 422)),
    )

    render(<LoginPage onLogin={vi.fn()} />)
    await fillSignIn(user)
    await user.click(screen.getByRole('button', { name: 'Masuk' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Periksa kembali isian Anda.')
  })

  it('surfaces the backend detail when no special case matches', async () => {
    const user = userEvent.setup()
    installFetch(vi.fn().mockResolvedValue(json({ detail: 'Akun dinonaktifkan' }, 400)))

    render(<LoginPage onLogin={vi.fn()} />)
    await fillSignIn(user)
    await user.click(screen.getByRole('button', { name: 'Masuk' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Akun dinonaktifkan')
  })

  it('surfaces network failures', async () => {
    const user = userEvent.setup()
    installFetch(vi.fn().mockRejectedValue(new Error('network down')))

    render(<LoginPage onLogin={vi.fn()} />)
    await fillSignIn(user)
    await user.click(screen.getByRole('button', { name: 'Masuk' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('network down')
  })

  it('rejects a malformed successful response instead of logging in', async () => {
    const user = userEvent.setup()
    const onLogin = vi.fn()
    installFetch(vi.fn().mockResolvedValue(json({ access_token: 123 })))

    render(<LoginPage onLogin={onLogin} />)
    await fillSignIn(user)
    await user.click(screen.getByRole('button', { name: 'Masuk' }))

    expect(
      await screen.findByText('Server mengembalikan respons autentikasi yang tidak valid.'),
    ).toBeInTheDocument()
    expect(onLogin).not.toHaveBeenCalled()
  })

  it('does not fire a second request while the first is in flight', async () => {
    const user = userEvent.setup()
    const fetchMock = installFetch(vi.fn(() => new Promise<Response>(() => {})))

    render(<LoginPage onLogin={vi.fn()} />)
    await fillSignIn(user)
    const submit = screen.getByRole('button', { name: 'Masuk' })
    await user.click(submit)
    await user.click(submit)

    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(screen.getByRole('button', { name: /Sedang masuk/ })).toBeDisabled()
  })
})

describe('LoginPage registration', () => {
  async function openRegister(user: ReturnType<typeof userEvent.setup>) {
    await user.click(screen.getByRole('tab', { name: 'Daftar' }))
  }

  it('creates a company, shows the join code and requires confirmation before continuing', async () => {
    const user = userEvent.setup()
    const onLogin = vi.fn<(session: { token: string; user: AuthUser }) => void>()
    const fetchMock = installFetch(
      vi.fn().mockResolvedValue(json({ ...AUTH_BODY, join_code: 'ABCDEFGHIJ' })),
    )

    render(<LoginPage onLogin={onLogin} />)
    await openRegister(user)
    await user.type(screen.getByLabelText('Alamat email'), 'new@bank.test')
    await user.type(screen.getByLabelText('Kata sandi'), 'secret123')
    await user.type(screen.getByLabelText('Nama perusahaan'), 'Bank Baru')
    await user.type(screen.getByLabelText('Nama tampilan'), 'Nadya')
    await user.click(screen.getByRole('button', { name: /Buat akun/ }))

    expect(await screen.findByText('Perusahaan berhasil dibuat')).toBeInTheDocument()
    expect(screen.getByText('ABCDEFGHIJ')).toBeInTheDocument()
    expect(JSON.parse(String((fetchMock.mock.calls[0][1] as RequestInit).body))).toEqual({
      email: 'new@bank.test',
      password: 'secret123',
      display_name: 'Nadya',
      company_name: 'Bank Baru',
      join_code: null,
    })

    const continueButton = screen.getByRole('button', { name: /Lanjut ke dasbor/ })
    expect(continueButton).toBeDisabled()

    await user.click(screen.getByRole('checkbox', { name: /Saya sudah menyimpan kode/ }))
    expect(continueButton).toBeEnabled()
    await user.click(continueButton)

    expect(onLogin).toHaveBeenCalledWith({
      token: 'token-1',
      user: expect.objectContaining({ email: 'user@bank.test', join_code: 'ABCDEFGHIJ' }),
    })
  })

  it('joins an existing company with an upper-cased join code', async () => {
    const user = userEvent.setup()
    const fetchMock = installFetch(vi.fn().mockResolvedValue(json(AUTH_BODY)))
    const onLogin = vi.fn()

    render(<LoginPage onLogin={onLogin} />)
    await openRegister(user)
    await user.click(screen.getByRole('radio', { name: /Gabung ke perusahaan/ }))
    await user.type(screen.getByLabelText('Alamat email'), 'join@bank.test')
    await user.type(screen.getByLabelText('Kata sandi'), 'secret123')
    await user.type(screen.getByLabelText('Kode bergabung'), 'k7m2x9pqab')
    await user.type(screen.getByLabelText('Nama tampilan'), 'Join')
    await user.click(screen.getByRole('button', { name: /Buat akun/ }))

    await waitFor(() => expect(onLogin).toHaveBeenCalled())
    expect(JSON.parse(String((fetchMock.mock.calls[0][1] as RequestInit).body))).toEqual({
      email: 'join@bank.test',
      password: 'secret123',
      display_name: 'Join',
      company_name: null,
      join_code: 'K7M2X9PQAB',
    })
  })

  it.each([
    ['personal email providers are not allowed', 'Email pribadi'],
    ['This email is already registered', 'Email sudah terdaftar.'],
    ['invalid email address', 'Alamat email tidak valid.'],
  ])('maps a 400 "%s" to the email field', async (detail, expected) => {
    const user = userEvent.setup()
    installFetch(vi.fn().mockResolvedValue(json({ detail }, 400)))

    render(<LoginPage onLogin={vi.fn()} />)
    await openRegister(user)
    await user.type(screen.getByLabelText('Alamat email'), 'new@bank.test')
    await user.type(screen.getByLabelText('Kata sandi'), 'secret123')
    await user.type(screen.getByLabelText('Nama perusahaan'), 'Bank Baru')
    await user.type(screen.getByLabelText('Nama tampilan'), 'Nadya')
    await user.click(screen.getByRole('button', { name: /Buat akun/ }))

    expect(await screen.findByRole('alert')).toHaveTextContent(expected)
    expect(screen.getByLabelText('Alamat email')).toHaveAttribute('aria-invalid', 'true')
  })

  it('maps an invalid join code to its field', async () => {
    const user = userEvent.setup()
    installFetch(vi.fn().mockResolvedValue(json({ detail: 'invalid join code' }, 400)))

    render(<LoginPage onLogin={vi.fn()} />)
    await openRegister(user)
    await user.click(screen.getByRole('radio', { name: /Gabung ke perusahaan/ }))
    await user.type(screen.getByLabelText('Alamat email'), 'join@bank.test')
    await user.type(screen.getByLabelText('Kata sandi'), 'secret123')
    await user.type(screen.getByLabelText('Kode bergabung'), 'K7M2X9PQAB')
    await user.type(screen.getByLabelText('Nama tampilan'), 'Join')
    await user.click(screen.getByRole('button', { name: /Buat akun/ }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Kode bergabung tidak valid.')
    expect(screen.getByLabelText('Kode bergabung')).toHaveAttribute('aria-invalid', 'true')
  })

  it('maps weak passwords to a top-level error', async () => {
    const user = userEvent.setup()
    installFetch(
      vi.fn().mockResolvedValue(json({ detail: 'password must be at least 6 characters' }, 400)),
    )

    render(<LoginPage onLogin={vi.fn()} />)
    await openRegister(user)
    await user.type(screen.getByLabelText('Alamat email'), 'new@bank.test')
    await user.type(screen.getByLabelText('Kata sandi'), 'secret123')
    await user.type(screen.getByLabelText('Nama perusahaan'), 'Bank Baru')
    await user.type(screen.getByLabelText('Nama tampilan'), 'Nadya')
    await user.click(screen.getByRole('button', { name: /Buat akun/ }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Kata sandi minimal 6 karakter.')
  })

  it('maps an empty company name error to its field', async () => {
    const user = userEvent.setup()
    installFetch(
      vi.fn().mockResolvedValue(json({ detail: 'company name must not be empty' }, 400)),
    )

    render(<LoginPage onLogin={vi.fn()} />)
    await openRegister(user)
    await user.type(screen.getByLabelText('Alamat email'), 'new@bank.test')
    await user.type(screen.getByLabelText('Kata sandi'), 'secret123')
    await user.type(screen.getByLabelText('Nama perusahaan'), '   ')
    await user.type(screen.getByLabelText('Nama tampilan'), 'Nadya')
    await user.click(screen.getByRole('button', { name: /Buat akun/ }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Nama perusahaan tidak boleh kosong.')
  })

  it('explains a 403 domain restriction on the join code', async () => {
    const user = userEvent.setup()
    installFetch(vi.fn().mockResolvedValue(json({ detail: 'forbidden' }, 403)))

    render(<LoginPage onLogin={vi.fn()} />)
    await openRegister(user)
    await user.click(screen.getByRole('radio', { name: /Gabung ke perusahaan/ }))
    await user.type(screen.getByLabelText('Alamat email'), 'join@other.test')
    await user.type(screen.getByLabelText('Kata sandi'), 'secret123')
    await user.type(screen.getByLabelText('Kode bergabung'), 'K7M2X9PQAB')
    await user.type(screen.getByLabelText('Nama tampilan'), 'Join')
    await user.click(screen.getByRole('button', { name: /Buat akun/ }))

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Perusahaan ini hanya menerima pendaftaran dari alamat email dengan domain perusahaan yang sama.',
    )
  })

  it('distinguishes an unconfigured domain from a duplicate company name on 409', async () => {
    const user = userEvent.setup()
    const fetchMock = installFetch(
      vi.fn().mockResolvedValue(json({ detail: 'email domain is not configured' }, 409)),
    )

    render(<LoginPage onLogin={vi.fn()} />)
    await openRegister(user)
    await user.type(screen.getByLabelText('Alamat email'), 'new@bank.test')
    await user.type(screen.getByLabelText('Kata sandi'), 'secret123')
    await user.type(screen.getByLabelText('Nama perusahaan'), 'Bank Baru')
    await user.type(screen.getByLabelText('Nama tampilan'), 'Nadya')
    await user.click(screen.getByRole('button', { name: /Buat akun/ }))

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Domain email perusahaan ini belum dikonfigurasi.',
    )

    fetchMock.mockResolvedValue(json({ detail: 'company name already exists' }, 409))
    await user.click(screen.getByRole('button', { name: /Buat akun/ }))
    await waitFor(() =>
      expect(screen.getByRole('alert')).toHaveTextContent('Nama perusahaan sudah digunakan.'),
    )
  })

  it('uses the generic registration message for unmapped 400 and 409 errors', async () => {
    const user = userEvent.setup()
    const fetchMock = installFetch(vi.fn().mockResolvedValue(json({ detail: 'unmapped' }, 400)))

    render(<LoginPage onLogin={vi.fn()} />)
    await openRegister(user)
    await user.type(screen.getByLabelText('Alamat email'), 'new@bank.test')
    await user.type(screen.getByLabelText('Kata sandi'), 'secret123')
    await user.type(screen.getByLabelText('Nama perusahaan'), 'Bank Baru')
    await user.type(screen.getByLabelText('Nama tampilan'), 'Nadya')
    await user.click(screen.getByRole('button', { name: /Buat akun/ }))

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Pendaftaran gagal. Periksa kembali isian Anda.',
    )

    fetchMock.mockResolvedValue(json({ detail: 'still unmapped' }, 409))
    await user.click(screen.getByRole('button', { name: /Buat akun/ }))

    await waitFor(() =>
      expect(screen.getByRole('alert')).toHaveTextContent(
        'Pendaftaran gagal. Periksa kembali isian Anda.',
      ),
    )
  })

  it('returns to sign in and switches from join mode back to create mode', async () => {
    const user = userEvent.setup()
    render(<LoginPage onLogin={vi.fn()} />)

    await openRegister(user)
    await user.click(screen.getByRole('radio', { name: /Gabung ke perusahaan/ }))
    expect(screen.getByLabelText('Kode bergabung')).toBeInTheDocument()

    await user.click(screen.getByRole('radio', { name: /Buat perusahaan baru/ }))
    expect(screen.getByLabelText('Nama perusahaan')).toBeInTheDocument()

    await user.click(screen.getByRole('tab', { name: 'Masuk' }))
    expect(screen.getByRole('heading', { name: 'Selamat datang kembali' })).toBeInTheDocument()
  })

  it('copies the generated join code and reports clipboard failures', async () => {
    const user = userEvent.setup()
    const writeText = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    })
    installFetch(vi.fn().mockResolvedValue(json({ ...AUTH_BODY, join_code: 'ABCDEFGHIJ' })))

    render(<LoginPage onLogin={vi.fn()} />)
    await openRegister(user)
    await user.type(screen.getByLabelText('Alamat email'), 'new@bank.test')
    await user.type(screen.getByLabelText('Kata sandi'), 'secret123')
    await user.type(screen.getByLabelText('Nama perusahaan'), 'Bank Baru')
    await user.type(screen.getByLabelText('Nama tampilan'), 'Nadya')
    await user.click(screen.getByRole('button', { name: /Buat akun/ }))

    await screen.findByText('ABCDEFGHIJ')
    await user.click(screen.getByRole('button', { name: /Salin/ }))
    expect(writeText).toHaveBeenCalledWith('ABCDEFGHIJ')
    expect(screen.getByRole('button', { name: /Tersalin/ })).toBeInTheDocument()

    writeText.mockRejectedValueOnce(new Error('denied'))
    await user.click(screen.getByRole('button', { name: /Tersalin/ }))
    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Kode tidak dapat disalin. Pilih dan salin secara manual.',
    )
  })

  it('clears tab-specific errors when switching tabs', async () => {
    const user = userEvent.setup()
    installFetch(vi.fn().mockResolvedValue(json({ detail: 'bad credentials' }, 401)))

    render(<LoginPage onLogin={vi.fn()} />)
    await fillSignIn(user)
    await user.click(screen.getByRole('button', { name: 'Masuk' }))
    expect(await screen.findByRole('alert')).toBeInTheDocument()

    await openRegister(user)
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Buat akun Anda' })).toBeInTheDocument()
  })

  it('falls back to a generic message when the error body is unreadable', async () => {
    const user = userEvent.setup()
    installFetch(
      vi.fn().mockResolvedValue(new Response('nope', { status: 500, headers: { 'Content-Type': 'text/plain' } })),
    )

    render(<LoginPage onLogin={vi.fn()} />)
    await fillSignIn(user)
    await user.click(screen.getByRole('button', { name: 'Masuk' }))

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Permintaan gagal (500). Coba lagi.',
    )
  })

  it('renders join mode with its field and hides the company name field', async () => {
    const user = userEvent.setup()
    render(<LoginPage onLogin={vi.fn()} />)

    await openRegister(user)
    await user.click(screen.getByRole('radio', { name: /Gabung ke perusahaan/ }))

    expect(screen.getByLabelText('Kode bergabung')).toBeInTheDocument()
    expect(screen.queryByLabelText('Nama perusahaan')).not.toBeInTheDocument()
    const panel = screen.getByRole('tabpanel')
    expect(within(panel).getByText(/domain perusahaan yang sama/)).toBeInTheDocument()
  })
})
