import { useState, type FormEvent, type InputHTMLAttributes, type LabelHTMLAttributes, type ReactNode } from 'react'
import { ArrowRight, Building2, Check, CircleCheck, Copy, KeyRound, Landmark, LoaderCircle, LockKeyhole, Mail, UserRound } from 'lucide-react'
import { Button } from '@/components/ui/button'

export type AuthUser = {
  user_id: number
  company_id: number
  company_name: string
  email: string
  display_name: string | null
  join_code?: string | null
}

type AuthResponse = {
  access_token: string
  user_id: number
  company_id: number
  company_name: string
  email: string
  display_name: string | null
  join_code?: string | null
}

type LoginPageProps = {
  onLogin: (session: { token: string; user: AuthUser }) => void
}

type RegisterMode = 'create' | 'join'
type FieldErrors = {
  email?: string
  companyName?: string
  joinCode?: string
}
type RegistrationSuccess = {
  session: { token: string; user: AuthUser }
  joinCode: string
}

type InputProps = InputHTMLAttributes<HTMLInputElement>
type LabelProps = LabelHTMLAttributes<HTMLLabelElement>

const apiBaseUrl = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '')

function Card({ children }: { children: ReactNode }) {
  return (
    <section className="w-full rounded-xl border border-border bg-card shadow-[0_12px_40px_var(--shadow-color)]">
      {children}
    </section>
  )
}

function Input({ className = '', ...props }: InputProps) {
  return (
    <input
      className={`h-11 w-full rounded-md border border-input bg-card px-3 text-sm text-foreground outline-none transition placeholder:text-muted-foreground focus:border-primary focus:ring-2 focus:ring-primary/15 disabled:cursor-not-allowed disabled:bg-muted ${className}`}
      {...props}
    />
  )
}

function Label({ className = '', ...props }: LabelProps) {
  return <label className={`text-sm font-medium text-foreground ${className}`} {...props} />
}

function isAuthResponse(value: unknown): value is AuthResponse {
  if (typeof value !== 'object' || value === null) return false
  const response = value as Record<string, unknown>
  return (
    typeof response.access_token === 'string' &&
    typeof response.user_id === 'number' &&
    typeof response.company_id === 'number' &&
    typeof response.company_name === 'string' &&
    typeof response.email === 'string' &&
    (typeof response.display_name === 'string' || response.display_name === null) &&
    (response.join_code === undefined || typeof response.join_code === 'string' || response.join_code === null)
  )
}

async function getResponseError(response: Response): Promise<string> {
  const body: unknown = await response.json().catch(() => null)
  if (typeof body === 'object' && body !== null && 'detail' in body) {
    const detail = body.detail
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail)) {
      const messages = detail
        .map((item: unknown) => {
          if (typeof item !== 'object' || item === null || !('msg' in item)) return null
          return typeof item.msg === 'string' ? item.msg : null
        })
        .filter((message): message is string => message !== null)
      if (messages.length > 0) return messages.join(' ')
    }
  }
  return `Permintaan gagal (${response.status}). Coba lagi.`
}

export default function LoginPage({ onLogin }: LoginPageProps) {
  const [activeTab, setActiveTab] = useState<'signin' | 'register'>('signin')
  const [registerMode, setRegisterMode] = useState<RegisterMode>('create')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [companyName, setCompanyName] = useState('')
  const [displayName, setDisplayName] = useState('')
  const [joinCode, setJoinCode] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>({})
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [registrationSuccess, setRegistrationSuccess] = useState<RegistrationSuccess | null>(null)
  const [hasSavedJoinCode, setHasSavedJoinCode] = useState(false)
  const [joinCodeCopied, setJoinCodeCopied] = useState(false)
  const [copyError, setCopyError] = useState<string | null>(null)

  function changeTab(tab: 'signin' | 'register') {
    setActiveTab(tab)
    setError(null)
    setFieldErrors({})
  }

  function changeRegisterMode(mode: RegisterMode) {
    setRegisterMode(mode)
    setError(null)
    setFieldErrors({})
  }

  async function copyJoinCode() {
    if (!registrationSuccess) return

    try {
      await navigator.clipboard.writeText(registrationSuccess.joinCode)
      setJoinCodeCopied(true)
      setCopyError(null)
      window.setTimeout(() => setJoinCodeCopied(false), 2000)
    } catch {
      setCopyError('Kode tidak dapat disalin. Pilih dan salin secara manual.')
    }
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (isSubmitting) return

    setError(null)
    setFieldErrors({})
    setIsSubmitting(true)

    try {
      const isRegistering = activeTab === 'register'
      const endpoint = isRegistering ? 'register' : 'login'
      const payload = isRegistering
        ? {
            email: email.trim(),
            password,
            display_name: displayName.trim(),
            company_name: registerMode === 'create' ? companyName.trim() : null,
            join_code: registerMode === 'join' ? joinCode.trim().toUpperCase() : null,
          }
        : { email: email.trim(), password }

      const response = await fetch(`${apiBaseUrl}/api/auth/${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })

      if (!response.ok) {
        const responseError = await getResponseError(response)
        if (isRegistering && response.status === 400) {
          if (/personal email providers/i.test(responseError)) {
            setFieldErrors({
              email:
                'Email pribadi (gmail, yahoo, dll.) tidak dapat digunakan untuk membuat perusahaan. Daftarlah dengan email perusahaan Anda.',
            })
          } else if (/is already registered/i.test(responseError)) {
            setFieldErrors({ email: 'Email sudah terdaftar.' })
          } else if (/invalid join code/i.test(responseError)) {
            setFieldErrors({ joinCode: 'Kode bergabung tidak valid.' })
          } else if (/password must be at least/i.test(responseError)) {
            setError('Kata sandi minimal 6 karakter.')
          } else if (/invalid email address/i.test(responseError)) {
            setFieldErrors({ email: 'Alamat email tidak valid.' })
          } else if (/company.?name must not be empty/i.test(responseError)) {
            setFieldErrors({ companyName: 'Nama perusahaan tidak boleh kosong.' })
          } else {
            setError('Pendaftaran gagal. Periksa kembali isian Anda.')
          }
        } else if (isRegistering && response.status === 403) {
          setFieldErrors({
            joinCode:
              'Perusahaan ini hanya menerima pendaftaran dari alamat email dengan domain perusahaan yang sama.',
          })
        } else if (isRegistering && response.status === 409) {
          if (/email domain is not configured/i.test(responseError)) {
            const message =
              'Domain email perusahaan ini belum dikonfigurasi. Hubungi administrator perusahaan Anda.'
            // The join-code field only exists in join mode. In create mode the
            // error used to be written to fieldErrors.joinCode and silently
            // rendered nowhere, leaving the user with no explanation.
            if (registerMode === 'join') setFieldErrors({ joinCode: message })
            else setError(message)
          } else if (registerMode === 'create' && /company.?name/i.test(responseError)) {
            setFieldErrors({
              companyName:
                'Nama perusahaan sudah digunakan. Jika ini perusahaan Anda, pilih "Gabung ke perusahaan yang sudah ada".',
            })
          } else {
            setError('Pendaftaran gagal. Periksa kembali isian Anda.')
          }
        } else if (response.status === 422) {
          setError('Periksa kembali isian Anda.')
        } else if (!isRegistering && response.status === 401) {
          setError('Email atau kata sandi salah.')
        } else {
          setError(responseError)
        }
        return
      }

      const responseBody: unknown = await response.json()
      if (!isAuthResponse(responseBody)) {
        throw new Error('Server mengembalikan respons autentikasi yang tidak valid.')
      }

      const { access_token: token, ...user } = responseBody
      const session = { token, user }
      if (isRegistering && responseBody.join_code != null) {
        setRegistrationSuccess({ session, joinCode: responseBody.join_code })
        setHasSavedJoinCode(false)
        setJoinCodeCopied(false)
        setCopyError(null)
      } else {
        onLogin(session)
      }
    } catch (submitError) {
      setError(
        submitError instanceof Error
          ? submitError.message
          : 'Permintaan tidak dapat diselesaikan. Coba lagi.',
      )
    } finally {
      setIsSubmitting(false)
    }
  }

  return (
    <main className="flex min-h-screen items-center justify-center bg-background px-4 py-10 text-foreground">
      <div className="w-full max-w-md">
        <header className="mb-7 text-center">
          <div className="mx-auto mb-4 flex size-12 items-center justify-center rounded-lg border border-border bg-muted text-primary-text">
            <Landmark aria-hidden="true" className="size-5" strokeWidth={1.8} />
          </div>
          <p className="mb-2 text-xs font-semibold uppercase tracking-[0.16em] text-muted-foreground">
            Sistem Pendukung Keputusan
          </p>
          <h1 className="text-2xl font-semibold tracking-tight text-foreground">
            Bank DSS — Strategi Pemasaran
          </h1>
          <p className="mt-2 text-sm text-muted-foreground">
            Akses aman untuk organisasi Anda
          </p>
        </header>

        <Card>
          <div className="p-6 sm:p-8">
            <div
              aria-label="Opsi autentikasi"
              className="mb-7 grid grid-cols-2 rounded-md bg-muted p-1"
              role="tablist"
            >
              <button
                aria-controls="signin-panel"
                aria-selected={activeTab === 'signin'}
                className={`h-9 rounded text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${activeTab === 'signin' ? 'bg-card text-foreground shadow-sm' : 'text-muted-foreground hover:text-foreground'}`}
                id="signin-tab"
                onClick={() => changeTab('signin')}
                role="tab"
                type="button"
              >
                Masuk
              </button>
              <button
                aria-controls="register-panel"
                aria-selected={activeTab === 'register'}
                className={`h-9 rounded text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${activeTab === 'register' ? 'bg-card text-foreground shadow-sm' : 'text-muted-foreground hover:text-foreground'}`}
                id="register-tab"
                onClick={() => changeTab('register')}
                role="tab"
                type="button"
              >
                Daftar
              </button>
            </div>

            <section
              aria-labelledby={`${activeTab}-tab`}
              id={`${activeTab}-panel`}
              role="tabpanel"
            >
              <div className="mb-5">
                <h2 className="text-lg font-semibold text-foreground">
                  {activeTab === 'signin' ? 'Selamat datang kembali' : 'Buat akun Anda'}
                </h2>
                <p className="mt-1 text-sm text-muted-foreground">
                  {activeTab === 'signin'
                    ? 'Masuk untuk melanjutkan ke ruang kerja Anda.'
                    : 'Siapkan akses untuk organisasi Anda.'}
                </p>
              </div>

              <form className="space-y-4" onSubmit={handleSubmit}>
                {activeTab === 'register' && !registrationSuccess && (
                  <fieldset className="space-y-2">
                    <legend className="mb-2 text-sm font-medium text-foreground">
                      Perusahaan
                    </legend>
                    <label className="flex cursor-pointer items-center gap-3 rounded-md border border-border px-3 py-2.5 text-sm text-foreground transition hover:bg-muted">
                      <input
                        checked={registerMode === 'create'}
                        className="size-4 accent-primary"
                        name="register-mode"
                        onChange={() => changeRegisterMode('create')}
                        type="radio"
                      />
                      Buat perusahaan baru
                    </label>
                    <label className="flex cursor-pointer items-center gap-3 rounded-md border border-border px-3 py-2.5 text-sm text-foreground transition hover:bg-muted">
                      <input
                        checked={registerMode === 'join'}
                        className="size-4 accent-primary"
                        name="register-mode"
                        onChange={() => changeRegisterMode('join')}
                        type="radio"
                      />
                      Gabung ke perusahaan yang sudah ada
                    </label>
                  </fieldset>
                )}

                {registrationSuccess && activeTab === 'register' ? (
                  <section aria-live="polite" className="space-y-5">
                    <div>
                      <div className="flex items-center gap-2 text-success-foreground">
                        <CircleCheck aria-hidden="true" className="size-5" />
                        <h3 className="font-semibold">Perusahaan berhasil dibuat</h3>
                      </div>
                      <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
                        Selamat datang, {registrationSuccess.session.user.display_name}. Perusahaan
                        {' "'}{registrationSuccess.session.user.company_name}{'"'} Anda sudah siap.
                      </p>
                    </div>

                    <div className="rounded-lg border border-warning/40 bg-warning/10 p-4">
                      <p className="text-sm font-medium text-foreground">
                        Kode bergabung perusahaan Anda
                      </p>
                      <div className="mt-2 flex flex-wrap items-center justify-between gap-3">
                        <p className="break-all font-mono text-3xl tracking-widest text-foreground">
                          {registrationSuccess.joinCode}
                        </p>
                        <Button
                          className="rounded-md border-input"
                          onClick={copyJoinCode}
                          type="button"
                          variant="outline"
                        >
                          {joinCodeCopied ? (
                            <Check aria-hidden="true" className="size-4 text-success-foreground" />
                          ) : (
                            <Copy aria-hidden="true" className="size-4" />
                          )}
                          {joinCodeCopied ? 'Tersalin' : 'Salin'}
                        </Button>
                      </div>
                      {copyError && (
                        <p className="mt-2 text-sm text-destructive" role="alert">
                          {copyError}
                        </p>
                      )}
                    </div>

                    <p className="text-sm font-medium leading-relaxed text-destructive">
                      ⚠ Simpan kode ini sekarang. Kode tidak akan ditampilkan lagi. Rekan tim
                      memerlukannya untuk bergabung ke perusahaan Anda.
                    </p>

                    <label className="flex cursor-pointer items-start gap-3 text-sm text-foreground">
                      <input
                        checked={hasSavedJoinCode}
                        className="mt-0.5 size-4 accent-primary"
                        onChange={(event) => setHasSavedJoinCode(event.target.checked)}
                        type="checkbox"
                      />
                      Saya sudah menyimpan kode bergabung
                    </label>

                    <Button
                      className="h-11 w-full rounded-md bg-primary text-sm font-medium text-primary-foreground hover:bg-primary-hover"
                      disabled={!hasSavedJoinCode}
                      onClick={() => onLogin(registrationSuccess.session)}
                      type="button"
                    >
                      Lanjut ke dasbor
                      <ArrowRight aria-hidden="true" className="size-4" />
                    </Button>
                  </section>
                ) : (
                  <>
                <div className="space-y-1.5">
                  <Label htmlFor="email">Alamat email</Label>
                  <div className="relative">
                    <Mail aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
                    <Input
                      autoComplete="email"
                      className="pl-9"
                      id="email"
                      onChange={(event) => setEmail(event.target.value)}
                      placeholder="name@company.com"
                      required
                      type="email"
                      value={email}
                      aria-invalid={Boolean(fieldErrors.email)}
                    />
                  </div>
                  {fieldErrors.email && (
                    <p className="text-sm text-destructive" role="alert">{fieldErrors.email}</p>
                  )}
                  {activeTab === 'register' && (
                    <p className="text-xs leading-relaxed text-muted-foreground">
                      Gunakan email perusahaan. Email pribadi (gmail, yahoo, dll.) tidak
                      diterima untuk perusahaan baru.
                    </p>
                  )}
                </div>

                <div className="space-y-1.5">
                  <Label htmlFor="password">Kata sandi</Label>
                  <div className="relative">
                    <LockKeyhole aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
                    <Input
                      autoComplete={activeTab === 'signin' ? 'current-password' : 'new-password'}
                      className="pl-9"
                      id="password"
                      minLength={activeTab === 'register' ? 8 : undefined}
                      onChange={(event) => setPassword(event.target.value)}
                      placeholder="Masukkan kata sandi"
                      required
                      type="password"
                      value={password}
                    />
                  </div>
                  {activeTab === 'register' && (
                    <p className="text-xs text-muted-foreground">Gunakan minimal 8 karakter.</p>
                  )}
                </div>

                {activeTab === 'register' && (
                  <>
                    {registerMode === 'create' ? (
                    <div className="space-y-1.5">
                      <Label htmlFor="company-name">Nama perusahaan</Label>
                      <div className="relative">
                        <Building2 aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
                        <Input
                          autoComplete="organization"
                          className="pl-9"
                          id="company-name"
                          onChange={(event) => setCompanyName(event.target.value)}
                          placeholder="Bank atau organisasi Anda"
                          required
                          value={companyName}
                          aria-invalid={Boolean(fieldErrors.companyName)}
                        />
                      </div>
                      {fieldErrors.companyName && (
                        <p className="text-sm text-destructive" role="alert">{fieldErrors.companyName}</p>
                      )}
                    </div>
                    ) : (
                      <div className="space-y-1.5">
                        <Label htmlFor="join-code">Kode bergabung</Label>
                        <div className="relative">
                          <KeyRound aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
                          <Input
                            autoCapitalize="characters"
                            className="pl-9 font-mono tracking-wide uppercase"
                            id="join-code"
                            maxLength={10}
                            onChange={(event) => setJoinCode(event.target.value.toUpperCase())}
                            pattern="[A-Z2-9]{10}"
                            placeholder="mis. K7M2X9PQAB"
                            required
                            value={joinCode}
                            aria-invalid={Boolean(fieldErrors.joinCode)}
                          />
                        </div>
                        <p className="text-xs leading-relaxed text-muted-foreground">
                          Minta kode 10 karakter kepada admin Anda. Anda harus mendaftar dengan
                          alamat email dari domain perusahaan yang sama (mis. @bankabc.com).
                        </p>
                        {fieldErrors.joinCode && (
                          <p className="text-sm text-destructive" role="alert">{fieldErrors.joinCode}</p>
                        )}
                      </div>
                    )}

                    <div className="space-y-1.5">
                      <Label htmlFor="display-name">Nama tampilan</Label>
                      <div className="relative">
                        <UserRound aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
                        <Input
                          autoComplete="name"
                          className="pl-9"
                          id="display-name"
                          onChange={(event) => setDisplayName(event.target.value)}
                          placeholder="Nama yang ditampilkan"
                          required
                          value={displayName}
                        />
                      </div>
                    </div>
                  </>
                )}

                {error && (
                  <p
                    aria-live="polite"
                    className="rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2.5 text-sm text-destructive"
                    role="alert"
                  >
                    {error}
                  </p>
                )}

                <Button
                  className="h-11 w-full rounded-md bg-primary text-sm font-medium text-primary-foreground hover:bg-primary-hover"
                  disabled={isSubmitting}
                  type="submit"
                >
                  {isSubmitting ? (
                    <>
                      <LoaderCircle aria-hidden="true" className="size-4 animate-spin" />
                      {activeTab === 'signin' ? 'Sedang masuk...' : 'Membuat akun...'}
                    </>
                  ) : (
                    <>
                      {activeTab === 'signin' ? 'Masuk' : 'Buat akun'}
                      <ArrowRight aria-hidden="true" className="size-4" />
                    </>
                  )}
                </Button>
                </>
                )}
              </form>
            </section>
          </div>
        </Card>

        <footer className="mt-5 flex items-center justify-between text-xs text-muted-foreground">
          <span>Pendukung keputusan pemasaran</span>
          <span className="font-mono tracking-wide">DSS / 01</span>
        </footer>
      </div>
    </main>
  )
}
