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
    <section className="w-full rounded-xl border border-slate-200 bg-white shadow-[0_12px_40px_rgba(15,23,42,0.06)]">
      {children}
    </section>
  )
}

function Input({ className = '', ...props }: InputProps) {
  return (
    <input
      className={`h-11 w-full rounded-md border border-slate-300 bg-white px-3 text-sm text-slate-900 outline-none transition placeholder:text-slate-400 focus:border-[#1e40af] focus:ring-2 focus:ring-[#1e40af]/15 disabled:cursor-not-allowed disabled:bg-slate-50 ${className}`}
      {...props}
    />
  )
}

function Label({ className = '', ...props }: LabelProps) {
  return <label className={`text-sm font-medium text-slate-700 ${className}`} {...props} />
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
  return `Request failed (${response.status}). Please try again.`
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
      setCopyError('Unable to copy the code. Please select and copy it manually.')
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
        if (
          isRegistering &&
          response.status === 400 &&
          /personal email providers/i.test(responseError)
        ) {
          setFieldErrors({ email: responseError })
        } else if (
          isRegistering &&
          response.status === 400 &&
          /email is already registered/i.test(responseError)
        ) {
          setFieldErrors({ email: 'Email is already registered.' })
        } else if (isRegistering && response.status === 400 && /invalid join code/i.test(responseError)) {
          setFieldErrors({ joinCode: 'Invalid join code.' })
        } else if (isRegistering && response.status === 403) {
          setFieldErrors({ joinCode: responseError })
        } else if (
          isRegistering &&
          response.status === 409 &&
          registerMode === 'create' &&
          /company name/i.test(responseError)
        ) {
          setFieldErrors({
            companyName: `${responseError} If this is your company, switch to 'Join an existing company'.`,
          })
        } else if (isRegistering && response.status === 422) {
          setError('Check your inputs.')
        } else {
          setError(responseError)
        }
        return
      }

      const responseBody: unknown = await response.json()
      if (!isAuthResponse(responseBody)) {
        throw new Error('The server returned an invalid authentication response.')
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
          : 'Unable to complete the request. Please try again.',
      )
    } finally {
      setIsSubmitting(false)
    }
  }

  return (
    <main className="flex min-h-screen items-center justify-center bg-white px-4 py-10 text-slate-900">
      <div className="w-full max-w-md">
        <header className="mb-7 text-center">
          <div className="mx-auto mb-4 flex size-12 items-center justify-center rounded-lg border border-slate-200 bg-slate-50 text-[#1e40af]">
            <Landmark aria-hidden="true" className="size-5" strokeWidth={1.8} />
          </div>
          <p className="mb-2 text-xs font-semibold uppercase tracking-[0.16em] text-slate-500">
            Decision Support System
          </p>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-950">
            Bank DSS — Marketing Strategy
          </h1>
          <p className="mt-2 text-sm text-slate-500">
            Secure access for your organization
          </p>
        </header>

        <Card>
          <div className="p-6 sm:p-8">
            <div
              aria-label="Authentication options"
              className="mb-7 grid grid-cols-2 rounded-md bg-slate-100 p-1"
              role="tablist"
            >
              <button
                aria-controls="signin-panel"
                aria-selected={activeTab === 'signin'}
                className={`h-9 rounded text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#1e40af] ${activeTab === 'signin' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-500 hover:text-slate-800'}`}
                id="signin-tab"
                onClick={() => changeTab('signin')}
                role="tab"
                type="button"
              >
                Sign In
              </button>
              <button
                aria-controls="register-panel"
                aria-selected={activeTab === 'register'}
                className={`h-9 rounded text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#1e40af] ${activeTab === 'register' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-500 hover:text-slate-800'}`}
                id="register-tab"
                onClick={() => changeTab('register')}
                role="tab"
                type="button"
              >
                Register
              </button>
            </div>

            <section
              aria-labelledby={`${activeTab}-tab`}
              id={`${activeTab}-panel`}
              role="tabpanel"
            >
              <div className="mb-5">
                <h2 className="text-lg font-semibold text-slate-900">
                  {activeTab === 'signin' ? 'Welcome back' : 'Create your account'}
                </h2>
                <p className="mt-1 text-sm text-slate-500">
                  {activeTab === 'signin'
                    ? 'Sign in to continue to your workspace.'
                    : 'Set up access for your organization.'}
                </p>
              </div>

              <form className="space-y-4" onSubmit={handleSubmit}>
                {activeTab === 'register' && !registrationSuccess && (
                  <fieldset className="space-y-2">
                    <legend className="mb-2 text-sm font-medium text-slate-700">
                      Company
                    </legend>
                    <label className="flex cursor-pointer items-center gap-3 rounded-md border border-slate-200 px-3 py-2.5 text-sm text-slate-700 transition hover:bg-slate-50">
                      <input
                        checked={registerMode === 'create'}
                        className="size-4 accent-[#1e40af]"
                        name="register-mode"
                        onChange={() => changeRegisterMode('create')}
                        type="radio"
                      />
                      Create a new company
                    </label>
                    <label className="flex cursor-pointer items-center gap-3 rounded-md border border-slate-200 px-3 py-2.5 text-sm text-slate-700 transition hover:bg-slate-50">
                      <input
                        checked={registerMode === 'join'}
                        className="size-4 accent-[#1e40af]"
                        name="register-mode"
                        onChange={() => changeRegisterMode('join')}
                        type="radio"
                      />
                      Join an existing company
                    </label>
                  </fieldset>
                )}

                {registrationSuccess && activeTab === 'register' ? (
                  <section aria-live="polite" className="space-y-5">
                    <div>
                      <div className="flex items-center gap-2 text-emerald-700">
                        <CircleCheck aria-hidden="true" className="size-5" />
                        <h3 className="font-semibold">Company created</h3>
                      </div>
                      <p className="mt-2 text-sm leading-relaxed text-slate-600">
                        Welcome, {registrationSuccess.session.user.display_name}. Your company
                        {' "'}{registrationSuccess.session.user.company_name}{'"'} is ready.
                      </p>
                    </div>

                    <div className="rounded-lg border border-amber-300 bg-amber-50 p-4">
                      <p className="text-sm font-medium text-slate-700">
                        Your company join code
                      </p>
                      <div className="mt-2 flex flex-wrap items-center justify-between gap-3">
                        <p className="break-all font-mono text-3xl tracking-widest text-slate-950">
                          {registrationSuccess.joinCode}
                        </p>
                        <Button
                          className="rounded-md border-slate-300"
                          onClick={copyJoinCode}
                          type="button"
                          variant="outline"
                        >
                          {joinCodeCopied ? (
                            <Check aria-hidden="true" className="size-4 text-emerald-700" />
                          ) : (
                            <Copy aria-hidden="true" className="size-4" />
                          )}
                          {joinCodeCopied ? 'Copied' : 'Copy'}
                        </Button>
                      </div>
                      {copyError && (
                        <p className="mt-2 text-sm text-red-700" role="alert">
                          {copyError}
                        </p>
                      )}
                    </div>

                    <p className="text-sm font-medium leading-relaxed text-red-700">
                      ⚠ Save this code now. It will NOT be shown again. Teammates need it to join
                      your company.
                    </p>

                    <label className="flex cursor-pointer items-start gap-3 text-sm text-slate-700">
                      <input
                        checked={hasSavedJoinCode}
                        className="mt-0.5 size-4 accent-[#1e40af]"
                        onChange={(event) => setHasSavedJoinCode(event.target.checked)}
                        type="checkbox"
                      />
                      I have saved my join code
                    </label>

                    <Button
                      className="h-11 w-full rounded-md bg-[#1e40af] text-sm font-medium text-white hover:bg-[#1e3a8a]"
                      disabled={!hasSavedJoinCode}
                      onClick={() => onLogin(registrationSuccess.session)}
                      type="button"
                    >
                      Continue to dashboard
                      <ArrowRight aria-hidden="true" className="size-4" />
                    </Button>
                  </section>
                ) : (
                  <>
                <div className="space-y-1.5">
                  <Label htmlFor="email">Email address</Label>
                  <div className="relative">
                    <Mail aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-slate-400" />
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
                    <p className="text-sm text-red-700" role="alert">{fieldErrors.email}</p>
                  )}
                  {activeTab === 'register' && (
                    <p className="text-xs leading-relaxed text-slate-500">
                      Use your company email. Personal emails (gmail, yahoo, etc.) are not
                      accepted for new companies.
                    </p>
                  )}
                </div>

                <div className="space-y-1.5">
                  <Label htmlFor="password">Password</Label>
                  <div className="relative">
                    <LockKeyhole aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-slate-400" />
                    <Input
                      autoComplete={activeTab === 'signin' ? 'current-password' : 'new-password'}
                      className="pl-9"
                      id="password"
                      minLength={activeTab === 'register' ? 8 : undefined}
                      onChange={(event) => setPassword(event.target.value)}
                      placeholder="Enter your password"
                      required
                      type="password"
                      value={password}
                    />
                  </div>
                  {activeTab === 'register' && (
                    <p className="text-xs text-slate-500">Use at least 8 characters.</p>
                  )}
                </div>

                {activeTab === 'register' && (
                  <>
                    {registerMode === 'create' ? (
                    <div className="space-y-1.5">
                      <Label htmlFor="company-name">Company name</Label>
                      <div className="relative">
                        <Building2 aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-slate-400" />
                        <Input
                          autoComplete="organization"
                          className="pl-9"
                          id="company-name"
                          onChange={(event) => setCompanyName(event.target.value)}
                          placeholder="Your bank or organization"
                          required
                          value={companyName}
                          aria-invalid={Boolean(fieldErrors.companyName)}
                        />
                      </div>
                      {fieldErrors.companyName && (
                        <p className="text-sm text-red-700" role="alert">{fieldErrors.companyName}</p>
                      )}
                    </div>
                    ) : (
                      <div className="space-y-1.5">
                        <Label htmlFor="join-code">Join code</Label>
                        <div className="relative">
                          <KeyRound aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-slate-400" />
                          <Input
                            autoCapitalize="characters"
                            className="pl-9 font-mono tracking-wide uppercase"
                            id="join-code"
                            maxLength={10}
                            onChange={(event) => setJoinCode(event.target.value.toUpperCase())}
                            pattern="[A-Z2-9]{10}"
                            placeholder="e.g. K7M2X9PQAB"
                            required
                            value={joinCode}
                            aria-invalid={Boolean(fieldErrors.joinCode)}
                          />
                        </div>
                        <p className="text-xs leading-relaxed text-slate-500">
                          Ask your admin for the 10-character code. You must register with an
                          email address from the same company domain (e.g. @bankabc.com).
                        </p>
                        {fieldErrors.joinCode && (
                          <p className="text-sm text-red-700" role="alert">{fieldErrors.joinCode}</p>
                        )}
                      </div>
                    )}

                    <div className="space-y-1.5">
                      <Label htmlFor="display-name">Display name</Label>
                      <div className="relative">
                        <UserRound aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-slate-400" />
                        <Input
                          autoComplete="name"
                          className="pl-9"
                          id="display-name"
                          onChange={(event) => setDisplayName(event.target.value)}
                          placeholder="How your name appears"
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
                    className="rounded-md border border-red-200 bg-red-50 px-3 py-2.5 text-sm text-red-700"
                    role="alert"
                  >
                    {error}
                  </p>
                )}

                <Button
                  className="h-11 w-full rounded-md bg-[#1e40af] text-sm font-medium text-white hover:bg-[#1e3a8a]"
                  disabled={isSubmitting}
                  type="submit"
                >
                  {isSubmitting ? (
                    <>
                      <LoaderCircle aria-hidden="true" className="size-4 animate-spin" />
                      {activeTab === 'signin' ? 'Signing in...' : 'Creating account...'}
                    </>
                  ) : (
                    <>
                      {activeTab === 'signin' ? 'Sign In' : 'Create account'}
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

        <footer className="mt-5 flex items-center justify-between text-xs text-slate-400">
          <span>Academic decision support</span>
          <span className="font-mono tracking-wide">DSS / 01</span>
        </footer>
      </div>
    </main>
  )
}
