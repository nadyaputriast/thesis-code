import { useState } from 'react'
import { useEffect } from 'react'
import { NavLink, Outlet, useNavigate } from 'react-router-dom'
import {
  BarChart3,
  Check,
  ChevronDown,
  Clipboard,
  Download,
  History,
  ListOrdered,
  LogOut,
  Network,
  Scale,
  Settings,
  UserRound,
  Upload,
} from 'lucide-react'
import { Avatar, AvatarFallback } from '@/components/ui/avatar'
import { Button } from '@/components/ui/button'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from '@/components/ui/tooltip'

type PipelineStatus = 'pending' | 'active' | 'done' | 'error'

type PipelineState = {
  upload: PipelineStatus
  clustering: PipelineStatus
  fahp: PipelineStatus
  vikor: PipelineStatus
  sensitivity: PipelineStatus
  export: PipelineStatus
}

type AppLayoutProps = {
  pipelineState?: Partial<PipelineState>
}

type StoredUser = {
  email?: string
  display_name?: string | null
  company_name?: string
}

const defaultPipelineState: PipelineState = {
  upload: 'pending',
  clustering: 'pending',
  fahp: 'pending',
  vikor: 'pending',
  sensitivity: 'pending',
  export: 'pending',
}

const pipelineSteps: { key: keyof PipelineState; label: string }[] = [
  { key: 'upload', label: 'Upload' },
  { key: 'clustering', label: 'Clustering' },
  { key: 'fahp', label: 'FAHP' },
  { key: 'vikor', label: 'VIKOR' },
  { key: 'sensitivity', label: 'Sensitivity' },
  { key: 'export', label: 'Export' },
]

const navigationItems = [
  { label: 'Upload', path: '/upload', icon: Upload },
  { label: 'Clustering', path: '/clustering', icon: Network },
  { label: 'FAHP Weighting', path: '/fahp', icon: Scale },
  { label: 'VIKOR Ranking', path: '/vikor', icon: ListOrdered },
  { label: 'Sensitivity', path: '/sensitivity', icon: BarChart3 },
  { label: 'Export', path: '/export', icon: Download },
  { label: 'History', path: '/history', icon: History },
  { label: 'Company Settings', path: '/settings', icon: Settings },
]

function readStoredUser(): StoredUser | null {
  const session = window.localStorage.getItem('bank-dss-session')
  if (session) {
    try {
      const parsed: unknown = JSON.parse(session)
      if (typeof parsed === 'object' && parsed !== null && 'user' in parsed) {
        const user = parsed.user
        if (typeof user === 'object' && user !== null) return user as StoredUser
      }
    } catch {
      // Other app routes own session recovery; the layout can render without profile details.
    }
  }

  const storedUser = window.localStorage.getItem('user')
  if (storedUser) {
    try {
      const parsed: unknown = JSON.parse(storedUser)
      if (typeof parsed === 'object' && parsed !== null) return parsed as StoredUser
    } catch {
      return null
    }
  }

  return null
}

function getInitials(user: StoredUser | null): string {
  const name = user?.display_name?.trim()
  if (name) {
    return name
      .split(/\s+/)
      .slice(0, 2)
      .map((part) => part[0]?.toUpperCase() ?? '')
      .join('')
  }
  return user?.email?.[0]?.toUpperCase() ?? ''
}

function PipelineProgress({ state }: { state: PipelineState }) {
  return (
    <ol aria-label="Pipeline progress" className="hidden items-center gap-1 lg:flex">
      {pipelineSteps.map((step, index) => {
        const status = state[step.key]
        const statusLabel = status[0].toUpperCase() + status.slice(1)

        return (
          <li className="flex items-center gap-1" key={step.key}>
            {index > 0 && <span aria-hidden="true" className="h-px w-4 bg-slate-200" />}
            <Tooltip>
              <TooltipTrigger
                aria-label={`${step.label}: ${statusLabel}`}
                className="flex items-center gap-1.5 rounded-sm outline-none focus-visible:ring-2 focus-visible:ring-blue-700"
                type="button"
              >
                <span
                  aria-hidden="true"
                  className={`flex size-2.5 shrink-0 items-center justify-center rounded-full ${
                    status === 'pending'
                      ? 'bg-slate-300'
                      : status === 'active'
                        ? 'animate-pulse bg-blue-600 ring-2 ring-blue-200'
                        : status === 'done'
                          ? 'bg-green-600 text-white'
                          : 'bg-red-500'
                  }`}
                >
                  {status === 'done' && <Check className="size-2" strokeWidth={3} />}
                </span>
                <span className="hidden text-xs text-slate-600 xl:inline">{step.label}</span>
              </TooltipTrigger>
              <TooltipContent>
                {step.label} · {statusLabel}
              </TooltipContent>
            </Tooltip>
          </li>
        )
      })}
    </ol>
  )
}

export default function AppLayout({ pipelineState }: AppLayoutProps) {
  const navigate = useNavigate()
  const [sessionId, setSessionIdState] = useState(() => window.localStorage.getItem('session_id'))
  const [savedPipelineState, setSavedPipelineState] = useState<Partial<PipelineState>>(() => {
    try {
      return JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}') as Partial<PipelineState>
    } catch {
      return {}
    }
  })
  const [user] = useState(readStoredUser)
  const [copied, setCopied] = useState(false)
  const [copyError, setCopyError] = useState(false)

  const state = { ...defaultPipelineState, ...savedPipelineState, ...pipelineState }

  useEffect(() => {
    const syncSession = () => setSessionIdState(window.localStorage.getItem('session_id'))
    const syncProgress = () => {
      try {
        setSavedPipelineState(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}') as Partial<PipelineState>)
      } catch {
        setSavedPipelineState({})
      }
    }
    window.addEventListener('session-updated', syncSession)
    window.addEventListener('pipeline-progress', syncProgress)
    window.addEventListener('storage', syncSession)
    return () => {
      window.removeEventListener('session-updated', syncSession)
      window.removeEventListener('pipeline-progress', syncProgress)
      window.removeEventListener('storage', syncSession)
    }
  }, [])

  async function copySessionId() {
    if (!sessionId) return
    try {
      await navigator.clipboard.writeText(sessionId)
      setCopied(true)
      setCopyError(false)
      window.setTimeout(() => setCopied(false), 2000)
    } catch {
      setCopied(false)
      setCopyError(true)
    }
  }

  function signOut() {
    for (const key of ['token', 'access_token', 'user', 'bank-dss-session', 'session_id']) {
      window.localStorage.removeItem(key)
    }
    navigate('/login', { replace: true })
  }

  return (
    <TooltipProvider>
      <div className="flex h-screen min-h-0 flex-col overflow-hidden bg-white text-slate-900">
        <header className="flex h-14 shrink-0 items-center justify-between gap-3 border-b border-slate-200 bg-white px-4">
          <div className="flex min-w-0 items-center gap-2.5">
            <BarChart3 aria-hidden="true" className="size-5 shrink-0 text-blue-700" />
            <div className="min-w-0 leading-tight">
              <p className="text-sm font-semibold text-slate-900">Bank DSS</p>
              <p className="text-xs text-slate-500">Marketing Strategy</p>
            </div>
          </div>

          <div className="flex min-w-0 items-center gap-3">
            <PipelineProgress state={state} />

            {sessionId && (
              <Tooltip>
                <TooltipTrigger
                  className="inline-flex h-8 items-center gap-1 rounded-full border border-slate-200 bg-white px-2 text-xs text-slate-600 outline-none hover:bg-slate-50 focus-visible:ring-2 focus-visible:ring-blue-700"
                  type="button"
                  onClick={copySessionId}
                >
                  <span className="font-mono">{sessionId.slice(0, 8)}</span>
                  {copied ? (
                    <Check aria-label="Copied" className="size-3.5 text-green-600" />
                  ) : (
                    <Clipboard aria-label="Copy session ID" className="size-3.5" />
                  )}
                </TooltipTrigger>
                <TooltipContent>
                  {copyError
                    ? 'Unable to copy session ID'
                    : copied
                      ? 'Session ID copied'
                      : 'Session expires in 30 minutes'}
                </TooltipContent>
              </Tooltip>
            )}

            <span aria-hidden="true" className="h-6 w-px shrink-0 bg-slate-200" />
            {user?.company_name && (
              <span className="max-w-32 truncate text-sm text-slate-600">
                {user.company_name}
              </span>
            )}

            <DropdownMenu>
              <DropdownMenuTrigger
                render={
                  <Button
                    aria-label="Open user menu"
                    className="h-auto gap-1 rounded-md p-1"
                    variant="ghost"
                  />
                }
              >
                <Avatar size="sm">
                  <AvatarFallback className="bg-slate-100 text-slate-700">
                    {getInitials(user) || <UserRound className="size-4" />}
                  </AvatarFallback>
                </Avatar>
                <ChevronDown aria-hidden="true" className="size-3.5 text-slate-500" />
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" className="w-56 rounded-md shadow-sm">
                <DropdownMenuItem
                  className="truncate text-xs font-normal text-slate-500"
                  disabled
                >
                  Signed in as {user?.email ?? 'User'}
                </DropdownMenuItem>
                <DropdownMenuItem onClick={() => navigate('/settings')}>
                  <Settings aria-hidden="true" />
                  Company Settings
                </DropdownMenuItem>
                <DropdownMenuSeparator />
                <DropdownMenuItem
                  className="text-red-600 focus:text-red-700"
                  onClick={signOut}
                >
                  <LogOut aria-hidden="true" />
                  Sign out
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
          </div>
        </header>

        <div className="flex min-h-0 flex-1">
          <aside className="hidden w-60 shrink-0 border-r border-slate-200 bg-white py-4 sm:block">
            <nav aria-label="Main navigation" className="space-y-1 px-2">
              {navigationItems.map(({ label, path, icon: Icon }) => (
                <NavLink
                  className={({ isActive }) =>
                    `flex h-10 items-center gap-3 border-l-2 px-3 text-sm transition-colors ${
                      isActive
                        ? 'border-blue-600 bg-blue-50 font-medium text-blue-700'
                        : 'border-transparent text-slate-600 hover:bg-slate-50 hover:text-slate-900'
                    }`
                  }
                  key={path}
                  to={path}
                >
                  <Icon aria-hidden="true" className="size-4 shrink-0" />
                  <span>{label}</span>
                </NavLink>
              ))}
            </nav>
          </aside>

          <main className="flex-1 overflow-y-auto bg-slate-50 p-6">
            <Outlet />
          </main>
        </div>
      </div>
    </TooltipProvider>
  )
}
