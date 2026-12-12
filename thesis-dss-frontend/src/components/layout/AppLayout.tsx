import { useEffect, useState } from 'react'
import { NavLink, Outlet, useNavigate } from 'react-router-dom'
import {
  BarChart3,
  Check,
  ChevronDown,
  ChevronLeft,
  Download,
  History,
  ListOrdered,
  LoaderCircle,
  LogOut,
  Menu,
  Network,
  Scale,
  Settings,
  Upload,
  UserRound,
  X,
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
import { UploadWorkflowProvider } from '@/components/layout/UploadWorkflowProvider'
import { ThemeToggle } from '@/components/layout/ThemeProvider'
import { resetTasks, useBusy } from '@/lib/busy'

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
  { key: 'upload', label: 'Unggah' },
  { key: 'clustering', label: 'Clustering' },
  { key: 'fahp', label: 'FAHP' },
  { key: 'vikor', label: 'VIKOR' },
  { key: 'sensitivity', label: 'Sensitivitas' },
  { key: 'export', label: 'Ekspor' },
]

const navigationItems = [
  { label: 'Unggah', path: '/upload', icon: Upload },
  { label: 'Clustering', path: '/clustering', icon: Network },
  { label: 'Pembobotan FAHP', path: '/fahp', icon: Scale },
  { label: 'Peringkat VIKOR', path: '/vikor', icon: ListOrdered },
  { label: 'Analisis Sensitivitas', path: '/sensitivity', icon: BarChart3 },
  { label: 'Ekspor', path: '/export', icon: Download },
  { label: 'Riwayat', path: '/history', icon: History },
  { label: 'Pengaturan Perusahaan', path: '/settings', icon: Settings },
]

const SIDEBAR_STORAGE_KEY = 'sidebar-collapsed'
const MOBILE_BREAKPOINT = 640 // sm breakpoint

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
    <ol aria-label="Progres pipeline" className="hidden items-center gap-1 lg:flex">
      {pipelineSteps.map((step, index) => {
        const status = state[step.key]
        const statusLabel = {
          pending: 'Menunggu',
          active: 'Aktif',
          done: 'Selesai',
          error: 'Gagal',
        }[status]

        return (
          <li className="flex items-center gap-1" key={step.key}>
            {index > 0 && <span aria-hidden="true" className="h-px w-4 bg-slate-200 dark:bg-slate-700" />}
            <Tooltip>
              <TooltipTrigger
                aria-label={`${step.label}: ${statusLabel}`}
                className="flex items-center gap-1.5 rounded-sm outline-none focus-visible:ring-2 focus-visible:ring-blue-700 dark:focus-visible:ring-blue-400"
                type="button"
              >
                <span
                  aria-hidden="true"
                  className={`flex size-2.5 shrink-0 items-center justify-center rounded-full ${
                    status === 'pending'
                      ? 'bg-slate-300 dark:bg-slate-600'
                      : status === 'active'
                        ? 'animate-pulse bg-blue-600 ring-2 ring-blue-200 dark:ring-blue-800'
                        : status === 'done'
                          ? 'bg-green-600 text-white'
                          : 'bg-red-500'
                  }`}
                >
                  {status === 'done' && <Check className="size-2" strokeWidth={3} />}
                </span>
                <span className="hidden text-xs text-slate-600 dark:text-slate-400 xl:inline">{step.label}</span>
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

function SidebarToggle({
  collapsed,
  onToggle,
  isMobile,
  sidebarOpen,
  onCloseMobile,
}: {
  collapsed: boolean
  onToggle: () => void
  isMobile: boolean
  sidebarOpen: boolean
  onCloseMobile: () => void
}) {
  if (isMobile) {
    return (
      <TooltipProvider>
        <Tooltip>
          <TooltipTrigger>
            <Button
              variant="ghost"
              size="icon"
              onClick={onCloseMobile}
              aria-label={sidebarOpen ? 'Tutup sidebar' : 'Buka sidebar'}
              className="lg:hidden"
            >
              {sidebarOpen ? <X className="h-5 w-5" aria-hidden="true" /> : <Menu className="h-5 w-5" aria-hidden="true" />}
            </Button>
          </TooltipTrigger>
          <TooltipContent side="bottom" align="center">
            {sidebarOpen ? 'Tutup sidebar' : 'Buka sidebar'}
          </TooltipContent>
        </Tooltip>
      </TooltipProvider>
    )
  }

  return (
    <TooltipProvider>
      <Tooltip>
        <TooltipTrigger>
          <Button
            variant="ghost"
            size="icon"
            onClick={onToggle}
            aria-label={collapsed ? 'Perluas sidebar' : 'Ciutkan sidebar'}
            className="absolute -right-2 top-4 lg:hidden sm:block transition-transform duration-200"
            style={{ transform: collapsed ? 'rotate(180deg)' : 'rotate(0deg)' }}
          >
            <ChevronLeft className="h-5 w-5" aria-hidden="true" />
          </Button>
        </TooltipTrigger>
        <TooltipContent side="right" align="center">
          {collapsed ? 'Perluas sidebar' : 'Ciutkan sidebar'}
        </TooltipContent>
      </Tooltip>
    </TooltipProvider>
  )
}

function NavItem({
  label,
  path,
  Icon,
  isActive,
  busy,
  collapsed,
  onClick,
}: {
  label: string
  path: string
  Icon: React.ComponentType<{ className?: string }>
  isActive: boolean
  busy: boolean
  collapsed: boolean
  onClick: (event: React.MouseEvent<HTMLAnchorElement>) => void
}) {
  return (
    <Tooltip>
      <TooltipTrigger>
        <NavLink
          aria-disabled={busy}
          aria-current={isActive ? 'page' : undefined}
          className={`flex h-10 items-center gap-3 border-l-2 px-3 text-sm transition-colors ${
            isActive
              ? 'border-blue-600 bg-blue-50 font-medium text-blue-700 dark:bg-blue-900/20 dark:text-blue-400'
              : 'border-transparent text-slate-600 hover:bg-slate-50 hover:text-slate-900 dark:text-slate-300 dark:hover:bg-slate-800 dark:hover:text-white'
          } ${busy ? 'pointer-events-none opacity-50' : ''}`}
          key={path}
          onClick={onClick}
          tabIndex={busy ? -1 : undefined}
          to={path}
        >
          <Icon aria-hidden="true" className="size-4 shrink-0 flex-shrink-0" />
          {!collapsed && <span className="truncate">{label}</span>}
        </NavLink>
      </TooltipTrigger>
      {collapsed && (
        <TooltipContent side="right" align="center">
          {label}
        </TooltipContent>
      )}
    </Tooltip>
  )
}

export default function AppLayout({ pipelineState }: AppLayoutProps) {
  const navigate = useNavigate()
  const [savedPipelineState, setSavedPipelineState] = useState<Partial<PipelineState>>(() => {
    try {
      return JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}') as Partial<PipelineState>
    } catch {
      return {}
    }
  })
  const [user] = useState(readStoredUser)
  const { busy, label: busyLabel } = useBusy()

  // Sidebar state
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [isMobile, setIsMobile] = useState(false)

  // Initialize sidebar state from localStorage and check mobile
  useEffect(() => {
    const stored = window.localStorage.getItem(SIDEBAR_STORAGE_KEY)
    if (stored !== null) {
      setSidebarCollapsed(JSON.parse(stored))
    }
  }, [])

  // Check mobile viewport
  useEffect(() => {
    const checkMobile = () => {
      const mobile = window.innerWidth < MOBILE_BREAKPOINT
      setIsMobile(mobile)
      if (!mobile) {
        setSidebarOpen(false)
      }
    }

    checkMobile()
    window.addEventListener('resize', checkMobile)
    return () => window.removeEventListener('resize', checkMobile)
  }, [])

  // Persist sidebar collapsed state
  useEffect(() => {
    if (!isMobile) {
      window.localStorage.setItem(SIDEBAR_STORAGE_KEY, JSON.stringify(sidebarCollapsed))
    }
  }, [sidebarCollapsed, isMobile])

  // Close mobile sidebar on navigation
  const handleNavClick = (event: React.MouseEvent<HTMLAnchorElement>) => {
    if (busy) {
      event.preventDefault()
    }
    if (isMobile && sidebarOpen) {
      setSidebarOpen(false)
    }
  }

  const state = { ...defaultPipelineState, ...savedPipelineState, ...pipelineState }

  useEffect(() => {
    const syncProgress = () => {
      try {
        setSavedPipelineState(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}') as Partial<PipelineState>)
      } catch {
        setSavedPipelineState({})
      }
    }
    window.addEventListener('pipeline-progress', syncProgress)
    return () => {
      window.removeEventListener('pipeline-progress', syncProgress)
    }
  }, [])

  function signOut() {
    resetTasks()
    for (const key of ['token', 'access_token', 'user', 'bank-dss-session', 'session_id', 'pipeline_status']) {
      window.localStorage.removeItem(key)
    }
    navigate('/login', { replace: true })
  }

  const sidebarWidth = sidebarCollapsed ? 'w-16' : 'w-60'
  const sidebarTransition = 'transition-all duration-300 ease-in-out'

  return (
    <TooltipProvider>
      <div className="flex h-screen min-h-0 flex-col overflow-hidden bg-background text-foreground">
        {/* Mobile sidebar overlay */}
        {isMobile && sidebarOpen && (
          <div
            className="fixed inset-0 z-40 bg-black/50 lg:hidden"
            onClick={() => setSidebarOpen(false)}
            aria-hidden="true"
          />
        )}

        <header className="flex h-14 shrink-0 items-center justify-between gap-3 border-b border-border bg-background px-4">
          <div className="flex min-w-0 items-center gap-2.5">
            {/* Mobile menu button */}
            {isMobile && (
              <Tooltip>
                <TooltipTrigger>
                  <Button
                    variant="ghost"
                    size="icon"
                    onClick={() => setSidebarOpen(true)}
                    aria-label="Buka sidebar"
                    className="lg:hidden"
                  >
                    <Menu className="h-5 w-5" aria-hidden="true" />
                  </Button>
                </TooltipTrigger>
                <TooltipContent side="bottom" align="center">
                  Buka sidebar
                </TooltipContent>
              </Tooltip>
            )}

            <BarChart3 aria-hidden="true" className="size-5 shrink-0 text-primary" />
            <div className="min-w-0 leading-tight">
              <p className="text-sm font-semibold text-foreground">Bank DSS</p>
              {!sidebarCollapsed && !isMobile && (
                <p className="text-xs text-muted-foreground">Strategi Pemasaran</p>
              )}
            </div>
          </div>

          <div className="flex min-w-0 items-center gap-3">
            {busy && (
              <span
                className="flex max-w-56 items-center gap-1.5 rounded-full bg-primary/10 px-2.5 py-1 text-xs font-medium text-primary"
                role="status"
              >
                <LoaderCircle aria-hidden="true" className="size-3.5 shrink-0 animate-spin" />
                <span className="truncate">{busyLabel || 'Memproses…'}</span>
              </span>
            )}
            <PipelineProgress state={state} />
            <span aria-hidden="true" className="h-6 w-px shrink-0 bg-border" />
            {user?.company_name && (
              <span className="max-w-32 truncate text-sm text-muted-foreground">
                {user.company_name}
              </span>
            )}

            {/* Theme toggle */}
            <ThemeToggle />

            <DropdownMenu>
              <DropdownMenuTrigger
                render={
                  <Button
                    aria-label="Buka menu pengguna"
                    className="h-auto gap-1 rounded-md p-1"
                    variant="ghost"
                  />
                }
              >
                <Avatar size="sm">
                  <AvatarFallback className="bg-muted text-muted-foreground">
                    {getInitials(user) || <UserRound className="size-4" />}
                  </AvatarFallback>
                </Avatar>
                <ChevronDown aria-hidden="true" className="size-3.5 text-muted-foreground" />
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" className="w-56 rounded-md shadow-sm bg-popover text-popover-foreground border border-border">
                <DropdownMenuItem
                  className="truncate text-xs font-normal text-muted-foreground"
                  disabled
                >
                  Masuk sebagai {user?.email ?? 'Pengguna'}
                </DropdownMenuItem>
                <DropdownMenuItem
                  disabled={busy}
                  onClick={() => navigate('/settings')}
                >
                  <Settings aria-hidden="true" className="h-4 w-4" />
                  Pengaturan Perusahaan
                </DropdownMenuItem>
                <DropdownMenuSeparator className="border-border" />
                <DropdownMenuItem
                  className="text-destructive focus:text-destructive"
                  onClick={signOut}
                >
                  <LogOut aria-hidden="true" className="h-4 w-4" />
                  Keluar
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
          </div>
        </header>

        <div className="flex min-h-0 flex-1">
          <aside
            className={`${sidebarWidth} ${sidebarTransition} shrink-0 border-r border-border bg-sidebar py-4 ${isMobile ? 'fixed left-0 top-14 z-50 h-[calc(100vh-3.5rem)] shadow-xl' : 'hidden sm:block'}`}
            style={{ transform: isMobile && !sidebarOpen ? 'translateX(-100%)' : 'translateX(0)' }}
            aria-label="Navigasi utama"
          >
            <nav className="space-y-1 px-2" aria-label="Navigasi utama">
              {navigationItems.map(({ label, path, icon: Icon }) => (
                <NavItem
                  key={path}
                  label={label}
                  path={path}
                  Icon={Icon}
                  isActive={path === window.location.pathname}
                  busy={busy}
                  collapsed={sidebarCollapsed}
                  onClick={handleNavClick}
                />
              ))}
            </nav>

            {/* Sidebar toggle button (desktop only) */}
            {!isMobile && (
              <SidebarToggle
                collapsed={sidebarCollapsed}
                onToggle={() => setSidebarCollapsed((prev) => !prev)}
                isMobile={isMobile}
                sidebarOpen={sidebarOpen}
                onCloseMobile={() => setSidebarOpen(false)}
              />
            )}
          </aside>

          <main
            aria-busy={busy}
            className={`flex-1 overflow-y-auto bg-background/50 p-6 transition-all duration-300 ease-in-out ${
              sidebarCollapsed && !isMobile ? 'lg:ml-16' : 'lg:ml-60'
            }`}
          >
            <UploadWorkflowProvider>
              <Outlet />
            </UploadWorkflowProvider>
          </main>
        </div>
      </div>
    </TooltipProvider>
  )
}