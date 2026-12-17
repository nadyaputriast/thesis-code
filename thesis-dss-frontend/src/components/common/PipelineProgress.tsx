import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { AlertCircle, Check } from 'lucide-react'
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from '@/components/ui/tooltip'

export type PipelineStatus = 'pending' | 'active' | 'done' | 'error'

export type PipelineState = {
  upload: PipelineStatus
  clustering: PipelineStatus
  fahp: PipelineStatus
  vikor: PipelineStatus
  sensitivity: PipelineStatus
  export: PipelineStatus
}

export const defaultPipelineState: PipelineState = {
  upload: 'pending',
  clustering: 'pending',
  fahp: 'pending',
  vikor: 'pending',
  sensitivity: 'pending',
  export: 'pending',
}

export const pipelineSteps: { key: keyof PipelineState; label: string; path: string }[] = [
  { key: 'upload', label: 'Unggah', path: '/upload' },
  { key: 'clustering', label: 'Clustering', path: '/clustering' },
  { key: 'fahp', label: 'FAHP', path: '/fahp' },
  { key: 'vikor', label: 'VIKOR', path: '/vikor' },
  { key: 'sensitivity', label: 'Sensitivitas', path: '/sensitivity' },
  { key: 'export', label: 'Ekspor', path: '/export' },
]

const STATUS_LABELS: Record<PipelineStatus, string> = {
  pending: 'Menunggu',
  active: 'Aktif',
  done: 'Selesai',
  error: 'Gagal',
}

function readStoredPipelineState(): Partial<PipelineState> {
  try {
    return JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}') as Partial<PipelineState>
  } catch {
    return {}
  }
}

export function PipelineProgress({
  state,
  currentStep,
}: {
  state?: PipelineState
  currentStep?: keyof PipelineState
}) {
  const [storedState, setStoredState] = useState<Partial<PipelineState>>(() =>
    state ? {} : readStoredPipelineState(),
  )

  useEffect(() => {
    if (state) return
    const syncProgress = () => setStoredState(readStoredPipelineState())
    window.addEventListener('pipeline-progress', syncProgress)
    return () => {
      window.removeEventListener('pipeline-progress', syncProgress)
    }
  }, [state])

  const resolvedState: PipelineState = state ?? {
    ...defaultPipelineState,
    ...storedState,
  }

  if (currentStep) {
    const currentIndex = pipelineSteps.findIndex((step) => step.key === currentStep)
    const currentLabel = pipelineSteps[currentIndex]?.label ?? currentStep

    return (
      <nav
        aria-label="Progres pipeline halaman"
        className="mb-5 rounded-lg border border-border bg-card px-4 py-3"
      >
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
          <p className="text-xs font-medium text-muted-foreground">
            Tahap {currentIndex + 1} dari {pipelineSteps.length} ·{' '}
            <span className="font-semibold text-foreground">{currentLabel}</span>
          </p>
        </div>

        <ol className="flex items-center gap-1.5 overflow-x-auto pb-0.5" role="list">
          {pipelineSteps.map((step, index) => {
            const rawStatus = resolvedState[step.key]
            const isCurrent = step.key === currentStep
            const effectiveStatus: PipelineStatus =
              isCurrent && rawStatus === 'pending' ? 'active' : rawStatus
            const canNavigate =
              step.key === 'upload' ||
              isCurrent ||
              effectiveStatus === 'done' ||
              effectiveStatus === 'active'

            const pillClass = `inline-flex shrink-0 items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
              isCurrent
                ? 'border-primary/40 bg-primary/10 text-primary-text'
                : effectiveStatus === 'done'
                  ? 'border-success/30 bg-success/10 text-success-foreground hover:bg-success/15'
                  : effectiveStatus === 'error'
                    ? 'border-destructive/30 bg-destructive/10 text-destructive'
                    : 'border-border bg-muted/50 text-muted-foreground'
            }`

            const badge = (
              <span
                aria-hidden="true"
                className={`flex size-4 shrink-0 items-center justify-center rounded-full text-[10px] font-semibold ${
                  effectiveStatus === 'done'
                    ? 'bg-success-foreground text-background'
                    : effectiveStatus === 'error'
                      ? 'bg-destructive text-destructive-foreground'
                      : isCurrent || effectiveStatus === 'active'
                        ? 'bg-primary text-primary-foreground'
                        : 'bg-muted-foreground/20 text-muted-foreground'
                }`}
              >
                {effectiveStatus === 'done' ? (
                  <Check className="size-2.5" strokeWidth={3} />
                ) : effectiveStatus === 'error' ? (
                  <AlertCircle className="size-2.5" />
                ) : (
                  index + 1
                )}
              </span>
            )

            return (
              <li className="flex shrink-0 items-center gap-1.5" key={step.key}>
                {index > 0 && (
                  <span
                    aria-hidden="true"
                    className={`h-px w-3 shrink-0 sm:w-5 ${
                      effectiveStatus === 'done' || isCurrent ? 'bg-primary/30' : 'bg-border'
                    }`}
                  />
                )}
                {canNavigate && !isCurrent ? (
                  <Link className={pillClass} to={step.path}>
                    {badge}
                    <span>{step.label}</span>
                  </Link>
                ) : (
                  <span
                    aria-current={isCurrent ? 'step' : undefined}
                    className={pillClass}
                  >
                    {badge}
                    <span>{step.label}</span>
                  </span>
                )}
              </li>
            )
          })}
        </ol>
      </nav>
    )
  }

  return (
    <ol aria-label="Progres pipeline" className="hidden items-center gap-1 lg:flex">
      {pipelineSteps.map((step, index) => {
        const status = resolvedState[step.key]
        const statusLabel = STATUS_LABELS[status]

        return (
          <li className="flex items-center gap-1" key={step.key}>
            {index > 0 && <span aria-hidden="true" className="h-px w-4 bg-border" />}
            <Tooltip>
              <TooltipTrigger
                aria-label={`${step.label}: ${statusLabel}`}
                className="flex items-center gap-1.5 rounded-sm outline-none focus-visible:ring-2 focus-visible:ring-ring"
                type="button"
              >
                <span
                  aria-hidden="true"
                  className={`flex size-2.5 shrink-0 items-center justify-center rounded-full ${
                    status === 'pending'
                      ? 'bg-muted-foreground/40'
                      : status === 'active'
                        ? 'animate-pulse bg-primary ring-2 ring-primary/30'
                        : status === 'done'
                          ? 'bg-success-foreground text-background'
                          : 'bg-destructive'
                  }`}
                >
                  {status === 'done' && <Check className="size-2" strokeWidth={3} />}
                </span>
                <span className="hidden text-xs text-muted-foreground xl:inline">{step.label}</span>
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
