import { CheckCircle2 } from 'lucide-react'

export type PipelineStepKey =
  | 'upload'
  | 'clustering'
  | 'fahp'
  | 'vikor'
  | 'sensitivity'

const STEP_ORDER: PipelineStepKey[] = [
  'upload',
  'clustering',
  'fahp',
  'vikor',
  'sensitivity',
]

const STEP_LABELS: Record<PipelineStepKey, string> = {
  upload: 'Unggah',
  clustering: 'Clustering',
  fahp: 'FAHP',
  vikor: 'VIKOR',
  sensitivity: 'Sensitivitas',
}

const STEP_HREFS: Record<PipelineStepKey, string> = {
  upload: '/upload',
  clustering: '/clustering',
  fahp: '/fahp',
  vikor: '/vikor',
  sensitivity: '/sensitivity',
}

interface PipelineStepperProps {
  currentStep: PipelineStepKey
  completedSteps: PipelineStepKey[]
  /** Optional: step status for more granular states */
  stepStatus?: Partial<Record<PipelineStepKey, 'pending' | 'active' | 'done' | 'error'>>
}

export function PipelineStepper({
  currentStep,
  completedSteps,
  stepStatus,
}: PipelineStepperProps) {
  return (
    <nav aria-label="Progres pipeline analisis" className="mb-6">
      <ol className="flex items-center gap-2 overflow-x-auto pb-2 snap-x snap-mandatory" role="list">
        {STEP_ORDER.map((step, index) => {
          const isCompleted = completedSteps.includes(step)
          const isCurrent = step === currentStep
          const status = stepStatus?.[step] ?? (isCompleted ? 'done' : isCurrent ? 'active' : 'pending')
          const isClickable = isCompleted || isCurrent

          return (
            <li key={step} className="flex items-center gap-1.5 shrink-0 snap-start">
              <button
                type="button"
                disabled={!isClickable}
                onClick={() => window.location.href = STEP_HREFS[step]}
                className={`
                  relative flex items-center gap-1.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors
                  focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring
                  ${status === 'done'
                    ? 'bg-success/10 text-success-foreground border border-success/30'
                    : status === 'active'
                    ? 'bg-primary/10 text-primary-text border border-primary/30 shadow-sm'
                    : status === 'error'
                    ? 'bg-destructive/10 text-destructive border border-destructive/30'
                    : 'bg-muted text-muted-foreground border border-border hover:bg-muted/80'
                  }
                `}
                aria-current={isCurrent ? 'step' : undefined}
              >
                <span
                  className={`
                    flex size-5 items-center justify-center rounded-full text-xs font-semibold
                    ${status === 'done'
                      ? 'bg-success-foreground text-background'
                      : status === 'active'
                      ? 'bg-primary-text text-primary-foreground animate-pulse'
                      : status === 'error'
                      ? 'bg-destructive text-destructive-foreground'
                      : 'bg-transparent text-muted-foreground'
                    }
                  `}
                  aria-hidden="true"
                >
                  {status === 'done' ? <CheckCircle2 className="size-3.5" /> : index + 1}
                </span>
                <span className="hidden sm:inline">{STEP_LABELS[step]}</span>
              </button>

              {index < STEP_ORDER.length - 1 && (
                <span
                  className={`
                    h-px w-12 shrink-0
                    ${status === 'done' ? 'bg-success/30' : 'bg-border'}
                  `}
                  aria-hidden="true"
                />
              )}
            </li>
          )
        })}
      </ol>
      <p className="mt-2 text-xs text-muted-foreground text-center sm:text-left">
        Anda berada di tahap <strong>{STEP_LABELS[currentStep]}</strong>.
        {completedSteps.length > 0 && (
          <> {' · '} Selesai: {completedSteps.map((s) => STEP_LABELS[s]).join(', ')} </>
        )}
      </p>
    </nav>
  )
}