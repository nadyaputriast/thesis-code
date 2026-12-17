import { useState, type ReactNode } from 'react'
import type { InputHTMLAttributes } from 'react'
import { ChevronDown, CircleHelp, LoaderCircle } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'

export { PipelineStepper } from './PipelineStepper'

export function PageHeading({ title, description, children }: {
  title: string
  description: string
  children?: ReactNode
}) {
  return (
    <header className="mb-6 flex flex-wrap items-start justify-between gap-4">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-foreground">{title}</h1>
        <p className="mt-1 text-sm text-muted-foreground">{description}</p>
      </div>
      {children}
    </header>
  )
}

export function Panel({ title, children }: { title?: string; children: ReactNode }) {
  return (
    <section className="rounded-lg border border-border bg-card p-5">
      {title && <h2 className="mb-4 text-base font-semibold text-card-foreground">{title}</h2>}
      {children}
    </section>
  )
}

/**
 * Same visual shell as Panel, but the body can be folded away.
 *
 * Long analysis reports stack a dozen panels and the reader loses the thread;
 * defaulting the secondary evidence (preprocessing, model selection, raw
 * centroids) to collapsed keeps the outcome visible and the evidence one
 * click away.
 */
export function CollapsiblePanel({
  title,
  description,
  defaultOpen = false,
  children,
}: {
  title: string
  description?: string
  defaultOpen?: boolean
  children: ReactNode
}) {
  const [open, setOpen] = useState(defaultOpen)

  return (
    <section className="rounded-lg border border-border bg-card">
      <button
        aria-expanded={open}
        className="flex w-full items-start justify-between gap-4 px-5 py-4 text-left"
        onClick={() => setOpen((value) => !value)}
        type="button"
      >
        <span>
          <span className="block text-base font-semibold text-card-foreground">{title}</span>
          {description && (
            <span className="mt-0.5 block text-xs font-normal text-muted-foreground">{description}</span>
          )}
        </span>
        <ChevronDown
          aria-hidden="true"
          className={`mt-0.5 size-4 shrink-0 text-muted-foreground transition-transform ${open ? 'rotate-180' : ''}`}
        />
      </button>
      {open && <div className="space-y-4 border-t border-border px-5 py-4">{children}</div>}
    </section>
  )
}

/**
 * Short plain-language explanation for a technical term (CR, Q, S, R, TRS...).
 *
 * Rendered next to the term instead of a long paragraph: the definition is
 * one hover/focus away and does not push the actual numbers down the page.
 * `TooltipTrigger` renders a real <button>, so it is reachable by keyboard
 * and screen readers; the label carries the term for the accessible name.
 */
export function InfoHint({ term, children }: { term: string; children: ReactNode }) {
  return (
    <Tooltip>
      <TooltipTrigger
        aria-label={`Apa itu ${term}?`}
        className="inline-flex shrink-0 cursor-help items-center rounded-full align-middle text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
        type="button"
      >
        <CircleHelp aria-hidden="true" className="size-3.5" />
      </TooltipTrigger>
      <TooltipContent>{children}</TooltipContent>
    </Tooltip>
  )
}

export function ErrorNotice({ message }: { message: string }) {
  return (
    <p className="mb-4 rounded-md border border-destructive/20 bg-destructive/10 px-3 py-2 text-sm text-destructive" role="alert">
      {message}
    </p>
  )
}

export function SubmitButton({ busy, children }: { busy: boolean; children: ReactNode }) {
  return (
    <Button className="rounded-md bg-primary text-primary-foreground hover:bg-primary-hover" disabled={busy} type="submit">
      {busy && <LoaderCircle aria-hidden="true" className="size-4 animate-spin" />}
      {children}
    </Button>
  )
}

/**
 * Dense tabular report.
 *
 * The wrapper owns horizontal scrolling (`overflow-x-auto`), so a wide table
 * never widens the page itself: the panel stays fixed and only the table area
 * scrolls. Headers never wrap; body cells do, so long prose columns stay
 * readable instead of stretching the table.
 *
 * `stickyFirstColumn` pins the identity column (usually the row name) while
 * the numeric columns scroll under it. Opt-in because a sticky cell paints
 * its own background, which would cover a `rowClassName` row highlight.
 */
export function DataTable({ headers, rows, rowClassName, stickyFirstColumn = false }: {
  headers: string[]
  rows: ReactNode[][]
  rowClassName?: (rowIndex: number) => string | undefined
  stickyFirstColumn?: boolean
}) {
  const stickyHead = stickyFirstColumn
    ? 'sticky left-0 z-10 border-r border-border bg-muted'
    : ''
  const stickyCell = stickyFirstColumn
    ? 'sticky left-0 z-[1] border-r border-border bg-card'
    : ''

  return (
    <div className="max-w-full overflow-x-auto overscroll-x-contain rounded-md border border-border">
      <table className="w-full border-collapse text-left text-sm">
        <thead className="bg-muted text-xs font-medium uppercase tracking-wide text-muted-foreground">
          <tr>
            {headers.map((header, headerIndex) => (
              <th
                className={`whitespace-nowrap px-2 py-2 sm:px-3 sm:py-2.5 ${headerIndex === 0 ? stickyHead : ''}`}
                key={header}
                scope="col"
              >
                {header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-border">
          {rows.map((row, index) => (
            <tr className={`text-foreground ${rowClassName?.(index) ?? ''}`} key={index}>
              {row.map((cell, cellIndex) => (
                <td
                  className={`px-2 py-1.5 align-top sm:px-3 sm:py-2.5 ${cellIndex === 0 ? stickyCell : ''}`}
                  key={cellIndex}
                >
                  {cell}
                </td>
              ))}
            </tr>
          ))}
          {rows.length === 0 && (
            <tr><td className="px-3 py-6 text-center text-muted-foreground" colSpan={headers.length}>Belum ada data.</td></tr>
          )}
        </tbody>
      </table>
    </div>
  )
}

export function Field({ label, ...props }: InputHTMLAttributes<HTMLInputElement> & { label: string }) {
  return (
    <label className="block space-y-1.5 text-sm font-medium text-foreground">
      <span>{label}</span>
      <input
        className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm font-normal text-foreground outline-none focus:border-ring focus:ring-2 focus:ring-ring/20"
        {...props}
      />
    </label>
  )
}