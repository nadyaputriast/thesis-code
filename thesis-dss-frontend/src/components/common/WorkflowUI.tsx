import { useState, type ReactNode } from 'react'
import type { InputHTMLAttributes } from 'react'
import { ChevronDown, LoaderCircle } from 'lucide-react'
import { Button } from '@/components/ui/button'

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

export function DataTable({ headers, rows, rowClassName }: {
  headers: string[]
  rows: ReactNode[][]
  rowClassName?: (rowIndex: number) => string | undefined
}) {
  return (
    <div className="overflow-x-auto rounded-md border border-border">
      <table className="w-full border-collapse text-left text-sm">
        <thead className="bg-muted text-xs font-medium uppercase tracking-wide text-muted-foreground">
          <tr>{headers.map((header) => <th className="px-3 py-2.5" key={header}>{header}</th>)}</tr>
        </thead>
        <tbody className="divide-y divide-border">
          {rows.map((row, index) => (
            <tr className={`text-foreground ${rowClassName?.(index) ?? ''}`} key={index}>
              {row.map((cell, cellIndex) => <td className="px-3 py-2.5" key={cellIndex}>{cell}</td>)}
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