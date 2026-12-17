import { useEffect, useRef, useState } from 'react'
import { apiRequest } from '@/lib/api'
import { DataTable, ErrorNotice, PageHeading, Panel } from '@/components/common/WorkflowUI'

type RunSummary = {
  run_id: string
  company_name: string
  notes: string | null
  saved_at: string
  n_customers: number | null
  winning_model: string | null
  winning_k: number | null
  winning_silhouette: number | null
}

type RunDetail = {
  run: RunSummary & { company_id: number }
  clusters: Record<string, unknown>[]
  rankings: Record<string, unknown>[]
  fahp_weights: Record<string, unknown>[]
}

export default function HistoryPage() {
  const [runs, setRuns] = useState<RunSummary[]>([])
  const [detail, setDetail] = useState<RunDetail | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [activeTab, setActiveTab] = useState<string | number>('all')
  const detailRef = useRef<HTMLDivElement | null>(null)

  async function loadRuns() {
    setBusy(true)
    try {
      const data = await apiRequest<{ total: number; runs: RunSummary[] }>('/api/analysis/runs')
      setRuns(data.runs)
      setError('')
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : 'Riwayat analisis tidak dapat dimuat.')
    } finally {
      setBusy(false)
    }
  }

  useEffect(() => {
    let mounted = true
    apiRequest<{ total: number; runs: RunSummary[] }>('/api/analysis/runs')
      .then((data) => { if (mounted) setRuns(data.runs) })
      .catch((loadError: unknown) => {
        if (mounted) setError(loadError instanceof Error ? loadError.message : 'Riwayat analisis tidak dapat dimuat.')
      })
    return () => { mounted = false }
  }, [])

  async function viewRun(runId: string) {
    setError('')
    try {
      const data = await apiRequest<RunDetail>(`/api/analysis/runs/${encodeURIComponent(runId)}`)
      setDetail(data)
      setActiveTab('all')
      window.requestAnimationFrame(() => {
        const el = detailRef.current
        if (el) {
          const rect = el.getBoundingClientRect()
          if (rect.top > window.innerHeight) {
            el.scrollIntoView({ behavior: 'smooth', block: 'start' })
          }
        }
      })
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : 'Proses ini tidak dapat dimuat.')
    }
  }

  async function deleteRun(runId: string) {
    if (!window.confirm(`Hapus proses analisis ${runId}? Tindakan ini tidak dapat dibatalkan.`)) return
    setError('')
    try {
      await apiRequest(`/api/analysis/runs/${encodeURIComponent(runId)}`, { method: 'DELETE' })
      if (detail?.run.run_id === runId) setDetail(null)
      await loadRuns()
    } catch (deleteError) {
      setError(deleteError instanceof Error ? deleteError.message : 'Proses ini tidak dapat dihapus.')
    }
  }

  const clusterIndices = detail
    ? Array.from(new Set(detail.rankings.map((r) => Number(r.cluster_index)))).sort((a, b) => a - b)
    : []

  const filteredRankings = detail
    ? activeTab === 'all'
      ? detail.rankings
      : detail.rankings.filter((r) => Number(r.cluster_index) === Number(activeTab))
    : []

  return (
    <>
      <PageHeading title="Riwayat analisis" description="Tinjau dan kelola analisis tersimpan untuk perusahaan Anda.">
        <button className="rounded-md border border-border bg-card px-3 py-2 text-sm text-foreground hover:bg-muted" disabled={busy} onClick={() => void loadRuns()} type="button">
          {busy ? 'Menyegarkan…' : 'Segarkan'}
        </button>
      </PageHeading>
      {error && <ErrorNotice message={error} />}
      <Panel title={`Proses tersimpan · ${runs.length}`}>
        <DataTable
          headers={['ID Proses', 'Disimpan', 'Model', 'Cluster', 'Pelanggan', 'Catatan', 'Aksi']}
          rowClassName={(index) => runs[index]?.run_id === detail?.run.run_id ? 'bg-accent' : undefined}
          rows={runs.map((run) => {
            const isActive = detail?.run.run_id === run.run_id
            return [
              <span className="font-mono" key="id">{run.run_id}</span>,
              new Date(run.saved_at).toLocaleString(),
              run.winning_model ?? '—',
              run.winning_k == null ? '—' : <span className="font-mono" key="k">{run.winning_k}</span>,
              run.n_customers == null ? '—' : <span className="font-mono" key="customers">{run.n_customers}</span>,
              run.notes || '—',
              <span className="flex items-center gap-3" key="actions">
                <button
                  className={`text-primary-text hover:underline font-medium ${isActive ? 'text-accent-foreground' : ''}`}
                  onClick={() => void viewRun(run.run_id)}
                  type="button"
                >
                  {isActive ? 'Sedang dilihat' : 'Lihat'}
                </button>
                <button className="text-destructive hover:underline text-destructive" onClick={() => void deleteRun(run.run_id)} type="button">Hapus</button>
              </span>,
            ]
          })}
        />
      </Panel>
      {detail && (
        <div className="mt-5 space-y-5" ref={detailRef}>
          <Panel title={`Detail proses · ${detail.run.run_id}`}>
            <dl className="grid gap-4 sm:grid-cols-3">
              <div><dt className="text-xs text-muted-foreground">Silhouette</dt><dd className="font-mono">{detail.run.winning_silhouette?.toFixed(4) ?? '—'}</dd></div>
              <div><dt className="text-xs text-muted-foreground">Catatan tersimpan</dt><dd>{detail.run.notes || '—'}</dd></div>
              <div><dt className="text-xs text-muted-foreground">Cluster tersimpan</dt><dd className="font-mono">{detail.clusters.length}</dd></div>
            </dl>
            <div className="mt-4 border-t border-border pt-4">
              <p className="mb-2 text-xs font-medium uppercase tracking-wide text-muted-foreground">
                Strategi Peringkat #1 per Cluster
              </p>
              <div className="flex flex-wrap gap-2">
                {clusterIndices.map((cIdx) => {
                  const topRank = detail.rankings.find(
                    (r) => Number(r.cluster_index) === cIdx && Number(r.rank) === 1
                  )
                  return (
                    <div
                      key={cIdx}
                      className="rounded-md border border-border bg-muted px-3 py-2 text-xs"
                    >
                      <span className="font-semibold text-foreground">Cluster {cIdx + 1}:</span>{' '}
                      <span className="font-medium text-secondary-foreground">
                        {String(topRank?.strategy_label ?? '—')}
                      </span>
                      {topRank?.q_modified != null && typeof topRank.q_modified === 'number' && (
                        <span className="ml-1.5 font-mono text-muted-foreground">
                          (Q: {topRank.q_modified.toFixed(4)})
                        </span>
                      )}
                    </div>
                  )
                })}
              </div>
            </div>
          </Panel>
          <Panel title="Peringkat strategi tersimpan">
            <div className="mb-4 flex flex-wrap gap-2">
              <button
                aria-pressed={activeTab === 'all'}
                className={`rounded-md border px-3 py-1.5 text-xs font-medium ${
                  activeTab === 'all'
                    ? 'border-primary bg-accent text-accent-foreground'
                    : 'border-border bg-card text-foreground hover:bg-muted'
                }`}
                onClick={() => setActiveTab('all')}
                type="button"
              >
                Semua Cluster
              </button>
              {clusterIndices.map((cIdx) => {
                const active = activeTab === cIdx
                return (
                  <button
                    key={cIdx}
                    aria-pressed={active}
                    className={`rounded-md border px-3 py-1.5 text-xs font-medium ${
                      active
                        ? 'border-primary bg-accent text-accent-foreground'
                        : 'border-border bg-card text-foreground hover:bg-muted'
                    }`}
                    onClick={() => setActiveTab(cIdx)}
                    type="button"
                  >
                    Cluster {cIdx + 1}
                  </button>
                )
              })}
            </div>
            <DataTable
              headers={['Cluster', 'Peringkat', 'Strategi', 'Skor Q']}
              rowClassName={(index) => {
                const item = filteredRankings[index]
                if (item && Number(item.rank) === 1) {
                  return 'bg-accent font-medium'
                }
                return undefined
              }}
              rows={filteredRankings.map((item) => {
                const isTop = Number(item.rank) === 1
                return [
                  String(Number(item.cluster_index) + 1),
                  <span className={isTop ? 'font-semibold text-accent-foreground' : 'font-mono'} key="rank">
                    {String(item.rank ?? '—')}
                  </span>,
                  <span key="strat" className="inline-flex items-center gap-2">
                    <span className="font-medium text-foreground">{String(item.strategy_label ?? '—')}</span>
                    {isTop && (
                      <span className="rounded-full bg-accent px-2 py-0.5 text-xs font-medium text-accent-foreground">
                        Rekomendasi #1
                      </span>
                    )}
                  </span>,
                  typeof item.q_modified === 'number' ? item.q_modified.toFixed(4) : '—',
                ]
              })}
            />
          </Panel>
        </div>
      )}
    </>
  )
}
