import { useEffect, useState } from 'react'
import { Check, Copy, Users } from 'lucide-react'
import { apiRequest, type CompanyProfile } from '@/lib/api'
import { DataTable, ErrorNotice, PageHeading, Panel } from '@/components/common/WorkflowUI'

export default function CompanySettingsPage() {
  const [company, setCompany] = useState<CompanyProfile | null>(null)
  const [error, setError] = useState('')
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    let mounted = true
    apiRequest<CompanyProfile>('/api/company/me')
      .then((data) => { if (mounted) setCompany(data) })
      .catch((loadError: unknown) => {
        if (mounted) setError(loadError instanceof Error ? loadError.message : 'Pengaturan perusahaan tidak dapat dimuat.')
      })
    return () => { mounted = false }
  }, [])

  async function copyJoinCode() {
    if (!company?.join_code) return
    try {
      await navigator.clipboard.writeText(company.join_code)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 2000)
    } catch {
      setError('Kode bergabung tidak dapat disalin. Pilih dan salin secara manual.')
    }
  }

  return (
    <>
      <PageHeading title="Pengaturan perusahaan" description="Lihat profil perusahaan dan anggota tim Anda." />
      {error && <ErrorNotice message={error} />}
      {company && (
        <div className="space-y-5">
          <Panel title="Profil perusahaan">
            <p className="text-lg font-semibold text-card-foreground">{company.company_name}</p>
            <p className="mt-1 text-xs text-muted-foreground">ID Perusahaan <span className="font-mono">{company.company_id}</span></p>
            {company.join_code && (
              <div className="mt-4 flex flex-wrap items-center gap-3 rounded-md border border-border bg-muted p-3">
                <div>
                  <p className="text-xs text-muted-foreground">Kode bergabung tim</p>
                  <p className="font-mono text-xl tracking-widest text-foreground">{company.join_code}</p>
                </div>
                <button className="inline-flex items-center gap-1 rounded-md border border-input bg-background px-3 py-2 text-sm text-foreground hover:bg-muted" onClick={copyJoinCode} type="button">
                  {copied ? <Check className="size-4 text-success-foreground" /> : <Copy className="size-4" />}
                  {copied ? 'Tersalin' : 'Salin kode'}
                </button>
              </div>
            )}
          </Panel>
          <Panel title={`Anggota · ${company.members.length}`}>
            <DataTable
              headers={['Anggota', 'Email', 'Bergabung', '']}
              rows={company.members.map((member) => [
                <span className="inline-flex items-center gap-2" key="member">
                  <Users aria-hidden="true" className="size-4 text-muted-foreground" />
                  {member.display_name || 'Anggota'}
                </span>,
                member.email,
                new Date(member.created_at).toLocaleDateString(),
                member.is_you ? <span className="text-xs text-primary-text" key="you">Anda</span> : '',
              ])}
            />
          </Panel>
        </div>
      )}
    </>
  )
}