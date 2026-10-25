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
            <p className="text-lg font-semibold text-slate-900">{company.company_name}</p>
            <p className="mt-1 text-xs text-slate-500">ID Perusahaan <span className="font-mono">{company.company_id}</span></p>
            {company.join_code && (
              <div className="mt-4 flex flex-wrap items-center gap-3 rounded-md border border-slate-200 bg-slate-50 p-3">
                <div>
                  <p className="text-xs text-slate-500">Kode bergabung tim</p>
                  <p className="font-mono text-xl tracking-widest text-slate-900">{company.join_code}</p>
                </div>
                <button className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-3 py-2 text-sm hover:bg-slate-50" onClick={copyJoinCode} type="button">
                  {copied ? <Check className="size-4 text-green-700" /> : <Copy className="size-4" />}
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
                  <Users aria-hidden="true" className="size-4 text-slate-400" />
                  {member.display_name || 'Anggota'}
                </span>,
                member.email,
                new Date(member.created_at).toLocaleDateString(),
                member.is_you ? <span className="text-xs text-blue-700" key="you">Anda</span> : '',
              ])}
            />
          </Panel>
        </div>
      )}
    </>
  )
}
