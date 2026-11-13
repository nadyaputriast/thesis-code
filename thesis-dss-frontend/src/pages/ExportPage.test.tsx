import { afterEach, describe, expect, it, vi } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import ExportPage from '@/pages/ExportPage'

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('ExportPage without a session', () => {
  it('disables every action and explains why', () => {
    render(<ExportPage />)

    expect(screen.getByRole('alert')).toHaveTextContent(
      'Unggah data dan selesaikan pipeline sebelum mengekspor atau menyimpan.',
    )
    expect(screen.getByRole('button', { name: 'Unduh Excel' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Unduh JSON' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Simpan analisis' })).toBeDisabled()
  })
})

describe('ExportPage with a session', () => {
  function setupSession() {
    window.localStorage.setItem('session_id', 'session-1')
  }

  it('downloads Excel, clicks a temporary anchor and marks the export done', async () => {
    setupSession()
    const fetchMock = vi.fn().mockResolvedValue(
      new Response('excel-bytes', {
        status: 200,
        headers: { 'Content-Type': 'application/vnd.ms-excel' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
    const createObjectURL = vi.mocked(URL.createObjectURL)
    createObjectURL.mockClear()

    render(<ExportPage />)
    await userEvent.setup().click(screen.getByRole('button', { name: 'Unduh Excel' }))

    await waitFor(() => expect(click).toHaveBeenCalledTimes(1))
    expect(fetchMock.mock.calls[0][0]).toBe('/api/export/excel?session_id=session-1')
    expect(createObjectURL).toHaveBeenCalled()
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:mock')
    expect(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}')).toEqual({
      export: 'done',
    })
  })

  it('downloads JSON using the JSON filename', async () => {
    setupSession()
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(new Response('{"ok":true}', { status: 200 })),
    )
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
    let downloadName = ''
    click.mockImplementation(function (this: HTMLAnchorElement) {
      downloadName = this.download
    })

    render(<ExportPage />)
    await userEvent.setup().click(screen.getByRole('button', { name: 'Unduh JSON' }))

    await waitFor(() => expect(click).toHaveBeenCalled())
    expect(downloadName).toBe('bank-dss-results.json')
  })

  it('reports download failures and marks the export step failed', async () => {
    setupSession()
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(json({ detail: 'Hasil belum lengkap' }, 400)),
    )

    render(<ExportPage />)
    await userEvent.setup().click(screen.getByRole('button', { name: 'Unduh Excel' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Hasil belum lengkap')
    expect(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}')).toEqual({
      export: 'error',
    })
  })

  it('saves the analysis with notes and shows the server message', async () => {
    setupSession()
    const fetchMock = vi.fn().mockResolvedValue(json({ run_id: 'run-1', message: 'Analisis tersimpan.' }))
    vi.stubGlobal('fetch', fetchMock)

    render(<ExportPage />)
    const user = userEvent.setup()
    await user.type(screen.getByLabelText('Catatan (opsional)'), '  catatan penting  ')
    await user.click(screen.getByRole('button', { name: 'Simpan analisis' }))

    expect(await screen.findByText('Analisis tersimpan.')).toBeInTheDocument()
    expect(fetchMock.mock.calls[0][0]).toBe(
      '/api/analysis/save?session_id=session-1&notes=catatan+penting',
    )
    expect((fetchMock.mock.calls[0][1] as RequestInit).method).toBe('POST')
  })

  it('omits an empty notes parameter', async () => {
    setupSession()
    const fetchMock = vi.fn().mockResolvedValue(json({ run_id: 'run-1', message: 'Tersimpan.' }))
    vi.stubGlobal('fetch', fetchMock)

    render(<ExportPage />)
    await userEvent.setup().click(screen.getByRole('button', { name: 'Simpan analisis' }))

    await waitFor(() => expect(fetchMock).toHaveBeenCalled())
    expect(fetchMock.mock.calls[0][0]).toBe('/api/analysis/save?session_id=session-1')
  })

  it('reports save failures', async () => {
    setupSession()
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(json({ detail: 'Penyimpanan penuh' }, 500)),
    )

    render(<ExportPage />)
    await userEvent.setup().click(screen.getByRole('button', { name: 'Simpan analisis' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Penyimpanan penuh')
  })

  it('uses a friendly fallback when a download fails with a non-Error value', async () => {
    setupSession()
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue('boom'))

    render(<ExportPage />)
    await userEvent.setup().click(screen.getByRole('button', { name: 'Unduh Excel' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Ekspor gagal.')
    expect(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}')).toEqual({
      export: 'error',
    })
  })

  it('uses a friendly fallback when a save fails with a non-Error value', async () => {
    setupSession()
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue('boom'))

    render(<ExportPage />)
    await userEvent.setup().click(screen.getByRole('button', { name: 'Simpan analisis' }))

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Analisis tidak dapat disimpan.',
    )
  })

  it('shows progress labels while requests are pending', async () => {
    setupSession()
    vi.stubGlobal('fetch', vi.fn(() => new Promise<Response>(() => {})))

    render(<ExportPage />)
    const user = userEvent.setup()
    await user.click(screen.getByRole('button', { name: 'Unduh Excel' }))

    expect(screen.getByRole('button', { name: 'Menyiapkan Excel…' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Unduh JSON' })).toBeDisabled()
  })
})
