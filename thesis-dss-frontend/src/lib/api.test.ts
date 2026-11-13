import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  ApiError,
  apiDownload,
  apiRequest,
  clearSessionId,
  fetchSessionInfo,
  getCurrentSessionId,
  requireSessionId,
  resetPipelineProgress,
  setSessionId,
  updatePipelineStep,
} from '@/lib/api'
import { setToken } from '@/lib/auth'

function jsonResponse(body: unknown, init: ResponseInit = {}) {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
    ...init,
  })
}

function installFetch(mock: ReturnType<typeof vi.fn>) {
  vi.stubGlobal('fetch', mock)
  return mock
}

const originalLocation = window.location

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
  Object.defineProperty(window, 'location', {
    configurable: true,
    writable: true,
    value: originalLocation,
  })
})

describe('apiRequest', () => {
  it('sends JSON requests with the bearer token and merges headers', async () => {
    setToken('token-123')
    const fetchMock = installFetch(
      vi.fn().mockResolvedValue(jsonResponse({ ok: true })),
    )

    const result = await apiRequest<{ ok: boolean }>('/api/example', {
      method: 'POST',
      headers: { 'X-Trace': 'abc' },
      body: JSON.stringify({ value: 1 }),
    })

    expect(result).toEqual({ ok: true })
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('/api/example')
    expect(init.method).toBe('POST')
    const headers = init.headers as Headers
    expect(headers.get('Authorization')).toBe('Bearer token-123')
    expect(headers.get('X-Trace')).toBe('abc')
    expect(headers.get('Content-Type')).toBe('application/json')
  })

  it('does not force a content type for FormData bodies', async () => {
    const fetchMock = installFetch(
      vi.fn().mockResolvedValue(jsonResponse({ ok: true })),
    )

    await apiRequest('/api/upload', { method: 'POST', body: new FormData() })

    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect((init.headers as Headers).has('Content-Type')).toBe(false)
  })

  it('returns undefined for 204 responses', async () => {
    installFetch(vi.fn().mockResolvedValue(new Response(null, { status: 204 })))

    await expect(apiRequest('/api/delete', { method: 'DELETE' })).resolves.toBeUndefined()
  })

  it('parses string detail and backend error code', async () => {
    installFetch(
      vi.fn().mockResolvedValue(
        jsonResponse({ detail: 'Sesi sudah berakhir', code: 'session_expired' }, { status: 410 }),
      ),
    )

    const error = await apiRequest('/api/session/x').catch((caught: unknown) => caught)

    expect(error).toBeInstanceOf(ApiError)
    expect(error).toMatchObject({
      message: 'Sesi sudah berakhir',
      status: 410,
      code: 'session_expired',
      name: 'ApiError',
    })
  })

  it('joins FastAPI validation detail messages', async () => {
    installFetch(
      vi.fn().mockResolvedValue(
        jsonResponse(
          {
            detail: [
              { loc: ['body', 'email'], msg: 'field required' },
              { loc: ['body', 'password'], msg: 'too short' },
              { loc: ['body'], msg: 42 },
            ],
          },
          { status: 422 },
        ),
      ),
    )

    const error = (await apiRequest('/api/auth/login').catch((caught: unknown) => caught)) as ApiError

    expect(error.message).toBe('field required too short')
    expect(error.code).toBeNull()
  })

  it('uses detail.message for structured errors', async () => {
    installFetch(
      vi.fn().mockResolvedValue(
        jsonResponse({ detail: { message: 'Data tidak ditemukan' } }, { status: 404 }),
      ),
    )

    const error = (await apiRequest('/api/x').catch((caught: unknown) => caught)) as ApiError
    expect(error.message).toBe('Data tidak ditemukan')
  })

  it('falls back to a status message for non-JSON or unrecognised errors', async () => {
    installFetch(
      vi.fn().mockResolvedValue(
        new Response('upstream exploded', { status: 502, headers: { 'Content-Type': 'text/plain' } }),
      ),
    )

    const error = (await apiRequest('/api/x').catch((caught: unknown) => caught)) as ApiError
    expect(error.message).toBe('Permintaan gagal (502).')
  })

  it('clears authentication state on 401 but still returns the response', async () => {
    setToken('stale')
    window.localStorage.setItem('user', '{}')
    window.localStorage.setItem('session_id', 'session-1')
    // jsdom marks Location.assign as non-configurable, so spyOn cannot replace
    // it. Swap the whole location object instead; afterEach restores it.
    const assign = vi.fn()
    Object.defineProperty(window, 'location', {
      configurable: true,
      writable: true,
      value: { ...originalLocation, assign },
    })
    installFetch(vi.fn().mockResolvedValue(new Response(null, { status: 401 })))

    const error = (await apiRequest('/api/private').catch((caught: unknown) => caught)) as ApiError

    expect(error.status).toBe(401)
    expect(window.localStorage.getItem('token')).toBeNull()
    expect(window.localStorage.getItem('user')).toBeNull()
    expect(window.localStorage.getItem('session_id')).toBeNull()
    expect(assign).toHaveBeenCalledWith('/login')
  })

  it('converts the 10 minute request timeout into a releasable ApiError', async () => {
    vi.useFakeTimers()
    const fetchMock = vi.fn(
      (_url: string, init: RequestInit) =>
        new Promise<Response>((_resolve, reject) => {
          init.signal?.addEventListener('abort', () => {
            reject(new DOMException('The operation was aborted.', 'AbortError'))
          })
        }),
    )
    installFetch(fetchMock)

    const request = apiRequest('/api/slow')
    const assertion = expect(request).rejects.toMatchObject({
      message: 'Permintaan melewati batas waktu 10 menit. Periksa backend lalu coba lagi.',
      status: 0,
      code: 'request_timeout',
    })

    await vi.advanceTimersByTimeAsync(10 * 60 * 1000)
    await assertion
  })

  it('rethrows caller aborts without turning them into timeouts', async () => {
    const controller = new AbortController()
    const fetchMock = vi.fn(
      (_url: string, init: RequestInit) =>
        new Promise<Response>((_resolve, reject) => {
          init.signal?.addEventListener('abort', () => {
            reject(new DOMException('Aborted', 'AbortError'))
          })
        }),
    )
    installFetch(fetchMock)

    const request = apiRequest('/api/cancelled', { signal: controller.signal })
    controller.abort()

    await expect(request).rejects.toThrow('Aborted')
  })

  it('aborts before fetching when the caller signal is already aborted', async () => {
    const controller = new AbortController()
    controller.abort()
    let sawAbortedSignal = false
    const fetchMock = vi.fn((_url: string, init: RequestInit) => {
      sawAbortedSignal = init.signal?.aborted === true
      return Promise.reject(new DOMException('Aborted', 'AbortError'))
    })
    installFetch(fetchMock)

    await expect(
      apiRequest('/api/cancelled', { signal: controller.signal }),
    ).rejects.toThrow('Aborted')
    expect(sawAbortedSignal).toBe(true)
  })
})

describe('apiDownload', () => {
  it('returns the response blob', async () => {
    installFetch(
      vi.fn().mockResolvedValue(
        new Response('csv,data', {
          status: 200,
          headers: { 'Content-Type': 'text/csv' },
        }),
      ),
    )

    const blob = await apiDownload('/api/export/excel?session_id=x')

    expect(await blob.text()).toBe('csv,data')
  })

  it('throws ApiError for failed downloads', async () => {
    installFetch(
      vi.fn().mockResolvedValue(jsonResponse({ detail: 'Belum siap' }, { status: 400 })),
    )

    const error = (await apiDownload('/api/export/json').catch((caught: unknown) => caught)) as ApiError
    expect(error).toMatchObject({ message: 'Belum siap', status: 400 })
  })
})

describe('session helpers', () => {
  it('reads, writes, requires and clears the session id', async () => {
    expect(getCurrentSessionId()).toBeNull()
    expect(() => requireSessionId()).toThrow(ApiError)

    const updated = vi.fn()
    window.addEventListener('session-updated', updated)
    setSessionId('session-42')

    expect(getCurrentSessionId()).toBe('session-42')
    expect(requireSessionId()).toBe('session-42')
    expect(updated).toHaveBeenCalledTimes(1)

    clearSessionId()
    expect(getCurrentSessionId()).toBeNull()
    expect(updated).toHaveBeenCalledTimes(2)
    window.removeEventListener('session-updated', updated)
  })

  it('requires upload before a session can be used', () => {
    const error = (() => {
      try {
        requireSessionId()
        return null
      } catch (caught) {
        return caught as ApiError
      }
    })()

    expect(error).toMatchObject({
      message: 'Unggah file transaksi untuk memulai sesi pipeline.',
      code: 'session_expired',
      status: 400,
    })
  })

  it('fetches session info from the encoded endpoint', async () => {
    const fetchMock = installFetch(
      vi.fn().mockResolvedValue(jsonResponse({ session_id: 'a/b' })),
    )

    await fetchSessionInfo('a/b')

    expect(fetchMock.mock.calls[0][0]).toBe('/api/session/a%2Fb')
  })

  it('updates pipeline progress and recovers from corrupt storage', () => {
    const updated = vi.fn()
    window.addEventListener('pipeline-progress', updated)

    updatePipelineStep('clustering', 'active')
    updatePipelineStep('fahp', 'done')

    expect(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}')).toEqual({
      clustering: 'active',
      fahp: 'done',
    })
    expect(updated).toHaveBeenCalledTimes(2)

    window.localStorage.setItem('pipeline_status', 'not-json')
    updatePipelineStep('vikor', 'error')

    expect(JSON.parse(window.localStorage.getItem('pipeline_status') ?? '{}')).toEqual({
      vikor: 'error',
    })

    resetPipelineProgress()
    expect(window.localStorage.getItem('pipeline_status')).toBeNull()
    window.removeEventListener('pipeline-progress', updated)
  })
})
