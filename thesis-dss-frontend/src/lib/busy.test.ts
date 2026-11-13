import { act, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'
import { beginTask, resetTasks, useBusy } from '@/lib/busy'

afterEach(() => {
  resetTasks()
})

describe('busy task store', () => {
  it('reports idle with no label initially', () => {
    const { result } = renderHook(() => useBusy())
    expect(result.current).toEqual({ busy: false, label: '' })
  })

  it('tracks nested tasks and exposes the newest label', () => {
    const { result } = renderHook(() => useBusy())

    let releaseOuter = () => {}
    let releaseInner = () => {}
    act(() => {
      releaseOuter = beginTask('outer')
    })
    expect(result.current).toEqual({ busy: true, label: 'outer' })

    act(() => {
      releaseInner = beginTask('inner')
    })
    expect(result.current).toEqual({ busy: true, label: 'inner' })

    act(() => {
      releaseInner()
    })
    expect(result.current).toEqual({ busy: true, label: 'outer' })

    act(() => {
      releaseOuter()
    })
    expect(result.current).toEqual({ busy: false, label: '' })
  })

  it('makes release idempotent', () => {
    const { result } = renderHook(() => useBusy())
    const first = beginTask('one')
    const second = beginTask('two')

    act(() => {
      first()
    })
    expect(result.current.busy).toBe(true)

    act(() => {
      first()
      second()
      second()
    })
    expect(result.current.busy).toBe(false)
  })

  it('resetTasks clears every task even while releases are still pending', () => {
    const { result } = renderHook(() => useBusy())
    const release = beginTask('long request')

    act(() => {
      resetTasks()
    })
    expect(result.current).toEqual({ busy: false, label: '' })

    // A late release after sign-out must not corrupt the new store state.
    act(() => {
      release()
    })
    expect(result.current).toEqual({ busy: false, label: '' })
  })
})
