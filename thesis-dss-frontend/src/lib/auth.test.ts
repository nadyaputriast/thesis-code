import { describe, expect, it } from 'vitest'
import {
  clearSessionId,
  clearToken,
  getSessionId,
  getToken,
  getUser,
  setSessionId,
  setToken,
} from '@/lib/auth'

describe('auth storage', () => {
  it('stores and clears the token', () => {
    expect(getToken()).toBeNull()
    setToken('abc')
    expect(getToken()).toBe('abc')
    clearToken()
    expect(getToken()).toBeNull()
  })

  it('stores and clears the session id', () => {
    expect(getSessionId()).toBeNull()
    setSessionId('session-1')
    expect(getSessionId()).toBe('session-1')
    clearSessionId()
    expect(getSessionId()).toBeNull()
  })

  it('parses the stored user', () => {
    expect(getUser()).toBeNull()
    window.localStorage.setItem('user', JSON.stringify({ email: 'a@b.test', user_id: 1 }))
    expect(getUser()).toEqual({ email: 'a@b.test', user_id: 1 })
  })

  it('lets malformed user JSON throw rather than returning a fake user', () => {
    window.localStorage.setItem('user', '{broken')
    expect(() => getUser()).toThrow(SyntaxError)
  })
})
