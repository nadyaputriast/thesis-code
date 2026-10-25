import { useSyncExternalStore } from 'react'

/**
 * In-memory task tracker for long-running pipeline calls.
 *
 * Deliberately not persisted: `pipeline_status` in localStorage describes what
 * has been completed, but an "active" flag there survives a crash, a closed
 * tab, or a backend restart and would lock the navigation forever. This store
 * only knows about requests that are alive in *this* tab.
 */

type Task = {
  id: number
  label: string
}

let nextId = 1
let tasks: Task[] = []
const listeners = new Set<() => void>()

function emit() {
  for (const listener of listeners) listener()
}

/**
 * Mark a task as running. Call the returned function exactly once when the
 * request settles; it is idempotent, so a `finally` plus an early return is
 * safe.
 */
export function beginTask(label: string): () => void {
  const id = nextId
  nextId += 1
  tasks = [...tasks, { id, label }]
  emit()

  let released = false
  return () => {
    if (released) return
    released = true
    tasks = tasks.filter((task) => task.id !== id)
    emit()
  }
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

function getCount(): number {
  return tasks.length
}

function getLabel(): string {
  return tasks[tasks.length - 1]?.label ?? ''
}

/**
 * Clear every tracked task. Used on sign-out: the layout unmounts, and a
 * still-running request must not leave a lock behind for the next user of this
 * tab. The request's own release function stays idempotent.
 */
export function resetTasks(): void {
  tasks = []
  emit()
}

export function useBusy(): { busy: boolean; label: string } {
  const count = useSyncExternalStore(subscribe, getCount, getCount)
  const label = useSyncExternalStore(subscribe, getLabel, getLabel)
  return { busy: count > 0, label }
}
