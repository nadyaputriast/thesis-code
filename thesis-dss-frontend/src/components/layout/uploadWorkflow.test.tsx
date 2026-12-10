import { describe, expect, it } from 'vitest'
import { render, renderHook, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import { UploadWorkflowProvider } from '@/components/layout/UploadWorkflowProvider'
import {
  EMPTY_UPLOAD_WORKFLOW,
  useUploadWorkflow,
} from '@/components/layout/uploadWorkflow'

function wrapper({ children }: { children: ReactNode }) {
  return <UploadWorkflowProvider>{children}</UploadWorkflowProvider>
}

describe('upload workflow context', () => {
  it('starts from the documented empty state', () => {
    expect(EMPTY_UPLOAD_WORKFLOW).toEqual({
      file: null,
      inspect: null,
      result: null,
      customerIdField: '',
      dateField: '',
      amountField: '',
      transactionIdField: '',
      transactionTypeField: '',
      transactionTypeValue: '',
      dateFormat: 'auto',
    })
  })

  it('provides state and a setter through the provider', () => {
    const { result } = renderHook(() => useUploadWorkflow(), { wrapper })

    expect(result.current[0]).toBe(EMPTY_UPLOAD_WORKFLOW)
    expect(typeof result.current[1]).toBe('function')
  })

  it('throws a clear error outside the provider', () => {
    expect(() => renderHook(() => useUploadWorkflow())).toThrow(
      'useUploadWorkflow must be used within UploadWorkflowProvider.',
    )
  })

  it('renders its children', () => {
    render(
      <UploadWorkflowProvider>
        <p>child</p>
      </UploadWorkflowProvider>,
    )
    expect(screen.getByText('child')).toBeInTheDocument()
  })
})
