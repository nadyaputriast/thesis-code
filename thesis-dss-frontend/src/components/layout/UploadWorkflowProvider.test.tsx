import { afterEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen } from '@testing-library/react'
import { UploadWorkflowProvider } from '@/components/layout/UploadWorkflowProvider'
import { EMPTY_UPLOAD_WORKFLOW, useUploadWorkflow } from '@/components/layout/uploadWorkflow'

function Consumer() {
  const [workflow, setWorkflow] = useUploadWorkflow()
  return (
    <div>
      <span data-testid="date-format">{workflow.dateFormat}</span>
      <span data-testid="customer">{workflow.customerIdField || 'kosong'}</span>
      <button
        onClick={() => setWorkflow((current) => ({ ...current, dateFormat: 'DD/MM/YYYY' }))}
        type="button"
      >
        Set format
      </button>
      <button
        onClick={() => setWorkflow((current) => ({ ...current, customerIdField: 'customer_id' }))}
        type="button"
      >
        Set kolom
      </button>
    </div>
  )
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe('UploadWorkflowProvider', () => {
  it('starts from the shared empty workflow', () => {
    render(
      <UploadWorkflowProvider>
        <Consumer />
      </UploadWorkflowProvider>,
    )

    expect(screen.getByTestId('date-format')).toHaveTextContent(
      EMPTY_UPLOAD_WORKFLOW.dateFormat,
    )
    expect(screen.getByTestId('customer')).toHaveTextContent('kosong')
  })

  it('shares state between consumers and keeps partial updates', () => {
    render(
      <UploadWorkflowProvider>
        <Consumer />
      </UploadWorkflowProvider>,
    )

    fireEvent.click(screen.getByRole('button', { name: 'Set format' }))
    fireEvent.click(screen.getByRole('button', { name: 'Set kolom' }))

    expect(screen.getByTestId('date-format')).toHaveTextContent('DD/MM/YYYY')
    expect(screen.getByTestId('customer')).toHaveTextContent('customer_id')
  })

  it('throws when the hook is used outside the provider', () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})

    expect(() => render(<Consumer />)).toThrow(
      'useUploadWorkflow must be used within UploadWorkflowProvider.',
    )
  })
})
