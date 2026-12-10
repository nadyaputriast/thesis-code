import { createContext, useContext, type Dispatch, type SetStateAction } from 'react'
import type { UploadInspectResult, UploadResult } from '@/lib/api'

export type UploadWorkflowState = {
  file: File | null
  /** Result of POST /api/upload/inspect: the parsed, staged upload. */
  inspect: UploadInspectResult | null
  result: UploadResult | null
  customerIdField: string
  dateField: string
  amountField: string
  transactionIdField: string
  /**
   * Column holding the transaction type. Empty string disables the selection
   * stage entirely (every row is analysed, the old behaviour).
   */
  transactionTypeField: string
  /** Comma-separated allowed values, e.g. "Purchase". Empty = backend default. */
  transactionTypeValue: string
  /** UI label from `supported_date_formats`, "auto" means server-side detection. */
  dateFormat: string
}

export const EMPTY_UPLOAD_WORKFLOW: UploadWorkflowState = {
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
}

export const UploadWorkflowContext = createContext<
  [UploadWorkflowState, Dispatch<SetStateAction<UploadWorkflowState>>] | null
>(null)

export function useUploadWorkflow() {
  const workflow = useContext(UploadWorkflowContext)
  if (!workflow) {
    throw new Error('useUploadWorkflow must be used within UploadWorkflowProvider.')
  }
  return workflow
}
