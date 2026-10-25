import { useState, type ReactNode } from 'react'
import {
  EMPTY_UPLOAD_WORKFLOW,
  UploadWorkflowContext,
} from '@/components/layout/uploadWorkflow'

export function UploadWorkflowProvider({ children }: { children: ReactNode }) {
  const workflow = useState(EMPTY_UPLOAD_WORKFLOW)
  return (
    <UploadWorkflowContext.Provider value={workflow}>
      {children}
    </UploadWorkflowContext.Provider>
  )
}
