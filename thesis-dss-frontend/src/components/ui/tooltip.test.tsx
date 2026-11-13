import { describe, expect, it } from 'vitest'
import { fireEvent, render, screen } from '@testing-library/react'
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/tooltip'

describe('Tooltip', () => {
  it('opens on focus and exposes the content', async () => {
    render(
      <TooltipProvider delay={0}>
        <Tooltip>
          <TooltipTrigger>Info</TooltipTrigger>
          <TooltipContent>Penjelasan metrik</TooltipContent>
        </Tooltip>
      </TooltipProvider>,
    )

    const trigger = screen.getByRole('button', { name: 'Info' })
    fireEvent.focus(trigger)

    expect(await screen.findByText('Penjelasan metrik')).toHaveAttribute(
      'data-slot',
      'tooltip-content',
    )
  })

  it('opens on pointer entry', async () => {
    render(
      <TooltipProvider delay={0}>
        <Tooltip>
          <TooltipTrigger>Hover</TooltipTrigger>
          <TooltipContent>Konten hover</TooltipContent>
        </Tooltip>
      </TooltipProvider>,
    )

    fireEvent.mouseEnter(screen.getByRole('button', { name: 'Hover' }))

    expect(await screen.findByText('Konten hover')).toBeInTheDocument()
  })
})
