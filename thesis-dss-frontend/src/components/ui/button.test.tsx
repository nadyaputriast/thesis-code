import { describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen } from '@testing-library/react'
import { Button } from '@/components/ui/button'

describe('Button', () => {
  it('renders a native button and forwards click events', () => {
    const onClick = vi.fn()
    render(<Button onClick={onClick}>Simpan</Button>)

    const button = screen.getByRole('button', { name: 'Simpan' })
    expect(button).toHaveAttribute('data-slot', 'button')
    fireEvent.click(button)
    expect(onClick).toHaveBeenCalledTimes(1)
  })

  it('applies the requested variant, size and custom classes', () => {
    render(
      <Button className="custom-class" size="lg" variant="destructive">
        Hapus
      </Button>,
    )

    const button = screen.getByRole('button', { name: 'Hapus' })
    expect(button.className).toContain('custom-class')
    expect(button.className).toContain('text-destructive')
    expect(button.className).toContain('h-10')
  })

  it('honours the disabled attribute', () => {
    const onClick = vi.fn()
    render(
      <Button disabled onClick={onClick}>
        Tidak tersedia
      </Button>,
    )

    const button = screen.getByRole('button', { name: 'Tidak tersedia' })
    expect(button).toBeDisabled()
    fireEvent.click(button)
    expect(onClick).not.toHaveBeenCalled()
  })
})
