import { describe, expect, it } from 'vitest'
import { fireEvent, render, screen } from '@testing-library/react'
import {
  Avatar,
  AvatarBadge,
  AvatarFallback,
  AvatarGroup,
  AvatarGroupCount,
  AvatarImage,
} from '@/components/ui/avatar'

describe('Avatar', () => {
  it('renders a fallback when no image is available', () => {
    render(
      <Avatar>
        <AvatarFallback>NP</AvatarFallback>
      </Avatar>,
    )

    expect(screen.getByText('NP')).toHaveAttribute('data-slot', 'avatar-fallback')
    expect(screen.getByText('NP').closest('[data-slot="avatar"]')).toHaveAttribute(
      'data-size',
      'default',
    )
  })

  it('forwards the size and renders an image, badge and group count', async () => {
    render(
      <AvatarGroup>
        <Avatar size="lg">
          <AvatarImage
            alt="Foto profil"
            keepMounted
            src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
          />
          <AvatarFallback>NP</AvatarFallback>
          <AvatarBadge data-testid="badge" />
        </Avatar>
        <AvatarGroupCount>+3</AvatarGroupCount>
      </AvatarGroup>,
    )

    const image = document.querySelector('img[alt="Foto profil"]') as HTMLImageElement | null
    expect(image).not.toBeNull()
    fireEvent.load(image as HTMLImageElement)

    expect(await screen.findByRole('img', { name: 'Foto profil' })).toHaveAttribute(
      'data-slot',
      'avatar-image',
    )
    expect(screen.getByTestId('badge')).toHaveAttribute('data-slot', 'avatar-badge')
    expect(screen.getByText('+3')).toHaveAttribute('data-slot', 'avatar-group-count')
    expect(screen.getByText('+3').parentElement).toHaveAttribute('data-slot', 'avatar-group')
  })

  it('uses the small size data attribute', () => {
    render(
      <Avatar size="sm">
        <AvatarFallback>AB</AvatarFallback>
      </Avatar>,
    )

    expect(screen.getByText('AB').closest('[data-slot="avatar"]')).toHaveAttribute(
      'data-size',
      'sm',
    )
  })
})
