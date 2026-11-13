import { describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuPortal,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuShortcut,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'

describe('DropdownMenu', () => {
  it('opens from the trigger and runs an item action', async () => {
    const onSelect = vi.fn()
    render(
      <DropdownMenu>
        <DropdownMenuTrigger>Buka menu</DropdownMenuTrigger>
        <DropdownMenuContent>
          <DropdownMenuGroup>
            <DropdownMenuLabel>Akun</DropdownMenuLabel>
            <DropdownMenuItem onClick={onSelect}>
              Profil <DropdownMenuShortcut>⌘P</DropdownMenuShortcut>
            </DropdownMenuItem>
          </DropdownMenuGroup>
          <DropdownMenuSeparator />
          <DropdownMenuItem variant="destructive">Keluar</DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>,
    )

    fireEvent.click(screen.getByRole('button', { name: 'Buka menu' }))

    const item = await screen.findByRole('menuitem', { name: /Profil/ })
    expect(screen.getByText('Akun')).toBeInTheDocument()
    expect(screen.getByText('⌘P')).toBeInTheDocument()
    fireEvent.click(item)
    expect(onSelect).toHaveBeenCalledTimes(1)
  })

  it('supports checkbox and radio items', async () => {
    const user = userEvent.setup()
    const onCheckedChange = vi.fn()
    const onValueChange = vi.fn()

    render(
      <DropdownMenu defaultOpen>
        <DropdownMenuTrigger>Menu</DropdownMenuTrigger>
        <DropdownMenuContent>
          <DropdownMenuCheckboxItem defaultChecked onCheckedChange={onCheckedChange}>
            Tampilkan grafik
          </DropdownMenuCheckboxItem>
          <DropdownMenuRadioGroup defaultValue="a" onValueChange={onValueChange}>
            <DropdownMenuRadioItem value="a">Opsi A</DropdownMenuRadioItem>
            <DropdownMenuRadioItem value="b">Opsi B</DropdownMenuRadioItem>
          </DropdownMenuRadioGroup>
        </DropdownMenuContent>
      </DropdownMenu>,
    )

    await user.click(await screen.findByRole('menuitemcheckbox', { name: 'Tampilkan grafik' }))
    expect(onCheckedChange).toHaveBeenCalledWith(false, expect.anything())

    await user.click(screen.getByRole('menuitemradio', { name: 'Opsi B' }))
    expect(onValueChange).toHaveBeenCalledWith('b', expect.anything())
  })

  it('renders a submenu trigger and content', async () => {
    render(
      <DropdownMenu defaultOpen>
        <DropdownMenuTrigger>Menu</DropdownMenuTrigger>
        <DropdownMenuContent>
          <DropdownMenuSub>
            <DropdownMenuSubTrigger>Bagikan</DropdownMenuSubTrigger>
            <DropdownMenuSubContent>
              <DropdownMenuItem>Salin tautan</DropdownMenuItem>
            </DropdownMenuSubContent>
          </DropdownMenuSub>
        </DropdownMenuContent>
      </DropdownMenu>,
    )

    expect(await screen.findByText('Bagikan')).toBeInTheDocument()
    expect(screen.queryByText('Salin tautan')).not.toBeInTheDocument()
  })

  it('renders menu content through the portal wrapper', async () => {
    render(
      <DropdownMenu defaultOpen>
        <DropdownMenuTrigger>Menu</DropdownMenuTrigger>
        <DropdownMenuPortal>
          <DropdownMenuContent>
            <DropdownMenuItem>Item portal</DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenuPortal>
      </DropdownMenu>,
    )

    expect(await screen.findByRole('menuitem', { name: 'Item portal' })).toBeInTheDocument()
  })
})
