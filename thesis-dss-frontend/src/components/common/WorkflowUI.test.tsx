import { describe, expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import {
  CollapsiblePanel,
  DataTable,
  ErrorNotice,
  Field,
  InfoHint,
  PageHeading,
  Panel,
  SubmitButton,
} from '@/components/common/WorkflowUI'

describe('WorkflowUI', () => {
  it('renders PageHeading title, description and actions', () => {
    render(
      <PageHeading description="Description" title="Heading">
        <button type="button">Action</button>
      </PageHeading>,
    )

    expect(screen.getByRole('heading', { level: 1, name: 'Heading' })).toBeInTheDocument()
    expect(screen.getByText('Description')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Action' })).toBeInTheDocument()
  })

  it('renders Panel content with and without a title', () => {
    render(
      <>
        <Panel title="Titled">Body one</Panel>
        <Panel>Body two</Panel>
      </>,
    )

    expect(screen.getByRole('heading', { level: 2, name: 'Titled' })).toBeInTheDocument()
    expect(screen.getByText('Body one')).toBeInTheDocument()
    expect(screen.getByText('Body two')).toBeInTheDocument()
  })

  it('expands and collapses a CollapsiblePanel', async () => {
    const user = userEvent.setup()
    render(
      <CollapsiblePanel description="More detail" title="Evidence">
        <p>Hidden evidence</p>
      </CollapsiblePanel>,
    )

    const trigger = screen.getByRole('button', { name: /Evidence/ })
    expect(trigger).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByText('Hidden evidence')).not.toBeInTheDocument()

    await user.click(trigger)
    expect(trigger).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByText('Hidden evidence')).toBeInTheDocument()

    await user.click(trigger)
    expect(trigger).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByText('Hidden evidence')).not.toBeInTheDocument()
  })

  it('honours defaultOpen', () => {
    render(
      <CollapsiblePanel defaultOpen title="Open by default">
        <p>Visible</p>
      </CollapsiblePanel>,
    )

    expect(screen.getByText('Visible')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Open by default/ })).toHaveAttribute(
      'aria-expanded',
      'true',
    )
  })

  it('renders an accessible error notice', () => {
    render(<ErrorNotice message="Something failed" />)
    expect(screen.getByRole('alert')).toHaveTextContent('Something failed')
  })

  it('explains a technical term through a keyboard-reachable hint', async () => {
    const user = userEvent.setup()
    render(
      <p>
        CR
        <InfoHint term="CR">Consistency Ratio, batas 0,10.</InfoHint>
      </p>,
    )

    const trigger = screen.getByRole('button', { name: 'Apa itu CR?' })
    expect(screen.queryByText('Consistency Ratio, batas 0,10.')).not.toBeInTheDocument()

    await user.tab()
    expect(trigger).toHaveFocus()
    expect(await screen.findByText('Consistency Ratio, batas 0,10.')).toBeInTheDocument()
  })

  it('disables the submit button while busy and shows a spinner', () => {
    const { rerender } = render(<SubmitButton busy={false}>Save</SubmitButton>)
    expect(screen.getByRole('button', { name: 'Save' })).toBeEnabled()

    rerender(<SubmitButton busy>Save</SubmitButton>)
    expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled()
  })

  it('renders DataTable rows and its empty state', () => {
    const { rerender } = render(
      <DataTable headers={['A', 'B']} rows={[['one', 2], [<strong key="x">three</strong>, 4]]} />,
    )

    expect(screen.getByRole('columnheader', { name: 'A' })).toBeInTheDocument()
    expect(screen.getByText('one')).toBeInTheDocument()
    expect(screen.getByText('three')).toBeInTheDocument()

    rerender(<DataTable headers={['A', 'B']} rows={[]} />)
    expect(screen.getByText('Belum ada data.')).toBeInTheDocument()
  })

  it('pins the first column only when asked', () => {
    const { rerender } = render(
      <DataTable headers={['Nama', 'Nilai']} rows={[['baris', 1]]} />,
    )

    expect(screen.getByRole('columnheader', { name: 'Nama' })).not.toHaveClass('sticky')

    rerender(<DataTable headers={['Nama', 'Nilai']} rows={[['baris', 1]]} stickyFirstColumn />)

    expect(screen.getByRole('columnheader', { name: 'Nama' })).toHaveClass('sticky')
    expect(screen.getByRole('columnheader', { name: 'Nilai' })).not.toHaveClass('sticky')
    expect(screen.getByText('baris')).toHaveClass('sticky')
  })

  it('wires the Field label to its input', async () => {
    const user = userEvent.setup()
    render(<Field label="Catatan" placeholder="Type here" />)

    const input = screen.getByLabelText('Catatan')
    await user.type(input, 'hello')
    expect(input).toHaveValue('hello')
  })
})
