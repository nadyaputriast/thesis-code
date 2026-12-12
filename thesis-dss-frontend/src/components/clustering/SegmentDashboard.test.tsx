import { describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { SegmentDashboard } from '@/components/clustering/SegmentDashboard'
import type { FeatureSetDetail } from '@/lib/api'

function makeDetails(overrides: Partial<FeatureSetDetail> = {}): FeatureSetDetail {
  return {
    optimal_k: 3,
    silhouette_score: 0.42,
    silhouette_sampled: false,
    silhouette_sample_size: null,
    wcss: 120,
    centroids_raw: [
      [3, 9, 900],
      [40, 2, 120],
      [15, 5, 400],
    ],
    labels: [0, 0, 1, 2, 2, 2, 0, 1],
    cluster_sizes: [3, 2, 3],
    data_min: [0, 0, 0],
    data_max: [50, 12, 1200],
    k_range: { min: 2, max: 6 },
    elbow_curve: [
      { k: 2, wcss: 300 },
      { k: 3, wcss: 120 },
    ],
    preprocessing_trace: {
      log_method: 'log1p',
      skewness_threshold: 1,
      skewness_rule: 'abs(skew) > threshold',
      iqr_factor: 1.5,
      features: [],
    },
    feature_correlation: null,
    ...overrides,
  }
}

const LRFM_CENTROIDS = [
  [300, 3, 9, 900],
  [40, 40, 2, 120],
  [90, 15, 5, 400],
]

describe('SegmentDashboard', () => {
  it('explains when the response has no centroids', () => {
    render(<SegmentDashboard details={makeDetails({ centroids_raw: [] })} model="RFM" referenceDate={null} />)

    expect(screen.getByText(/Data centroid tidak ada/)).toBeInTheDocument()
  })

  it('renders headline metrics, reference date and segment sizes', () => {
    render(<SegmentDashboard details={makeDetails()} model="RFM" referenceDate="2024-12-31" />)

    expect(screen.getByRole('heading', { name: 'Ringkasan hasil segmentasi' })).toBeInTheDocument()
    const methodMetric = screen.getByText('Metode terpilih').parentElement as HTMLElement
    expect(within(methodMetric).getByText('RFM')).toBeInTheDocument()
    const totalMetric = screen.getByText('Total nasabah terklaster').parentElement as HTMLElement
    expect(within(totalMetric).getByText('8')).toBeInTheDocument()
    const kMetric = screen.getByText('Jumlah klaster terpilih').parentElement as HTMLElement
    expect(within(kMetric).getByText('3')).toBeInTheDocument()
    expect(screen.getByText(/Recency diukur dari 2024-12-31/)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Proporsi ukuran klaster' })).toBeInTheDocument()
    expect(screen.getAllByText('Cluster 1').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Cluster 3').length).toBeGreaterThan(0)
  })

  it('falls back to counting labels when cluster_sizes is missing or mismatched', () => {
    render(
      <SegmentDashboard
        details={makeDetails({ cluster_sizes: [99] })}
        model="RFM"
        referenceDate={null}
      />,
    )

    // Labels are [0,0,1,2,2,2,0,1]: sizes 3/2/3, not the invalid [99].
    const listItems = screen.getAllByRole('listitem')
    expect(within(listItems[0]).getByText(/3 pelanggan/)).toBeInTheDocument()
    expect(within(listItems[1]).getByText(/2 pelanggan/)).toBeInTheDocument()
    expect(within(listItems[2]).getByText(/3 pelanggan/)).toBeInTheDocument()
  })

  it('renders the heatmap with feature direction and formatted centroid values', () => {
    render(<SegmentDashboard details={makeDetails()} model="RFM" referenceDate={null} />)

    expect(
      screen.getByRole('heading', {
        name: 'Profil karakteristik tiap klaster (Rata-rata RFM)',
      }),
    ).toBeInTheDocument()
    expect(screen.getByText(/Cluster 1:/)).toBeInTheDocument()
    expect(screen.getByRole('columnheader', { name: /Recency/ })).toHaveTextContent(
      'semakin kecil semakin baik',
    )
    expect(screen.getByRole('columnheader', { name: /Frequency/ })).toHaveTextContent(
      'semakin besar semakin baik',
    )
    expect(screen.getByText('40')).toBeInTheDocument()
    expect(screen.getByText('900')).toBeInTheDocument()
  })

  it('renders the RFM 3D matrix, labels and legend', () => {
    render(<SegmentDashboard details={makeDetails()} model="RFM" referenceDate={null} />)

    const chart = screen.getByRole('img', { name: /Matriks segmen 3D RFM/ })
    expect(chart).toBeInTheDocument()
    expect(within(chart).getByText('Recency')).toBeInTheDocument()
    expect(within(chart).getByText('Frequency')).toBeInTheDocument()
    expect(within(chart).getByText('Monetary')).toBeInTheDocument()
    expect(within(chart).getByText('1')).toBeInTheDocument()
    expect(screen.getByText('Atur ulang tampilan')).toBeInTheDocument()
    expect(screen.queryByRole('combobox')).not.toBeInTheDocument()
  })

  it('encodes the fourth LRFM feature as colour and keeps axes unique', async () => {
    const user = userEvent.setup()
    render(
      <SegmentDashboard
        details={makeDetails({ centroids_raw: LRFM_CENTROIDS })}
        model="LRFM"
        referenceDate="2024-01-01"
      />,
    )

    const chart = screen.getByRole('img', { name: /dengan Length dikodekan sebagai warna/ })
    expect(chart).toBeInTheDocument()

    const selects = screen.getAllByRole('combobox')
    expect(selects).toHaveLength(3)
    expect(selects[0]).toHaveValue('1')
    expect(selects[1]).toHaveValue('2')
    expect(selects[2]).toHaveValue('3')

    await user.selectOptions(selects[0], '0')
    // Length is now on x; the previous x feature (Recency) takes over the colour.
    expect(screen.getByRole('img', { name: /dengan Recency dikodekan sebagai warna/ })).toBeInTheDocument()
    expect(selects[0]).toHaveValue('0')
    expect(screen.getAllByText(/Warna =/).length).toBeGreaterThan(0)
  })

  it('supports keyboard rotation and view reset without crashing', () => {
    render(<SegmentDashboard details={makeDetails()} model="RFM" referenceDate={null} />)

    const chart = screen.getByRole('img', { name: /Matriks segmen 3D RFM/ })
    for (const key of ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'Enter']) {
      fireEvent.keyDown(chart, { key })
    }
    fireEvent.click(screen.getByRole('button', { name: 'Atur ulang tampilan' }))

    expect(chart).toBeInTheDocument()
  })

  it('supports pointer rotation', () => {
    render(<SegmentDashboard details={makeDetails()} model="RFM" referenceDate={null} />)
    const chart = screen.getByRole('img', { name: /Matriks segmen 3D RFM/ })
    const release = vi.fn()
    Object.defineProperty(chart, 'hasPointerCapture', { configurable: true, value: vi.fn(() => true) })
    Object.defineProperty(chart, 'releasePointerCapture', { configurable: true, value: release })

    fireEvent.pointerDown(chart, { pointerId: 1, pointerType: 'mouse', button: 0, clientX: 10, clientY: 10 })
    fireEvent.pointerMove(chart, { pointerId: 1, pointerType: 'mouse', clientX: 60, clientY: 40 })
    fireEvent.pointerUp(chart, { pointerId: 1, pointerType: 'mouse', clientX: 60, clientY: 40 })

    expect(chart).toBeInTheDocument()
    expect(release).toHaveBeenCalledWith(1)
  })

  it('falls back to a safe axis range for non-finite centroid values', () => {
    render(
      <SegmentDashboard
        details={makeDetails({
          centroids_raw: [[Number.NaN, 5, 5, 5]],
          labels: [0, 0],
          cluster_sizes: [2],
        })}
        model="LRFM"
        referenceDate={null}
      />,
    )

    expect(screen.getByRole('img', { name: /Matriks segmen 3D LRFM/ })).toBeInTheDocument()
  })

  it('handles constant values and a single cluster', () => {
    render(
      <SegmentDashboard
        details={makeDetails({
          centroids_raw: [[5, 5, 5, 5]],
          labels: [0, 0],
          cluster_sizes: [2],
        })}
        model="LRFM"
        referenceDate={null}
      />,
    )

    expect(screen.getByRole('img', { name: /Matriks segmen 3D LRFM/ })).toBeInTheDocument()
    expect(screen.getByText(/konstan di semua segmen/)).toBeInTheDocument()
  })
})
