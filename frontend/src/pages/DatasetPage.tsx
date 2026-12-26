import { useEffect, useState } from 'react'
import { CircleCheck, CircleAlert } from 'lucide-react'

import { getDataset } from '../services/dataset'
import ClassExplorer from '../components/dataset/ClassExplorer'
import ClassDistribution from '../components/dataset/ClassDistribution'

type Dataset = Awaited<ReturnType<typeof getDataset>>

function number(value: number) {
  return value.toLocaleString('en-US')
}

function Detail({
  label,
  value,
}: {
  label: string
  value: string | number
}) {
  return (
    <div className="flex items-center justify-between gap-4 py-3">
      <span className="text-[13px] text-secondary">
        {label}
      </span>

      <span className="text-right font-mono text-[12px] font-medium">
        {typeof value === 'number' ? number(value) : value}
      </span>
    </div>
  )
}

export default function DatasetPage() {
  const [data, setData] = useState<Dataset | null>(null)
  const [error, setError] = useState(false)
  const [retry, setRetry] = useState(0)

  useEffect(() => {
    const controller = new AbortController()

    getDataset(controller.signal)
      .then(result => {
        if (!controller.signal.aborted) setData(result)
      })
      .catch(() => {
        if (!controller.signal.aborted) setError(true)
      })

    return () => controller.abort()
  }, [retry])

  if (error) {
    return (
      <div className="p-10 text-center">
        <p className="text-danger">
          Unable to load dataset reports.
        </p>

        <button
          className="mt-4 text-primary"
          onClick={() => {
            setError(false)
            setRetry(value => value + 1)
          }}
        >
          Try again
        </button>
      </div>
    )
  }

  if (!data) {
    return (
      <p className="p-10 text-muted">
        Loading dataset reports...
      </p>
    )
  }

  const { distribution, report } = data
  const { summary, classes } = distribution
  const {
    statistics,
    cleaning,
    validation,
    quality,
    duplicates,
    splits,
  } = report

  const metrics = [
    ['Original images', number(summary.original_images)],
    ['Clean images', number(summary.clean_images)],
    ['Scene categories', number(summary.total_classes)],
    ['Data retained', `${cleaning.retention_percentage.toFixed(2)}%`],
  ]

  const partitions = [
    {
      label: 'Training',
      count: summary.training_images,
      color: '#17634D',
    },
    {
      label: 'Validation',
      count: summary.validation_images,
      color: '#88B7A7',
    },
    {
      label: 'Held-out test',
      count: summary.testing_images,
      color: '#526779',
    },
  ]

  const passed = validation.validation_passed

  return (
    <div className="mx-auto max-w-[1500px] space-y-6 px-5 py-8 sm:px-8">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-heading font-semibold tracking-tight">
            Dataset explorer
          </h1>

          <p className="mt-2 text-secondary">
            {statistics.dataset} · Scene classification ·{' '}
            {statistics.dataset_size_gib.toFixed(2)} GiB
          </p>
        </div>

        <div
          className={`flex items-center gap-2 rounded-full px-3 py-1.5 text-xs font-medium ${
            passed
              ? 'bg-primary-soft text-primary'
              : 'bg-red-50 text-danger'
          }`}
        >
          {passed
            ? <CircleCheck size={15} />
            : <CircleAlert size={15} />}

          {validation.passed_checks} of {validation.total_checks} checks passed
        </div>
      </div>

      <section className="grid grid-cols-1 overflow-hidden rounded-xl border border-line bg-white sm:grid-cols-2 xl:grid-cols-4">
        {metrics.map(([label, value]) => (
          <div
            key={label}
            className="border-b border-line p-6 last:border-0 sm:border-r xl:border-b-0"
          >
            <p className="text-[13px] text-secondary">
              {label}
            </p>

            <p className="mt-3 text-[27px] font-semibold tracking-tight">
              {value}
            </p>
          </div>
        ))}
      </section>

      <div className="grid gap-6 xl:grid-cols-2">
        <section className="rounded-xl border border-line bg-white p-6">
          <h2 className="text-[17px] font-semibold">
            Dataset split
          </h2>

          <p className="mt-1 text-[13px] text-muted">
            Stratified random sampling across all {summary.total_classes} categories.
          </p>

          <div className="mb-6 mt-8 flex h-8 overflow-hidden rounded-md">
            {partitions.map(item => (
              <div
                key={item.label}
                title={`${item.label} · ${number(item.count)} images`}
                style={{
                  width: `${item.count / summary.clean_images * 100}%`,
                  backgroundColor: item.color,
                }}
                className="transition-opacity hover:opacity-80"
              />
            ))}
          </div>

          <div className="divide-y divide-line">
            {partitions.map(item => (
              <div
                key={item.label}
                className="flex items-center justify-between py-4"
              >
                <div className="flex items-center gap-3">
                  <span
                    className="h-3 w-3 rounded-sm"
                    style={{ backgroundColor: item.color }}
                  />

                  <span className="text-[13px]">
                    {item.label}
                  </span>
                </div>

                <div className="flex items-center gap-4 font-mono text-[12px]">
                  <span>{number(item.count)}</span>

                  <span className="w-16 text-right text-muted">
                    {(item.count / summary.clean_images * 100).toFixed(2)}%
                  </span>
                </div>
              </div>
            ))}
          </div>

          <p className="mt-4 text-xs text-muted">
            Random seed {splits.random_seed}. The held-out partition
            is reserved for final evaluation.
          </p>
        </section>

        <section className="rounded-xl border border-line bg-white p-6">
          <h2 className="text-[17px] font-semibold">
            Data cleaning
          </h2>

          <p className="mt-1 text-[13px] text-muted">
            Duplicate detection and conflicting label handling.
          </p>

          <div className="mt-4 divide-y divide-line">
            <Detail
              label="Original images"
              value={summary.original_images}
            />

            <Detail
              label="Redundant copies removed"
              value={cleaning.redundant_duplicates_removed}
            />

            <Detail
              label="Conflicting images quarantined"
              value={cleaning.conflicting_samples_quarantined}
            />

            <Detail
              label="Total excluded"
              value={summary.removed_images}
            />

            <Detail
              label="Final usable images"
              value={summary.clean_images}
            />
          </div>

          <div className="mt-4 rounded-lg bg-primary-soft px-4 py-3 text-[13px] text-primary">
            {cleaning.retention_percentage.toFixed(2)}% of the
            original dataset was retained.
          </div>
        </section>
      </div>

      <ClassDistribution classes={classes} />

      <div className="grid gap-6 xl:grid-cols-2">
        <section className="rounded-xl border border-line bg-white p-6">
          <h2 className="text-[17px] font-semibold">
            Embedding quality
          </h2>

          <p className="mb-4 mt-1 text-[13px] text-muted">
            Feature extraction and numerical integrity.
          </p>

          <div className="divide-y divide-line">
            <Detail
              label="Embedding dimensions"
              value={quality.embedding_dimensions}
            />
            <Detail label="Precision" value={quality.precision} />
            <Detail
              label="Embedding storage"
              value={`${quality.embedding_storage_gib.toFixed(2)} GiB`}
            />
            <Detail label="NaN values" value={quality.nan_values} />
            <Detail
              label="Infinite values"
              value={quality.infinite_values}
            />
            <Detail
              label="Invalid normalizations"
              value={validation.invalid_norms}
            />
            <Detail
              label="Invalid labels"
              value={quality.invalid_labels}
            />
            <Detail
              label="Invalid hashes"
              value={quality.invalid_hashes}
            />
          </div>
        </section>

        <section className="rounded-xl border border-line bg-white p-6">
          <h2 className="text-[17px] font-semibold">
            Dataset integrity
          </h2>

          <p className="mb-4 mt-1 text-[13px] text-muted">
            Duplicate audit and split verification.
          </p>

          <div className="divide-y divide-line">
            <Detail
              label="Files processed"
              value={`${statistics.completed_files} / ${statistics.total_files}`}
            />

            <Detail
              label="Duplicate groups"
              value={duplicates.duplicate_groups}
            />

            <Detail
              label="Conflicting label groups"
              value={duplicates.conflicting_label_groups}
            />

            <Detail
              label="Overlapping sample indices"
              value={splits.index_overlap}
            />

            <Detail
              label="Exact hash overlap"
              value={splits.exact_hash_overlap}
            />

            <Detail
              label="Missing samples"
              value={splits.missing_samples}
            />

            <Detail
              label="Exact duplicate leakage"
              value={
                validation.exact_duplicate_leakage
                  ? 'Detected'
                  : 'None detected'
              }
            />

            <Detail
              label="Failed validation checks"
              value={validation.failed_checks}
            />
          </div>
        </section>
      </div>

      <ClassExplorer classes={classes} />

      <div className="rounded-xl border border-line bg-sidebar p-5">
        <h3 className="font-medium">Dataset methodology</h3>

        <p className="mt-2 text-[13px] leading-6 text-secondary">
          VISORA uses the Places365 training images. Exact duplicates
          were identified using image hashes. Redundant copies were
          removed and images with conflicting labels were quarantined
          before creating stratified training, validation and test
          partitions. These partitions were created specifically for
          VISORA and differ from the official Places365 evaluation split.
        </p>
      </div>
    </div>
  )
}
