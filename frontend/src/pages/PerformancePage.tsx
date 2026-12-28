import ClassMetrics from "./ClassMetrics"
import { useEffect, useState } from 'react'
import { LoaderCircle, Info } from 'lucide-react'

import {
  getModels,
  modelName,
  percentage,
} from '../services/research'

import type { ResearchModels } from '../services/research'

import { getErrorMessage } from '../services/api'
import ModelComparison from './ValidationComparison'

export default function PerformancePage() {
  const [data, setData] = useState<ResearchModels | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true

    getModels()
      .then(result => {
        if (active) setData(result)
      })
      .catch(err => {
        if (active) setError(getErrorMessage(err))
      })

    return () => {
      active = false
    }
  }, [])

  if (error) {
    return <p className="text-danger">{error}</p>
  }

  if (!data) {
    return (
      <div className="flex justify-center py-24">
        <LoaderCircle className="animate-spin text-primary" />
      </div>
    )
  }

  const active = data.models.find(model => model.is_active)

  if (!active) {
    return <p>No active classifier found.</p>
  }

  const metrics = active.validation_metrics
  const testOrder = ['accuracy', 'top3', 'top5', 'macro_f1']
  const heldOut = active.version === '3.0.0' && active.test_metrics
    ? Object.entries(active.test_metrics).filter(([key]) =>
        testOrder.includes(key))
        .sort(([a], [b]) => testOrder.indexOf(a) - testOrder.indexOf(b))
    : []

  const summary = [
    {
      label: 'Top-1 accuracy',
      value: percentage(metrics.accuracy),
      description: 'Correct first prediction',
    },
    {
      label: 'Top-5 accuracy',
      value: percentage(metrics.top5),
      description: 'Correct label among five predictions',
    },
    {
      label: 'Macro F1',
      value: metrics.macro_f1.toFixed(4),
      description: 'Equal weight for every class',
    },
    {
      label: 'Weighted F1',
      value: metrics.weighted_f1.toFixed(4),
      description: 'Weighted by class frequency',
    },
  ]

  return (
    <section className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-heading font-semibold tracking-tight">
            Model performance
          </h1>

          <p className="mt-2 text-sm text-secondary">
            Scene classification · {active.dataset} ·{' '}
            {active.validation_samples.toLocaleString()} validation images
          </p>
        </div>

        <span className="rounded-full bg-primary-soft px-3 py-1.5 text-xs font-medium text-primary">
          {heldOut.length ? 'Validation and test results' : 'Validation results'}
        </span>
      </div>

      {heldOut.length > 0 && (
        <section className="rounded-xl border border-line bg-white p-6">
          <h2 className="font-semibold">V3 Fusion · Held-out image test</h2>
          <p className="mt-2 text-sm text-secondary">
            Epoch {active.best_epoch} · custom Places365 split · {active.test_samples.toLocaleString()} images · 365 classes
          </p>
          <dl className="mt-4 grid grid-cols-2 gap-4 md:grid-cols-4">
            {heldOut.map(([key, value]) => (
              <div key={key}>
                <dt className="text-sm text-secondary">
                  {key === 'accuracy' ? 'Top-1' : key === 'macro_f1' ? 'Macro F1' : key === 'top3' ? 'Top-3' : 'Top-5'}
                </dt>
                <dd className="text-xl font-semibold text-primary">{percentage(Number(value))}</dd>
              </div>
            ))}
          </dl>
        </section>
      )}

      <div className="overflow-hidden rounded-xl border border-line bg-white">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-6 py-4">
          <div className="flex flex-wrap items-center gap-3">
            <h2 className="font-semibold">
              {active.version === '3.0.0' ? 'Fusion MLP' : modelName(active.architecture)}
            </h2>

            <span className="flex items-center gap-1.5 text-xs text-primary">
              <span className="h-1.5 w-1.5 rounded-full bg-primary" />
              Active model
            </span>
          </div>

          <span className="font-mono text-xs text-muted">
            v{active.version}
          </span>
        </div>

        <div className="grid grid-cols-1 divide-line sm:grid-cols-2 xl:grid-cols-4 xl:divide-x">
          {summary.map(item => (
            <div key={item.label} className="p-6">
              <p className="text-[13px] font-medium text-secondary">
                {item.label}
              </p>

              <p className="mt-3 text-[30px] font-semibold tracking-tight tabular-nums">
                {item.value}
              </p>

              <p className="mt-2 text-xs leading-5 text-muted">
                {item.description}
              </p>
            </div>
          ))}
        </div>
      </div>

      {active.version === "3.0.0" && <ClassMetrics />}

      <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_320px]">
        <ModelComparison models={data.models} />

        <section className="rounded-xl border border-line bg-white p-6">
          <h2 className="text-[17px] font-semibold tracking-tight">
            Training overview
          </h2>

          <div className="mt-6 space-y-5">
            {[
              ['Dataset', active.dataset],
              ['Training images', active.training_samples.toLocaleString()],
              ['Validation images', active.validation_samples.toLocaleString()],
              ['Held-out images', active.test_samples.toLocaleString()],
              ['Classifiers', data.total_models],
              ['Total epochs', data.total_epochs],
              [
                'Training time',
                `${(data.total_training_seconds / 60).toFixed(2)} min`,
              ],
              ['Best MLP epoch', active.best_epoch],
            ].map(([label, value]) => (
              <div
                key={String(label)}
                className="flex items-center justify-between gap-3 text-[13px]"
              >
                <span className="text-secondary">{label}</span>

                <span className="font-mono text-xs font-medium">
                  {value}
                </span>
              </div>
            ))}
          </div>

          <div className="mt-6 border-t border-line pt-5">
            <p className="text-xs text-muted">Feature extractor</p>

            <p className="mt-1.5 text-sm font-medium">
              {active.encoder}
            </p>
          </div>
        </section>
      </div>

      <section className="overflow-hidden rounded-xl border border-line bg-white">
        <div className="border-b border-line px-6 py-5">
          <h2 className="text-[17px] font-semibold tracking-tight">
            Classifier results
          </h2>

          <p className="mt-1 text-[13px] text-muted">
            Best validation checkpoint for each model.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full whitespace-nowrap text-left text-[13px]">
            <thead className="bg-canvas text-xs text-secondary">
              <tr>
                {[
                  'Model',
                  'Epochs',
                  'Best epoch',
                  'Top-1',
                  'Top-5',
                  'Macro F1',
                  'Weighted F1',
                  'Training time',
                ].map(title => (
                  <th key={title} className="px-5 py-4 font-medium">
                    {title}
                  </th>
                ))}
              </tr>
            </thead>

            <tbody>
              {data.models.map(model => (
                <tr
                  key={model.id}
                  className="border-t border-line hover:bg-canvas"
                >
                  <td className="px-5 py-5 font-medium">
                    <div className="flex items-center gap-2">
                      {model.version === '3.0.0' ? 'Fusion MLP' : modelName(model.architecture)}

                      {model.is_active && (
                        <span className="rounded bg-primary-soft px-2 py-1 text-[11px] text-primary">
                          Active
                        </span>
                      )}
                    </div>
                  </td>

                  <td className="px-5 py-5 font-mono text-xs">
                    {model.epochs}
                  </td>

                  <td className="px-5 py-5 font-mono text-xs">
                    {model.best_epoch}
                  </td>

                  <td className="px-5 py-5 font-mono text-xs">
                    {percentage(model.validation_metrics.accuracy)}
                  </td>

                  <td className="px-5 py-5 font-mono text-xs">
                    {percentage(model.validation_metrics.top5)}
                  </td>

                  <td className="px-5 py-5 font-mono text-xs">
                    {model.validation_metrics.macro_f1.toFixed(4)}
                  </td>

                  <td className="px-5 py-5 font-mono text-xs">
                    {model.validation_metrics.weighted_f1.toFixed(4)}
                  </td>

                  <td className="px-5 py-5 font-mono text-xs">
                    {(model.training_seconds / 60).toFixed(2)} min
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="flex items-start gap-3 rounded-xl border border-line bg-sidebar p-5">
        <Info size={18} className="mt-0.5 shrink-0 text-secondary" />

        <div>
          <h3 className="text-sm font-medium">
            Evaluation methodology
          </h3>

          <p className="mt-1.5 text-[13px] leading-6 text-secondary">
            Models were compared using validation macro F1.
            Training duration includes classifier training and excludes
            feature extraction. Classification metrics measure Places365
            image classification separately from video search relevance.
          </p>

          <p className="mt-2 text-[13px] font-medium text-primary">
            {active.test_metrics
              ? `Held-out Top-1 accuracy: ${percentage(
                  active.test_metrics.accuracy,
                )}`
              : 'No test metrics registered for the active classifier.'}
          </p>
        </div>
      </section>
    </section>
  )
}
