import { useEffect, useState } from 'react'
import { LoaderCircle } from 'lucide-react'

import {
  getModels,
  getExperiment,
  modelName,
  percentage,
} from '../services/research'

import type {
  ModelResult,
  Experiment,
} from '../services/research'

import { getErrorMessage } from '../services/api'

import TrainingChart from '../components/charts/TrainingChart'

export default function ExperimentsPage() {
  const [models, setModels] = useState<ModelResult[]>([])
  const [selected, setSelected] = useState('')
  const [experiment, setExperiment] = useState<Experiment | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true

    getModels()
      .then(data => {
        if (!active) return

        setModels(data.models)

        const initial =
          data.models.find(model => model.is_active) ??
          data.models[0]

        if (initial) {
          setSelected(initial.id)
        } else {
          setError('No training experiments available.')
        }
      })
      .catch(err => {
        if (active) setError(getErrorMessage(err))
      })

    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    if (!selected) return

    let active = true

    getExperiment(selected)
      .then(data => {
        if (!active) return
        setExperiment(data)
        setError('')
      })
      .catch(err => {
        if (active) setError(getErrorMessage(err))
      })

    return () => {
      active = false
    }
  }, [selected])

  const history = experiment?.training_history ?? []

  const accuracy = history.map(item => ({
    epoch: item.epoch,
    training: item.train.accuracy * 100,
    validation: item.validation.accuracy * 100,
  }))

  const loss = history.map(item => ({
    epoch: item.epoch,
    training: item.train.loss,
    validation: item.validation.loss,
  }))

  const f1 = history.map(item => ({
    epoch: item.epoch,
    training: item.train.macro_f1 * 100,
    validation: item.validation.macro_f1 * 100,
  }))

  const learningRate = history
    .filter(item => typeof item.lr === 'number')
    .map(item => ({
      epoch: item.epoch,
      training: Number(item.lr),
    }))

  return (
    <section className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-heading font-semibold tracking-tight">
            Training experiments
          </h1>

          <p className="mt-2 text-sm text-secondary">
            Explore learning curves and training configurations.
          </p>
        </div>

        <select
          aria-label="Select classifier"
          value={selected}
          onChange={event => {
            setError('')
            setSelected(event.target.value)
          }}
          className="h-11 rounded-lg border border-line bg-white px-4 text-sm font-medium outline-none focus:border-primary"
        >
          {models.map(model => (
            <option key={model.id} value={model.id}>
              {model.version === '3.0.0' ? 'Fusion MLP' : modelName(model.architecture)}
            </option>
          ))}
        </select>
      </div>

      {error && (
        <p className="rounded-xl border border-line bg-white p-6 text-danger">
          {error}
        </p>
      )}

      {!error && (!experiment || experiment.id !== selected) && (
        <div className="flex justify-center py-24">
          <LoaderCircle className="animate-spin text-primary" />
        </div>
      )}

      {experiment && experiment.id === selected && (
        <>
          <section className="rounded-xl border border-line bg-white">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-6 py-4">
              <h2 className="font-semibold">
                {experiment.version === '3.0.0' ? 'Fusion MLP' : modelName(experiment.architecture)}
              </h2>

              <span className="font-mono text-xs text-muted">
                {experiment.dataset} · v{experiment.version}
              </span>
            </div>

            <div className="grid grid-cols-2 xl:grid-cols-4 xl:divide-x xl:divide-line">
              {[
                ['Completed epochs', experiment.epochs],
                ['Best epoch', experiment.best_epoch],
                [
                  'Validation accuracy',
                  percentage(experiment.validation_metrics.accuracy),
                ],
                [
                  'Training duration',
                  `${(experiment.training_seconds / 60).toFixed(2)} min`,
                ],
              ].map(([label, value]) => (
                <div key={String(label)} className="p-6">
                  <p className="text-[13px] text-secondary">
                    {label}
                  </p>

                  <p className="mt-3 text-[27px] font-semibold tracking-tight tabular-nums">
                    {value}
                  </p>
                </div>
              ))}
            </div>
          </section>

          <div className="grid gap-6 xl:grid-cols-2">
            <TrainingChart
              title="Accuracy"
              description="Training and validation Top-1 accuracy."
              data={accuracy}
              bestEpoch={experiment.best_epoch}
              percentage
            />

            <TrainingChart
              title="Loss"
              description="Training and validation loss across epochs."
              data={loss}
              bestEpoch={experiment.best_epoch}
            />

            <TrainingChart
              title="Macro F1"
              description="Performance with equal weighting across classes."
              data={f1}
              bestEpoch={experiment.best_epoch}
              percentage
            />

            {learningRate.length > 0 && (
              <TrainingChart
                title="Learning rate"
                description="Learning rates recorded during extended training."
                data={learningRate}
                bestEpoch={experiment.best_epoch}
                single
              />
            )}
          </div>

          <section className="overflow-hidden rounded-xl border border-line bg-white">
            <div className="border-b border-line px-6 py-5">
              <h2 className="text-[17px] font-semibold">
                Hyperparameters
              </h2>

              <p className="mt-1 text-[13px] text-muted">
                Original model configuration before extended training.
              </p>
            </div>

            <div className="grid gap-x-10 px-6 py-3 md:grid-cols-2">
              {Object.entries(experiment.hyperparameters).map(
                ([key, value]) => (
                  <div
                    key={key}
                    className="flex items-center justify-between gap-4 border-b border-line py-4 text-[13px]"
                  >
                    <span className="capitalize text-secondary">
                      {key === 'epochs'
                        ? 'Initial epoch limit'
                        : key.replaceAll('_', ' ')}
                    </span>

                    <span className="font-mono text-xs font-medium">
                      {Array.isArray(value)
                        ? value.join(' → ')
                        : String(value)}
                    </span>
                  </div>
                ),
              )}
            </div>
          </section>

          <section className="overflow-hidden rounded-xl border border-line bg-white">
            <div className="border-b border-line px-6 py-5">
              <h2 className="text-[17px] font-semibold">
                Epoch history
              </h2>

              <p className="mt-1 text-[13px] text-muted">
                The selected checkpoint is highlighted in green.
              </p>
            </div>

            <div className="max-h-96 overflow-auto">
              <table className="w-full whitespace-nowrap text-left text-xs">
                <thead className="sticky top-0 bg-sidebar text-secondary">
                  <tr>
                    {[
                      'Epoch',
                      'Train accuracy',
                      'Val accuracy',
                      'Train loss',
                      'Val loss',
                      'Val macro F1',
                      'Duration',
                    ].map(label => (
                      <th key={label} className="px-5 py-4 font-medium">
                        {label}
                      </th>
                    ))}
                  </tr>
                </thead>

                <tbody>
                  {history.map(item => (
                    <tr
                      key={item.epoch}
                      className={`border-t border-line font-mono ${
                        item.epoch === experiment.best_epoch
                          ? 'bg-primary-soft text-primary'
                          : 'hover:bg-canvas'
                      }`}
                    >
                      <td className="px-5 py-3.5">
                        {item.epoch}
                        {item.epoch === experiment.best_epoch && ' ★'}
                      </td>

                      <td className="px-5 py-3.5">
                        {percentage(item.train.accuracy)}
                      </td>

                      <td className="px-5 py-3.5">
                        {percentage(item.validation.accuracy)}
                      </td>

                      <td className="px-5 py-3.5">
                        {item.train.loss.toFixed(4)}
                      </td>

                      <td className="px-5 py-3.5">
                        {item.validation.loss.toFixed(4)}
                      </td>

                      <td className="px-5 py-3.5">
                        {item.validation.macro_f1.toFixed(4)}
                      </td>

                      <td className="px-5 py-3.5">
                        {item.seconds.toFixed(2)}s
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </section>
  )
}
