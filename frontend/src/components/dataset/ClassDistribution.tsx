import { useState } from 'react'
import type { DatasetClass } from '../../services/dataset'

interface Props {
  classes: DatasetClass[]
}

type Mode = 'smallest' | 'largest' | 'removed'

export default function ClassDistribution({ classes }: Props) {
  const [mode, setMode] = useState<Mode>('smallest')

  const selected = [...classes]
    .sort((a, b) => {
      if (mode === 'removed') {
        return b.removed_count - a.removed_count
      }

      return mode === 'smallest'
        ? a.clean_count - b.clean_count
        : b.clean_count - a.clean_count
    })
    .slice(0, 10)

  const maximum = Math.max(
    1,
    ...classes.map(item =>
      mode === 'removed'
        ? item.removed_count
        : item.clean_count
    )
  )

  return (
    <section className="rounded-xl border border-line bg-white p-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-[17px] font-semibold">
            Class distribution
          </h2>

          <p className="mt-1 text-[13px] text-muted">
            {mode === 'removed'
              ? 'Categories with the most images excluded during cleaning.'
              : 'Image counts after duplicate and conflict removal.'}
          </p>
        </div>

        <select
          aria-label="Class distribution view"
          value={mode}
          onChange={event => setMode(event.target.value as Mode)}
          className="rounded-lg border border-line bg-white px-3 py-2 text-[13px]"
        >
          <option value="smallest">Smallest categories</option>
          <option value="largest">Largest categories</option>
          <option value="removed">Most images removed</option>
        </select>
      </div>

      <div className="mt-7 space-y-4">
        {selected.map(item => {
          const value = mode === 'removed'
            ? item.removed_count
            : item.clean_count

          return (
            <div
              key={item.class_id}
              className="grid grid-cols-[minmax(100px,200px)_1fr_65px] items-center gap-4"
            >
              <span
                title={item.class_name}
                className="truncate text-[13px] capitalize text-secondary"
              >
                {item.class_name.replaceAll('_', ' ')}
              </span>

              <div className="h-3 overflow-hidden rounded-sm bg-sidebar">
                <div
                  className={`h-full rounded-sm transition-all duration-300 ${
                    mode === 'removed'
                      ? 'bg-[#B18B51]'
                      : 'bg-primary'
                  }`}
                  style={{
                    width: `${(value / maximum) * 100}%`,
                  }}
                />
              </div>

              <span className="text-right font-mono text-[12px]">
                {value.toLocaleString('en-US')}
              </span>
            </div>
          )
        })}
      </div>

      <p className="mt-6 text-xs text-muted">
        Bars start at zero and use the largest count across all
        categories for the selected measure.
      </p>
    </section>
  )
}
