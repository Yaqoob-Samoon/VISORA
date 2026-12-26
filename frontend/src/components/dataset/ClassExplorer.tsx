import { useState } from 'react'
import {
  Search,
  ChevronLeft,
  ChevronRight,
  ArrowUpDown,
} from 'lucide-react'

import type { DatasetClass } from '../../services/dataset'

interface Props {
  classes: DatasetClass[]
}

const columns = [
  ['class_name', 'Category'],
  ['original_count', 'Original'],
  ['clean_count', 'Clean'],
  ['training_count', 'Training'],
  ['validation_count', 'Validation'],
  ['testing_count', 'Testing'],
  ['removed_count', 'Removed'],
  ['retention_percentage', 'Retained'],
] as const

type SortKey = typeof columns[number][0]

const PAGE_SIZE = 12

export default function ClassExplorer({ classes }: Props) {
  const [query, setQuery] = useState('')
  const [page, setPage] = useState(1)
  const [sort, setSort] = useState<SortKey>('class_name')
  const [ascending, setAscending] = useState(true)

  const filtered = classes
    .filter(item =>
      item.class_name.toLowerCase()
        .includes(query.trim().toLowerCase())
    )
    .sort((a, b) => {
      const left = a[sort]
      const right = b[sort]

      const result =
        typeof left === 'string'
          ? left.localeCompare(String(right))
          : Number(left) - Number(right)

      return ascending ? result : -result
    })

  const pages = Math.max(
    1,
    Math.ceil(filtered.length / PAGE_SIZE)
  )

  const currentPage = Math.min(page, pages)
  const start = (currentPage - 1) * PAGE_SIZE
  const visible = filtered.slice(start, start + PAGE_SIZE)

  function changeSort(key: SortKey) {
    setAscending(sort === key ? !ascending : key === 'class_name')
    setSort(key)
    setPage(1)
  }

  return (
    <section className="overflow-hidden rounded-xl border border-line bg-white">
      <div className="flex flex-wrap items-center justify-between gap-4 p-6">
        <div>
          <h2 className="text-[17px] font-semibold">
            Scene categories
          </h2>

          <p className="mt-1 text-[13px] text-muted">
            Explore image counts across all {classes.length} categories.
          </p>
        </div>

        <div className="relative w-full sm:w-64">
          <Search
            size={16}
            className="absolute left-3 top-3 text-muted"
          />

          <input
            type="search"
            aria-label="Search categories"
            value={query}
            onChange={event => {
              setQuery(event.target.value)
              setPage(1)
            }}
            placeholder="Search categories..."
            className="h-10 w-full rounded-lg border border-line bg-canvas pl-9 pr-3 text-[13px]"
          />
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full min-w-[900px] text-[13px]">
          <thead className="border-y border-line bg-sidebar">
            <tr>
              {columns.map(([key, label]) => (
                <th
                  key={key}
                  aria-sort={
                    sort === key
                      ? ascending ? 'ascending' : 'descending'
                      : 'none'
                  }
                  className={`px-5 py-3 font-medium ${
                    key === 'class_name' ? 'text-left' : 'text-right'
                  }`}
                >
                  <button
                    onClick={() => changeSort(key)}
                    className={`inline-flex items-center gap-1 ${
                      sort === key
                        ? 'text-primary'
                        : 'text-secondary'
                    }`}
                  >
                    {label}
                    <ArrowUpDown size={12} />
                  </button>
                </th>
              ))}
            </tr>
          </thead>

          <tbody>
            {visible.map(item => (
              <tr
                key={item.class_id}
                className="border-b border-line last:border-0 hover:bg-canvas"
              >
                <td className="px-5 py-4 font-medium capitalize">
                  {item.class_name.replaceAll('_', ' ')}
                </td>

                {[
                  item.original_count,
                  item.clean_count,
                  item.training_count,
                  item.validation_count,
                  item.testing_count,
                  item.removed_count,
                ].map((value, index) => (
                  <td
                    key={index}
                    className="px-5 py-4 text-right font-mono text-[12px]"
                  >
                    {value.toLocaleString('en-US')}
                  </td>
                ))}

                <td className="px-5 py-4 text-right font-mono text-[12px] text-primary">
                  {item.retention_percentage.toFixed(2)}%
                </td>
              </tr>
            ))}

            {!visible.length && (
              <tr>
                <td
                  colSpan={8}
                  className="p-12 text-center text-muted"
                >
                  No categories match your search.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-line px-5 py-4">
        <p className="text-[13px] text-muted">
          {filtered.length ? start + 1 : 0}–
          {Math.min(start + PAGE_SIZE, filtered.length)}
          {' '}of {filtered.length} categories
        </p>

        <div className="flex items-center gap-4">
          <button
            aria-label="Previous page"
            disabled={currentPage === 1}
            onClick={() => setPage(currentPage - 1)}
            className="rounded-lg border border-line p-2 hover:bg-sidebar disabled:opacity-30"
          >
            <ChevronLeft size={16} />
          </button>

          <span className="text-[13px]">
            {currentPage} / {pages}
          </span>

          <button
            aria-label="Next page"
            disabled={currentPage === pages}
            onClick={() => setPage(currentPage + 1)}
            className="rounded-lg border border-line p-2 hover:bg-sidebar disabled:opacity-30"
          >
            <ChevronRight size={16} />
          </button>
        </div>
      </div>
    </section>
  )
}
