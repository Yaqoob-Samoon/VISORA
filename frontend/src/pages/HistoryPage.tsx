import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Search, ArrowUpRight } from 'lucide-react'

import { getHistory } from '../services/search'
import type { HistoryItem } from '../services/search'
import { getErrorMessage } from '../services/api'
import { formatDate } from '../utils/format'

export default function HistoryPage() {
  const [items, setItems] = useState<HistoryItem[] | null>(null)
  const [error, setError] = useState('')
  const navigate = useNavigate()

  useEffect(() => {
    let active = true

    getHistory()
      .then(data => {
        if (active) setItems(data)
      })
      .catch(err => {
        if (active) setError(getErrorMessage(err))
      })

    return () => {
      active = false
    }
  }, [])

  return (
    <section>
      <h1 className="text-heading font-semibold tracking-tight">
        Search history
      </h1>

      <p className="mt-2 text-secondary">
        Revisit your recent searches.
      </p>

      {error && <p className="mt-6 text-danger">{error}</p>}

      {!items && !error && (
        <p className="mt-8 text-muted">Loading history...</p>
      )}

      {items && (
        <div className="mt-8 overflow-hidden rounded-xl border border-line bg-white">
          {items.length === 0 && (
            <p className="p-8 text-center text-muted">
              No searches yet.
            </p>
          )}

          {items.map(item => (
            <button
              key={item.id}
              onClick={() =>
                navigate(`/search?q=${encodeURIComponent(item.query_text)}`)
              }
              className="flex w-full items-center gap-4 border-b border-line px-5 py-4 text-left last:border-0 hover:bg-canvas"
            >
              <Search size={17} className="shrink-0 text-muted" />

              <div className="min-w-0 flex-1">
                <p className="truncate font-medium">{item.query_text}</p>

                <p className="mt-1 text-xs text-muted">
                  {item.result_count} results · {formatDate(item.created_at)}
                </p>
              </div>

              <ArrowUpRight size={17} className="text-muted" />
            </button>
          ))}
        </div>
      )}
    </section>
  )
}
