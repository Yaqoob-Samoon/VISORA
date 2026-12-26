import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { Search, LoaderCircle, Play } from 'lucide-react'

import { searchVideos } from '../services/search'
import type { SearchResponse } from '../services/search'

import { getErrorMessage } from '../services/api'
import { formatDuration } from '../utils/format'

interface Props {
  onPlay: (title: string, url: string, timestamp: number) => void
}

export default function SearchPage({ onPlay }: Props) {
  const [params, setParams] = useSearchParams()
  const query = params.get('q')?.trim() ?? ''

  const [data, setData] = useState<SearchResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    if (!query) return

    const controller = new AbortController()

    const timer = setTimeout(async () => {
      setLoading(true)
      setError('')
      setData(null)

      try {
        const response = await searchVideos(query, controller.signal)

        if (!controller.signal.aborted) setData(response)
      } catch (err) {
        if (!controller.signal.aborted) {
          setError(getErrorMessage(err))
        }
      } finally {
        if (!controller.signal.aborted) setLoading(false)
      }
    }, 100)

    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [query])

  if (!query) {
    return (
      <section className="mx-auto max-w-2xl py-24 text-center">
        <Search size={34} className="mx-auto text-primary" />

        <h1 className="mt-5 text-heading font-semibold tracking-tight">
          Find a moment
        </h1>

        <p className="mt-3 text-secondary">
          Describe what you remember seeing in your videos.
        </p>

        <div className="mt-7 flex flex-wrap justify-center gap-2">
          {[
            'A busy city street',
            'People in a classroom',
            'A mountain landscape',
            'A colorful television test pattern',
          ].map(example => (
            <button
              key={example}
              onClick={() => setParams({ q: example })}
              className="rounded-full border border-line bg-white px-4 py-2 text-sm text-secondary hover:border-primary hover:text-primary"
            >
              {example}
            </button>
          ))}
        </div>
      </section>
    )
  }

  return (
    <section>
      <h1 className="text-heading font-semibold tracking-tight">
        Search results
      </h1>

      <p className="mt-2 break-words text-secondary">
        “{query}”
      </p>

      {loading && (
        <div className="flex items-center justify-center gap-3 py-24 text-secondary">
          <LoaderCircle className="animate-spin text-primary" />
          Searching video scenes...
        </div>
      )}

      {error && <p className="mt-6 text-danger">{error}</p>}

      {data && data.query === query && (
        <>
          <p className="mt-6 mb-5 text-sm text-muted">
            {data.result_count} ranked scenes · {data.execution_ms} ms
          </p>

          {data.results.length === 0 && (
            <p className="py-10 text-secondary">
              No indexed scenes are available for this search.
            </p>
          )}

          <div className="space-y-4">
            {data.results.map(result => (
              <button
                key={result.scene_id}
                onClick={() =>
                  onPlay(
                    result.title,
                    result.stream_url,
                    result.timestamp_ms,
                  )
                }
                className="flex w-full flex-col gap-5 rounded-xl border border-line bg-white p-4 text-left transition hover:border-primary/50 sm:flex-row"
              >
                <div className="relative aspect-video w-full shrink-0 overflow-hidden rounded-lg bg-neutral-200 sm:w-48">
                  <img
                    src={result.thumbnail_url}
                    alt={result.title}
                    className="h-full w-full object-cover"
                  />

                  <span className="absolute right-2 bottom-2 rounded bg-black/75 px-2 py-1 font-mono text-xs text-white">
                    {formatDuration(result.timestamp_ms)}
                  </span>
                </div>

                <div className="flex flex-1 flex-col justify-center">
                  <h3 className="font-semibold">{result.title}</h3>

                  <p className="mt-2 text-sm text-secondary">
                    Scene {result.scene_number + 1} ·{' '}
                    {formatDuration(result.start_ms)} –{' '}
                    {formatDuration(result.end_ms)}
                  </p>

                  {result.classification && (
                    <p className="mt-2 text-sm capitalize text-secondary">
                      {result.classification.class_name}
                    </p>
                  )}

                  <p className="mt-3 font-mono text-xs text-muted">
                    Similarity {result.similarity.toFixed(4)}
                  </p>
                </div>

                <div className="flex items-center gap-2 text-sm font-medium text-primary">
                  <Play size={16} />
                  Play moment
                </div>
              </button>
            ))}
          </div>
        </>
      )}
    </section>
  )
}
