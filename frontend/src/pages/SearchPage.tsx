import { useEffect, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { Search, LoaderCircle, Play } from 'lucide-react'

import { searchVideos } from '../services/search'
import type { SearchResponse } from '../services/search'

import { getErrorMessage } from '../services/api'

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
            {data.result_count} matching {data.result_count === 1 ? 'moment' : 'moments'} · {data.execution_ms} ms
          </p>

          {data.results.length === 0 && (
            <p className="py-10 text-secondary">
              No matching moments found. Try a different visual description or check that your videos are indexed.
            </p>
          )}

          <div className="space-y-4">
            {data.results.map(result => (
              <Moment key={query + ':' + result.scene_id + ':' + result.timestamp_ms}
                hit={result} onPlay={onPlay} />
            ))}
          </div>
        </>
      )}
    </section>
  )
}

function stamp(ms: number) {
  const sec = Math.floor(ms / 1000)
  return String(Math.floor(sec / 60)).padStart(2,'0') + ':' +
    String(sec % 60).padStart(2,'0') + '.' + Math.floor(ms % 1000 / 100)
}

function Moment({ hit, onPlay }: Props & { hit: SearchResponse['results'][number] }) {
  const ref = useRef<HTMLVideoElement>(null)
  const [duration, setDuration] = useState(0)
  const [position, setPosition] = useState(hit.timestamp_ms)
  const [playing, setPlaying] = useState(false)
  const [failed, setFailed] = useState(false)
  const [started, setStarted] = useState(false)
  const stop = useRef(0)
  const start = hit.start_ms
  const end = hit.end_ms
  useEffect(() => () => cancelAnimationFrame(stop.current), [])

  function monitor() {
    const v = ref.current
    if (!v || v.paused) return
    const t = v.currentTime * 1000
    setPosition(t)
    if (t >= end) {
      v.pause()
      v.currentTime = Math.max(start,end-40)/1000
      setPosition(end)
    } else stop.current = requestAnimationFrame(monitor)
  }

  const finished = started && position >= end
  function play(restart = false) {
    const v = ref.current
    if (!v || !duration) return
    document.querySelectorAll<HTMLVideoElement>('video[data-moment]').forEach(other => {
      if (other !== v) other.pause()
    })
    if (restart || !started || finished || v.ended || v.currentTime * 1000 >= end) {
      v.currentTime = start / 1000
      setPosition(start)
    }
    setStarted(true)
    void v.play().catch((error: unknown) => {
      if (!(error instanceof DOMException && error.name === 'AbortError')) setFailed(true)
    })
  }

  return (
    <article className="rounded-xl border border-line bg-white p-5">
      <div className="flex flex-col gap-5 sm:flex-row">
        <div className="aspect-video w-full shrink-0 overflow-hidden rounded-lg bg-black sm:w-64">
          <video ref={ref} data-moment="" playsInline preload="metadata"
            aria-label={hit.title + ' matched preview'} src={hit.stream_url}
            className="h-full w-full object-contain"
            onLoadedMetadata={event => {
              const v = event.currentTarget
              if (!Number.isFinite(v.duration) || v.duration <= 0) { setFailed(true); return }
              setDuration(v.duration*1000)
              v.currentTime = hit.timestamp_ms / 1000
            }}
            onPlaying={() => { cancelAnimationFrame(stop.current); setPlaying(true); monitor() }}
            onPause={event => {
              cancelAnimationFrame(stop.current)
              setPlaying(false)
              const v = event.currentTarget
              if (v.ended || v.currentTime * 1000 >= end) setPosition(end)
            }}
            onEnded={() => { setPlaying(false); setPosition(end) }}
            onError={() => setFailed(true)}
          />
        </div>
        <div className="min-w-0 flex-1">
          <h3 className="break-words font-semibold">{hit.title}</h3>
          <p className="mt-1 font-mono text-sm text-primary">{stamp(start)} – {stamp(end)}</p>
          <p className="mt-2 text-sm text-secondary">
            Scene {hit.scene_number + 1} · Best frame {stamp(hit.timestamp_ms)} · Visual similarity {hit.similarity.toFixed(3)}
          </p>
          {hit.classification && <p className="text-sm text-muted">Scene label · {hit.classification.class_name}</p>}
          <div className="mt-4 flex flex-wrap items-center gap-4 text-sm">
            {!failed && <button type="button" disabled={!duration}
              className="flex items-center gap-2 rounded-lg bg-primary px-4 py-2 text-white disabled:opacity-50"
              onClick={() => playing ? ref.current?.pause() : play()}>
              <Play size={15} />{playing ? 'Pause' : finished ? 'Replay match' : started ? 'Resume' : 'Play match'}
            </button>}
            <button type="button" className="font-medium text-primary" onClick={() => {
              ref.current?.pause()
              onPlay(hit.title,hit.stream_url,start)
            }}>Open full video</button>
          </div>
          {failed && <p className="text-sm text-secondary">Preview unavailable. Open the full video at this match.</p>}
        </div>
      </div>
      {duration > 0 && (
        <div className="mt-4">
          <button type="button" className="relative block h-4 w-full overflow-hidden rounded bg-neutral-200"
            aria-label={'Replay highlighted range ' + stamp(start) + ' to ' + stamp(end)}
            title="Replay highlighted range" onClick={() => play(true)}>
            <span className="absolute inset-y-0 bg-primary" style={{
              left: (100*start/duration)+'%', width: (100*(end-start)/duration)+'%', minWidth: 3
            }}/>
            <span className="absolute inset-y-0 w-1 bg-amber-300" style={{left:'clamp(0px, '+(100*position/duration)+'%, 100% - 4px)'}}/>
          </button>
          <div className="mt-1 flex justify-between text-xs text-muted">
            <span>00:00</span><span>{start <= 50 && end >= duration - 100 ? 'Full clip matches' : 'Estimated match'}</span><span>{stamp(duration)}</span>
          </div>
        </div>
      )}
    </article>
  )
}
