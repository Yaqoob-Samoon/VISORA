import { useEffect, useRef, useState } from 'react'

import { Link, useParams, useSearchParams } from 'react-router-dom'

import {
  ArrowLeft,
  LoaderCircle,
  Play,
  Layers,
  Clock3,
  ScanLine,
  Boxes,
} from 'lucide-react'

import { getVideoAnalysis } from '../services/analysis'
import { getErrorMessage } from '../services/api'

import type { VideoAnalysis } from '../types/analysis'

import {
  formatDate,
  formatDuration,
  formatFileSize,
} from '../utils/format'

import PredictionPanel from '../components/video/PredictionPanel'
import SceneTimeline from '../components/video/SceneTimeline'

export default function VideoAnalysisPage() {
  const { id } = useParams()
  const [params] = useSearchParams()

  const player = useRef<HTMLVideoElement>(null)

  const [data, setData] = useState<VideoAnalysis | null>(null)
  const [error, setError] = useState('')
  const [currentTime, setCurrentTime] = useState(0)
  const [playbackError, setPlaybackError] = useState(false)

  const initialTime = Number(params.get('t') ?? 0)

  useEffect(() => {
    if (!id) return

    const videoId = id
    let active = true
    let timer: ReturnType<typeof setTimeout>

    async function load() {
      try {
        const response = await getVideoAnalysis(videoId)

        if (!active) return

        setData(response)
        setError('')

        if (
          ['queued', 'processing', 'uploaded'].includes(response.status)
        ) {
          timer = setTimeout(load, 2500)
        }
      } catch (err) {
        if (active) setError(getErrorMessage(err))
      }
    }

    void load()

    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [id])

  function seek(ms: number) {
    if (!player.current) return

    player.current.currentTime = ms / 1000

    setCurrentTime(ms)

    void player.current.play().catch(() => {})
  }

  if (error) {
    return (
      <div className="rounded-xl border border-line bg-white p-8">
        <p className="text-danger">{error}</p>

        <Link to="/" className="mt-4 block text-primary">
          Back to library
        </Link>
      </div>
    )
  }

  if (!data || data.id !== id) {
    return (
      <div className="flex justify-center py-24">
        <LoaderCircle className="animate-spin text-primary" />
      </div>
    )
  }

  const currentScene =
    data.scenes.find(
      scene =>
        currentTime >= scene.start_ms &&
        currentTime < scene.end_ms,
    ) ??
    (currentTime >= (data.duration_ms ?? Infinity)
      ? data.scenes[data.scenes.length - 1]
      : data.scenes[0])

  const stats = [
    {
      icon: Layers,
      label: 'Detected scenes',
      value: data.total_scenes,
    },
    {
      icon: ScanLine,
      label: 'Frames analyzed',
      value: data.total_frames,
    },
    {
      icon: Boxes,
      label: 'Embeddings',
      value: data.total_embeddings,
    },
    {
      icon: Clock3,
      label: 'Processing time',
      value:
        data.processing?.processing_seconds != null
          ? `${data.processing.processing_seconds.toFixed(2)}s`
          : '—',
    },
  ]

  return (
    <section>
      <Link
        to="/"
        className="mb-5 inline-flex items-center gap-2 text-sm text-secondary hover:text-primary"
      >
        <ArrowLeft size={16} />
        Video library
      </Link>

      <div className="mb-7 flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="break-words text-heading font-semibold tracking-tight">
            {data.title}
          </h1>

          <div className="mt-2 flex flex-wrap gap-2 text-[13px] text-muted">
            <span>{formatDate(data.created_at)}</span>
            <span>·</span>
            <span>{formatFileSize(data.file_size)}</span>
            <span>·</span>
            <span>{data.width} × {data.height}</span>
            <span>·</span>
            <span>{data.fps} FPS</span>
          </div>
        </div>

        <span
          className={`rounded-full px-3 py-1.5 text-xs font-medium capitalize ${
            data.status === 'completed'
              ? 'bg-primary-soft text-primary'
              : data.status === 'failed'
                ? 'bg-red-50 text-danger'
                : 'bg-amber-50 text-warning'
          }`}
        >
          {data.status === 'completed' ? 'Analysis complete' : data.status}
        </span>
      </div>

      <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_340px]">
        <div className="min-w-0 space-y-5">
          <div className="overflow-hidden rounded-xl bg-black">
            <video
              key={data.id}
              ref={player}
              controls
              playsInline
              preload="metadata"
              poster={data.thumbnail_url}
              src={data.stream_url}
              className="aspect-video max-h-[60vh] w-full object-contain"
              onTimeUpdate={event =>
                setCurrentTime(
                  Math.round(event.currentTarget.currentTime * 1000),
                )
              }
              onLoadedMetadata={event => {
                if (
                  Number.isFinite(initialTime) &&
                  initialTime > 0
                ) {
                  event.currentTarget.currentTime = Math.min(
                    initialTime / 1000,
                    event.currentTarget.duration,
                  )
                }
              }}
              onError={() => setPlaybackError(true)}
            />
          </div>

          {playbackError && (
            <p className="text-sm text-danger">
              This video format could not be played in your browser.
            </p>
          )}

          {data.status === 'completed' && (
            <SceneTimeline
              scenes={data.scenes}
              duration={data.duration_ms ?? 0}
              currentTime={currentTime}
              onSeek={seek}
            />
          )}

          {currentScene && (
            <div className="rounded-xl border border-line bg-white p-5">
              <h2 className="font-semibold">
                Analyzed frames
              </h2>

              <p className="mt-1 text-xs text-muted">
                Select a timestamp to inspect the sampled frame.
              </p>

              <div className="mt-4 flex flex-wrap gap-3">
                {currentScene.frames.map(frame => (
                  <button
                    key={frame.id}
                    onClick={() => seek(frame.timestamp_ms)}
                    className={`flex items-center gap-2 rounded-lg border px-3 py-2.5 text-xs ${
                      frame.is_keyframe
                        ? 'border-primary/20 bg-primary-soft text-primary'
                        : 'border-line hover:border-primary'
                    }`}
                  >
                    <Play size={13} />

                    <span className="font-mono">
                      {(frame.timestamp_ms / 1000).toFixed(3)}s
                    </span>

                    {frame.is_keyframe && (
                      <span className="font-medium">Keyframe</span>
                    )}
                  </button>
                ))}
              </div>
            </div>
          )}

          {data.scenes.length > 0 && (
            <div className="overflow-hidden rounded-xl border border-line bg-white">
              <div className="flex items-center justify-between border-b border-line p-5">
                <h2 className="font-semibold">Detected scenes</h2>

                <span className="font-mono text-xs text-muted">
                  {data.total_scenes}
                </span>
              </div>

              <div className="max-h-96 overflow-y-auto">
                {data.scenes.map(scene => {
                  const prediction = scene.predictions[0]

                  return (
                    <button
                      key={scene.id}
                      onClick={() => seek(scene.start_ms)}
                      className={`flex w-full items-center gap-4 border-b border-line px-5 py-4 text-left last:border-0 ${
                        currentScene?.id === scene.id
                          ? 'bg-primary-soft/50'
                          : 'hover:bg-canvas'
                      }`}
                    >
                      <span className="font-mono text-xs text-muted">
                        {String(scene.scene_number + 1).padStart(2, '0')}
                      </span>

                      <div className="flex-1">
                        <p className="text-sm font-medium capitalize">
                          {prediction?.class_name ?? 'Unclassified'}
                        </p>

                        <p className="mt-1 font-mono text-xs text-muted">
                          {formatDuration(scene.start_ms)}
                          {' – '}
                          {formatDuration(scene.end_ms)}
                        </p>
                      </div>

                      {prediction && (
                        <span className="font-mono text-xs text-primary">
                          {(prediction.confidence * 100).toFixed(1)}%
                        </span>
                      )}

                      <Play size={15} className="text-muted" />
                    </button>
                  )
                })}
              </div>
            </div>
          )}
        </div>

        <aside className="space-y-5">
          {currentScene ? (
            <PredictionPanel scene={currentScene} />
          ) : (
            <div className="rounded-xl border border-line bg-white p-6">
              <h2 className="font-semibold">
                {data.status === 'failed'
                  ? 'Analysis failed'
                  : 'Analyzing video'}
              </h2>

              <p className="mt-3 text-sm capitalize text-muted">
                {data.processing?.stage.replaceAll('_', ' ')}
              </p>

              <div className="mt-4 h-2 overflow-hidden rounded-full bg-sidebar">
                <div
                  className="h-full bg-primary transition-all"
                  style={{
                    width: `${data.processing?.progress ?? 0}%`,
                  }}
                />
              </div>

              <p className="mt-2 font-mono text-xs text-muted">
                {data.processing?.progress ?? 0}%
              </p>
            </div>
          )}

          <section className="rounded-xl border border-line bg-white p-5">
            <h2 className="mb-5 font-semibold">
              Analysis overview
            </h2>

            <div className="space-y-4">
              {stats.map(({ icon: Icon, label, value }) => (
                <div
                  key={label}
                  className="flex items-center gap-3 text-[13px]"
                >
                  <Icon size={17} strokeWidth={1.6} className="text-muted" />

                  <span className="flex-1 text-secondary">
                    {label}
                  </span>

                  <span className="font-mono font-medium">
                    {value}
                  </span>
                </div>
              ))}
            </div>
          </section>
        </aside>
      </div>
    </section>
  )
}
