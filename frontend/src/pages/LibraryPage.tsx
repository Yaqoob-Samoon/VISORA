import { useEffect, useState } from 'react'

import {
  LayoutGrid,
  List,
  Film,
  ChevronLeft,
  ChevronRight,
  LoaderCircle,
} from 'lucide-react'

import { getVideos } from '../services/videos'
import { getErrorMessage } from '../services/api'

import VideoCard from '../components/video/VideoCard'

import type { Video, VideoLibrary } from '../types/video'

interface Props {
  refreshKey: number
  onPlay: (video: Video) => void
  onUpload: () => void
}

export default function LibraryPage({
  refreshKey,
  onPlay,
  onUpload,
}: Props) {
  const [library, setLibrary] = useState<VideoLibrary | null>(null)
  const [page, setPage] = useState(1)
  const [view, setView] = useState<'grid' | 'list'>('grid')
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)

  useEffect(() => {
    let active = true
    let timer: ReturnType<typeof setTimeout>

    async function load() {
      try {
        const data = await getVideos(page, 12)

        if (!active) return

        setLibrary(data)
        setError('')

        const processing = data.videos.some(video =>
          ['queued', 'uploaded', 'processing'].includes(video.status),
        )

        if (processing) {
          timer = setTimeout(load, 3000)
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
  }, [page, refreshKey, retry])

  return (
    <section>
      <div className="mb-8 flex items-center justify-between gap-4">
        <div>
          <h1 className="text-heading font-semibold tracking-tight">
            Video library
          </h1>

          <p className="mt-1.5 text-sm text-secondary">
            {library
              ? `${library.pagination.total} ${
                  library.pagination.total === 1 ? 'video' : 'videos'
                } in your workspace`
              : 'Loading your videos...'}
          </p>
        </div>

        <div className="flex rounded-lg border border-line bg-white p-1">
          <button
            aria-label="Grid view"
            aria-pressed={view === 'grid'}
            onClick={() => setView('grid')}
            className={`rounded-md p-2 ${
              view === 'grid'
                ? 'bg-primary-soft text-primary'
                : 'text-muted'
            }`}
          >
            <LayoutGrid size={17} />
          </button>

          <button
            aria-label="List view"
            aria-pressed={view === 'list'}
            onClick={() => setView('list')}
            className={`rounded-md p-2 ${
              view === 'list'
                ? 'bg-primary-soft text-primary'
                : 'text-muted'
            }`}
          >
            <List size={17} />
          </button>
        </div>
      </div>

      {error ? (
        <div className="rounded-xl border border-line bg-white p-8">
          <p className="text-danger">{error}</p>

          <button
            className="mt-3 font-medium text-primary"
            onClick={() => setRetry(value => value + 1)}
          >
            Try again
          </button>
        </div>
      ) : !library ? (
        <div className="flex justify-center py-24">
          <LoaderCircle className="animate-spin text-primary" />
        </div>
      ) : library.videos.length === 0 ? (
        <div className="rounded-xl border border-dashed border-line bg-white py-24 text-center">
          <Film size={36} className="mx-auto text-muted" />

          <h2 className="mt-5 text-lg font-semibold">
            Your library is empty
          </h2>

          <p className="mt-2 text-secondary">
            Upload your first video to start exploring its scenes.
          </p>

          <button
            onClick={onUpload}
            className="mt-6 rounded-lg bg-primary px-5 py-2.5 font-medium text-white"
          >
            Upload video
          </button>
        </div>
      ) : (
        <>
          <div
            className={
              view === 'grid'
                ? 'grid grid-cols-1 gap-x-6 gap-y-8 sm:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4'
                : 'flex flex-col'
            }
          >
            {library.videos.map(video => (
              <VideoCard
                key={video.id}
                video={video}
                onPlay={onPlay}
                list={view === 'list'}
              />
            ))}
          </div>

          {library.pagination.total_pages > 1 && (
            <div className="mt-10 flex items-center justify-center gap-5">
              <button
                aria-label="Previous page"
                disabled={page === 1}
                onClick={() => setPage(page - 1)}
                className="rounded-lg border border-line p-2 disabled:opacity-30"
              >
                <ChevronLeft size={17} />
              </button>

              <span className="text-sm text-secondary">
                {page} of {library.pagination.total_pages}
              </span>

              <button
                aria-label="Next page"
                disabled={page >= library.pagination.total_pages}
                onClick={() => setPage(page + 1)}
                className="rounded-lg border border-line p-2 disabled:opacity-30"
              >
                <ChevronRight size={17} />
              </button>
            </div>
          )}
        </>
      )}
    </section>
  )
}
