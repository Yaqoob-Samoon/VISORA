import { Play, LoaderCircle, CircleAlert } from 'lucide-react'

import type { Video } from '../../types/video'

import {
  formatDuration,
  formatFileSize,
  formatDate,
} from '../../utils/format'

interface Props {
  video: Video
  onPlay: (video: Video) => void
  list?: boolean
}

export default function VideoCard({
  video,
  onPlay,
  list = false,
}: Props) {
  const processing = ['uploaded', 'queued', 'processing']
    .includes(video.status)

  return (
    <button
      onClick={() => onPlay(video)}
      className={`group min-w-0 text-left ${
        list
          ? 'flex w-full items-center gap-5 border-b border-line py-4'
          : 'block w-full'
      }`}
    >
      <div
        className={`relative aspect-video overflow-hidden rounded-xl bg-neutral-200 ${
          list ? 'w-32 shrink-0 sm:w-44' : 'w-full'
        }`}
      >
        <img
          src={video.thumbnail_url}
          alt={video.title}
          loading="lazy"
          className="h-full w-full object-cover transition duration-300 group-hover:scale-[1.025]"
        />

        <div className="absolute inset-0 flex items-center justify-center bg-black/0 transition group-hover:bg-black/15">
          <div className="flex h-11 w-11 items-center justify-center rounded-full bg-white/95 opacity-0 shadow-sm transition group-hover:opacity-100 group-focus-visible:opacity-100">
            <Play size={19} fill="currentColor" />
          </div>
        </div>

        <span className="absolute right-2 bottom-2 rounded bg-black/75 px-1.5 py-0.5 font-mono text-[11px] text-white">
          {formatDuration(video.duration_ms)}
        </span>
      </div>

      <div className={list ? 'min-w-0 flex-1' : 'mt-3'}>
        <h3 className="truncate text-[14px] font-semibold tracking-[-0.01em] text-ink group-hover:text-primary">
          {video.title}
        </h3>

        <div className="mt-1.5 flex flex-wrap items-center gap-2 text-xs text-muted">
          <span>{formatDate(video.created_at)}</span>
          <span>·</span>
          <span>{formatFileSize(video.file_size)}</span>

          {video.height && (
            <>
              <span>·</span>
              <span>{video.height}p</span>
            </>
          )}
        </div>

        <div className="mt-2 flex items-center gap-1.5 text-xs">
          {processing ? (
            <>
              <LoaderCircle
                size={13}
                className="animate-spin text-warning"
              />
              <span className="capitalize text-warning">
                {video.status}
              </span>
            </>
          ) : video.status === 'completed' ? (
            <>
              <span className="h-1.5 w-1.5 rounded-full bg-primary" />
              <span className="text-primary">Analyzed</span>
            </>
          ) : (
            <>
              <CircleAlert size={13} className="text-danger" />
              <span className="text-danger">Processing failed</span>
            </>
          )}
        </div>
      </div>
    </button>
  )
}
