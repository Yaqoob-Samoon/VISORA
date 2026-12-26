import { useEffect, useState } from 'react'
import { X } from 'lucide-react'

interface Props {
  title: string
  url: string
  timestamp?: number
  onClose: () => void
}

export default function VideoPlayer({
  title,
  url,
  timestamp = 0,
  onClose,
}: Props) {
  const [error, setError] = useState(false)

  useEffect(() => {
    function handleEscape(event: KeyboardEvent) {
      if (event.key === 'Escape') onClose()
    }

    window.addEventListener('keydown', handleEscape)

    return () => window.removeEventListener('keydown', handleEscape)
  }, [onClose])

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 md:p-10"
      onClick={onClose}
    >
      <section
        role="dialog"
        aria-modal="true"
        aria-label={title}
        onClick={event => event.stopPropagation()}
        className="w-full max-w-5xl overflow-hidden rounded-2xl bg-white shadow-2xl"
      >
        <div className="flex items-center justify-between gap-4 px-5 py-4">
          <h2 className="truncate font-semibold">{title}</h2>

          <button
            onClick={onClose}
            aria-label="Close player"
            className="rounded-lg p-1.5 hover:bg-sidebar"
          >
            <X size={20} />
          </button>
        </div>

        <video
          controls
          autoPlay
          playsInline
          src={url}
          onLoadedMetadata={event => {
            if (timestamp > 0) {
              event.currentTarget.currentTime = timestamp / 1000
            }
          }}
          onError={() => setError(true)}
          className="max-h-[75vh] w-full bg-black"
        />

        {error && (
          <p className="p-5 text-danger">
            This video could not be played in your browser.
          </p>
        )}
      </section>
    </div>
  )
}
