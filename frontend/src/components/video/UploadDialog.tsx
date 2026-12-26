import { useRef, useState } from 'react'
import { X, UploadCloud, FileVideo } from 'lucide-react'

import { uploadVideo } from '../../services/videos'
import { getErrorMessage } from '../../services/api'
import { formatFileSize } from '../../utils/format'

interface Props {
  onClose: () => void
  onSuccess: () => void
}

export default function UploadDialog({ onClose, onSuccess }: Props) {
  const input = useRef<HTMLInputElement>(null)

  const [file, setFile] = useState<File | null>(null)
  const [title, setTitle] = useState('')
  const [progress, setProgress] = useState(0)
  const [uploading, setUploading] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')

  function selectFile(selected: File) {
    setError('')
    setFile(null)

    if (!/\.(mp4|mov|avi|mkv|webm)$/i.test(selected.name)) {
      setError('Please select a supported video format.')
      return
    }

    if (selected.size > 2 * 1024 ** 3) {
      setError('Video exceeds the 2 GiB upload limit.')
      return
    }

    setFile(selected)
    setTitle(selected.name.replace(/\.[^.]+$/, '').slice(0, 200))
    setProgress(0)
  }

  async function submit() {
    if (!file || uploading) return

    try {
      setUploading(true)
      setError('')
      setProgress(0)

      await uploadVideo(file, setProgress, title)

      onSuccess()
    } catch (err) {
      setError(getErrorMessage(err))
    } finally {
      setUploading(false)
    }
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/35 p-4"
      onClick={() => !uploading && onClose()}
    >
      <section
        role="dialog"
        aria-modal="true"
        aria-label="Upload video"
        onClick={event => event.stopPropagation()}
        className="w-full max-w-lg rounded-2xl bg-white p-6 shadow-xl"
      >
        <div className="flex items-center justify-between">
          <h2 className="text-xl font-semibold tracking-tight">
            Upload video
          </h2>

          <button
            disabled={uploading}
            onClick={onClose}
            aria-label="Close upload"
            className="rounded-lg p-1.5 text-muted hover:bg-sidebar"
          >
            <X size={20} />
          </button>
        </div>

        <p className="mt-2 text-sm text-secondary">
          VISORA will automatically analyze your video after upload.
        </p>

        <input
          ref={input}
          type="file"
          accept=".mp4,.mov,.avi,.mkv,.webm"
          className="hidden"
          onChange={event => {
            const selected = event.target.files?.[0]
            if (selected) selectFile(selected)
            event.target.value = ''
          }}
        />

        <button
          disabled={uploading}
          onClick={() => input.current?.click()}
          onDragOver={event => {
            event.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={event => {
            event.preventDefault()
            setDragging(false)
            if (uploading) return
            const selected = event.dataTransfer.files[0]
            if (selected) selectFile(selected)
          }}
          className={`mt-6 flex w-full flex-col items-center rounded-xl border border-dashed px-5 py-10 ${
            dragging
              ? 'border-primary bg-primary-soft'
              : 'border-neutral-300 bg-canvas hover:border-primary'
          }`}
        >
          {file ? (
            <>
              <FileVideo size={32} className="text-primary" />
              <span className="mt-3 max-w-full truncate font-medium">
                {file.name}
              </span>
              <span className="mt-1 text-xs text-muted">
                {formatFileSize(file.size)}
              </span>
            </>
          ) : (
            <>
              <UploadCloud size={32} strokeWidth={1.5} className="text-primary" />

              <span className="mt-4 font-medium">
                Drop your video here or browse
              </span>

              <span className="mt-2 text-xs text-muted">
                MP4, MOV, AVI, MKV or WebM · Up to 2 GiB
              </span>
            </>
          )}
        </button>

        {file && (
          <label className="mt-5 block">
            <span className="text-sm font-medium">Video title</span>

            <input
              value={title}
              disabled={uploading}
              maxLength={200}
              onChange={event => setTitle(event.target.value)}
              className="mt-2 h-11 w-full rounded-lg border border-line px-3 outline-none focus:border-primary"
            />
          </label>
        )}

        {uploading && (
          <div className="mt-5">
            <div className="mb-2 flex justify-between text-sm">
              <span>
                {progress === 100 ? 'Preparing video...' : 'Uploading...'}
              </span>
              <span className="font-mono">{progress}%</span>
            </div>

            <div className="h-1.5 overflow-hidden rounded-full bg-sidebar">
              <div
                className="h-full rounded-full bg-primary transition-all"
                style={{ width: `${progress}%` }}
              />
            </div>
          </div>
        )}

        {error && (
          <p role="alert" className="mt-4 text-sm text-danger">
            {error}
          </p>
        )}

        <div className="mt-7 flex justify-end gap-3">
          <button
            disabled={uploading}
            onClick={onClose}
            className="rounded-lg border border-line px-4 py-2.5 font-medium"
          >
            Cancel
          </button>

          <button
            disabled={!file || uploading}
            onClick={submit}
            className="rounded-lg bg-primary px-5 py-2.5 font-medium text-white hover:bg-primary-hover disabled:opacity-40"
          >
            {uploading ? 'Uploading...' : 'Upload video'}
          </button>
        </div>
      </section>
    </div>
  )
}
