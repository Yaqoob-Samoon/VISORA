import { Menu, Search, Upload } from 'lucide-react'
import { useState } from 'react'
import { useNavigate } from 'react-router-dom'

interface Props {
  onMenu: () => void
  onUpload: () => void
}

export default function Header({ onMenu, onUpload }: Props) {
  const [query, setQuery] = useState('')
  const navigate = useNavigate()

  return (
    <header className="sticky top-0 z-20 flex h-18 items-center gap-4 border-b border-line bg-surface px-5 md:px-9">
      <button
        onClick={onMenu}
        className="lg:hidden"
        aria-label="Open navigation"
      >
        <Menu size={22} />
      </button>

      <form
        className="relative max-w-xl flex-1"
        onSubmit={event => {
          event.preventDefault()

          if (query.trim().length >= 2) {
            navigate(`/search?q=${encodeURIComponent(query.trim())}`)
          }
        }}
      >
        <Search
          size={18}
          className="absolute top-1/2 left-3.5 -translate-y-1/2 text-muted"
        />

        <input
          type="search"
          value={query}
          onChange={event => setQuery(event.target.value)}
          placeholder="Search for a moment in your videos..."
          aria-label="Search video content"
          className="h-10 w-full rounded-lg border border-line bg-canvas pr-4 pl-10 text-sm outline-none transition focus:border-primary focus:bg-white"
        />
      </form>

      <button
        onClick={onUpload}
        className="ml-auto flex h-10 items-center gap-2 rounded-lg bg-primary px-4 text-sm font-medium text-white transition hover:bg-primary-hover"
      >
        <Upload size={17} />
        <span className="hidden sm:inline">Upload video</span>
        <span className="sr-only sm:hidden">Upload video</span>
      </button>
    </header>
  )
}
