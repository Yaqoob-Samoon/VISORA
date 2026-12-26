import { Film } from 'lucide-react'

function App() {
  return (
    <main className="min-h-screen bg-canvas px-8 py-10">
      <div className="mx-auto max-w-6xl">
        <header className="flex items-center gap-2">
          <Film size={24} className="text-primary" />
          <span className="text-xl font-semibold tracking-tight">
            VISORA
          </span>
        </header>

        <section className="mt-12">
          <h1 className="text-heading font-semibold tracking-tight">
            Video library
          </h1>

          <p className="mt-2 text-secondary">
            Search, explore and understand your videos.
          </p>
        </section>
      </div>
    </main>
  )
}

export default App
