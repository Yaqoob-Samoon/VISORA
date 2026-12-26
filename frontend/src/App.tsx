import DatasetPage from './pages/DatasetPage'
import ExperimentsPage from './pages/ExperimentsPage'
import PerformancePage from './pages/PerformancePage'
import VideoAnalysisPage from './pages/VideoAnalysisPage'
import { useState } from 'react'

import {
  BrowserRouter,
  Routes,
  Route,
  Navigate,
  useNavigate,
} from 'react-router-dom'

import Sidebar from './components/layout/Sidebar'
import Header from './components/layout/Header'

import UploadDialog from './components/video/UploadDialog'
import VideoPlayer from './components/video/VideoPlayer'

import LibraryPage from './pages/LibraryPage'
import SearchPage from './pages/SearchPage'
import HistoryPage from './pages/HistoryPage'

interface PlayerState {
  title: string
  url: string
  timestamp: number
}

function Workspace() {
  const navigate = useNavigate()

  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [uploadOpen, setUploadOpen] = useState(false)
  const [refreshKey, setRefreshKey] = useState(0)
  const [player, setPlayer] = useState<PlayerState | null>(null)

  function handleUploadSuccess() {
    setUploadOpen(false)
    setRefreshKey(value => value + 1)
    navigate('/')
  }

  return (
    <div className="min-h-screen bg-canvas">
      <Sidebar
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      <div className="lg:ml-56">
        <Header
          onMenu={() => setSidebarOpen(true)}
          onUpload={() => setUploadOpen(true)}
        />

        <main className="w-full px-5 py-8 md:px-9 md:py-9">
          <Routes>
            <Route
              path="/"
              element={
                <LibraryPage
                  key={refreshKey}
                  refreshKey={refreshKey}
                  onUpload={() => setUploadOpen(true)}
                  onPlay={video =>
                    navigate(`/videos/${video.id}`)
                  }
                />
              }
            />

            <Route
              path="/search"
              element={
                <SearchPage
                  onPlay={(title, url, timestamp) =>
                    setPlayer({ title, url, timestamp })
                  }
                />
              }
            />

            <Route
              path="/videos/:id"
              element={<VideoAnalysisPage />}
            />

            <Route
              path="/performance"
              element={<PerformancePage />}
            />

            <Route
              path="/experiments"
              element={<ExperimentsPage />}
            />

            <Route path="/dataset" element={<DatasetPage />} />
          <Route path="/history" element={<HistoryPage />} />

            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </main>
      </div>

      {uploadOpen && (
        <UploadDialog
          onClose={() => setUploadOpen(false)}
          onSuccess={handleUploadSuccess}
        />
      )}

      {player && (
        <VideoPlayer
          title={player.title}
          url={player.url}
          timestamp={player.timestamp}
          onClose={() => setPlayer(null)}
        />
      )}
    </div>
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <Workspace />
    </BrowserRouter>
  )
}
