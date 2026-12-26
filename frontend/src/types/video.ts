export type VideoStatus =
  | 'uploaded'
  | 'queued'
  | 'processing'
  | 'completed'
  | 'failed'

export interface Video {
  id: string
  title: string
  original_filename: string
  mime_type: string
  file_size: number
  duration_ms: number | null
  width: number | null
  height: number | null
  fps: number | null
  status: VideoStatus
  created_at: string
  updated_at: string
  thumbnail_url: string
  stream_url: string
}

export interface Pagination {
  page: number
  limit: number
  total: number
  total_pages: number
}

export interface VideoLibrary {
  videos: Video[]
  pagination: Pagination
}

export interface ProcessingStatus {
  id: string
  video_status: VideoStatus
  job_id: string | null
  job_status: string | null
  stage: string | null
  progress: number | null
  started_at: string | null
  completed_at: string | null
  updated_at: string | null
}
