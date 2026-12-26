import { api } from './api'

export interface SearchResult {
  rank: number
  video_id: string
  title: string
  scene_id: string
  scene_number: number
  start_ms: number
  end_ms: number
  timestamp_ms: number
  similarity: number
  thumbnail_url: string
  stream_url: string
  classification: {
    class_name: string
    confidence: number
  } | null
}

export interface SearchResponse {
  query: string
  result_count: number
  execution_ms: number
  results: SearchResult[]
}

export interface HistoryItem {
  id: string
  query_text: string
  result_count: number
  execution_ms: number
  created_at: string
  video_title: string | null
}

export async function searchVideos(
  query: string,
  signal?: AbortSignal,
): Promise<SearchResponse> {
  const response = await api.post(
    '/search',
    { query, limit: 20 },
    { signal, timeout: 120000 },
  )

  return response.data.data
}

export async function getHistory(): Promise<HistoryItem[]> {
  const response = await api.get('/search/history')

  return response.data.data.history
}
