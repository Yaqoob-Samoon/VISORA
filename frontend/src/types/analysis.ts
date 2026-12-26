export interface ScenePrediction {
  rank: number
  model: string
  version: string
  class_id: number
  class_name: string
  confidence: number
}

export interface SceneFrame {
  id: string
  is_keyframe: boolean
  timestamp_ms: number
}

export interface Scene {
  id: string
  scene_number: number
  start_ms: number
  end_ms: number
  duration_ms: number
  frame_count: number
  predictions: ScenePrediction[]
  frames: SceneFrame[]
}

export interface VideoAnalysis {
  id: string
  title: string
  duration_ms: number | null
  width: number | null
  height: number | null
  fps: number | null
  file_size: number
  status: string
  created_at: string
  total_scenes: number
  total_frames: number
  total_embeddings: number
  stream_url: string
  thumbnail_url: string
  scenes: Scene[]
  processing: {
    stage: string
    status: string
    attempts: number
    progress: number
    started_at: string | null
    completed_at: string | null
    processing_seconds: number | null
  } | null
}
