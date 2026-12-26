import { api } from './api'

import type {
  Video,
  VideoLibrary,
  ProcessingStatus,
} from '../types/video'

export async function getVideos(
  page = 1,
  limit = 12,
  search = '',
): Promise<VideoLibrary> {
  const response = await api.get('/videos', {
    params: { page, limit, search },
  })

  return response.data.data
}

export async function getVideo(id: string): Promise<Video> {
  const response = await api.get(`/videos/${id}`)

  return response.data.data
}

export async function getVideoStatus(
  id: string,
): Promise<ProcessingStatus> {
  const response = await api.get(`/videos/${id}/status`)

  return response.data.data
}

export async function uploadVideo(
  file: File,
  onProgress?: (percentage: number) => void,
  title?: string,
) {
  const form = new FormData()

  form.append('video', file)

  if (title?.trim()) {
    form.append('title', title.trim())
  }

  const response = await api.post('/videos', form, {
    timeout: 0,

    onUploadProgress(event) {
      if (event.total) {
        onProgress?.(
          Math.round((event.loaded * 100) / event.total),
        )
      }
    },
  })

  return response.data.data
}
