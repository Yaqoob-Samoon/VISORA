import { api } from './api'
import type { VideoAnalysis } from '../types/analysis'

export async function getVideoAnalysis(
  id: string,
): Promise<VideoAnalysis> {
  const response = await api.get(`/videos/${id}/analysis`)

  return response.data.data
}
