import { api } from './api'

export interface Metrics {
  accuracy: number
  top5: number
  macro_f1: number
  weighted_f1: number
  loss: number
}

export interface ModelResult {
  id: string
  name: string
  architecture: string
  version: string
  encoder: string
  is_active: boolean
  dataset: string
  epochs: number
  best_epoch: number
  training_seconds: number
  training_samples: number
  validation_samples: number
  test_samples: number
  validation_metrics: Metrics
  test_metrics: Metrics | null
  hyperparameters: Record<string, unknown>
}

export interface ResearchModels {
  total_models: number
  total_epochs: number
  total_training_seconds: number
  active_model: string | null
  models: ModelResult[]
}

export interface EpochRecord {
  epoch: number
  train: Metrics
  validation: Metrics
  seconds: number
  lr?: number
}

export interface Experiment {
  id: string
  architecture: string
  version: string
  is_active: boolean
  dataset: string
  epochs: number
  best_epoch: number
  training_seconds: number
  training_history: EpochRecord[]
  hyperparameters: Record<string, unknown>
  validation_metrics: Metrics
  test_metrics: Metrics | null
}

export async function getModels(): Promise<ResearchModels> {
  const response = await api.get('/research/models')

  return response.data.data
}

export async function getExperiment(
  id: string,
): Promise<Experiment> {
  const response = await api.get(`/research/experiments/${id}`)

  return response.data.data
}

export function modelName(name: string): string {
  const names: Record<string, string> = {
    SceneMLP: 'Neural Network (MLP)',
    LogisticRegression: 'Logistic Regression',
    LinearSVM: 'Linear SVM',
  }

  return names[name] ?? name
}

export function percentage(value: number): string {
  return `${(value * 100).toFixed(2)}%`
}
