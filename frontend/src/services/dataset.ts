import { api } from './api'

export interface DatasetClass {
  class_id: number
  class_name: string
  original_count: number
  clean_count: number
  removed_count: number
  training_count: number
  validation_count: number
  testing_count: number
  retention_percentage: number
}

export interface DatasetDistribution {
  summary: {
    total_classes: number
    original_images: number
    clean_images: number
    removed_images: number
    training_images: number
    validation_images: number
    testing_images: number
    minimum_class_size: number
    maximum_class_size: number
  }
  classes: DatasetClass[]
}

export interface DatasetReport {
  statistics: {
    dataset: string
    dataset_size_gib: number
    completed_files: number
    total_files: number
  }

  cleaning: {
    redundant_duplicates_removed: number
    conflicting_samples_quarantined: number
    retention_percentage: number
    invalid_source_rows: number
  }

  validation: {
    validation_passed: boolean
    total_checks: number
    passed_checks: number
    failed_checks: number
    invalid_values: number
    invalid_norms: number
    exact_duplicate_leakage: boolean
  }

  duplicates: {
    duplicate_groups: number
    conflicting_label_groups: number
    unique_hashes: number
  }

  quality: {
    embedding_dimensions: number
    precision: string
    nan_values: number
    infinite_values: number
    invalid_labels: number
    invalid_hashes: number
    embedding_storage_gib: number
  }

  splits: {
    split_method: string
    random_seed: number
    index_overlap: number
    exact_hash_overlap: number
    missing_samples: number
  }
}

export async function getDataset(signal?: AbortSignal) {
  const [report, distribution] = await Promise.all([
    api.get<{ data: DatasetReport }>(
      '/research/dataset', { signal }
    ),
    api.get<{ data: DatasetDistribution }>(
      '/research/dataset/classes', { signal }
    ),
  ])

  return {
    report: report.data.data,
    distribution: distribution.data.data,
  }
}
