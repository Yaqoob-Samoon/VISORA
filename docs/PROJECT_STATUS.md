# VISORA - Project Status

Last updated: 26 December 2026

## Project Identity

Name: VISORA
Title: Multimodal Video Intelligence Platform
Tagline: Search moments, not hours.
Purpose: University Machine Learning Semester Project

## Development Environment

- Apple MacBook M1 Pro
- 16 GB unified memory
- macOS ARM64
- Python 3.11.18
- PyTorch 2.16.0
- Torchvision 0.29.2
- Transformers 5.27.1
- Scikit-learn 1.9.1
- NumPy 2.4.6
- Pandas 3.1.2
- OpenCV 5.1.0
- FFmpeg 9.1
- Apple MPS acceleration verified

## Dataset

Dataset: MIT Places365

Hugging Face repository:
ljnlonoljpiljm/places365-256px

Revision:
2bcb4953a4cd2081ace0c81c97081891551128a2

Total source images: 1,803,460
Total classes: 365
Total files: 39 Parquet shards
Dataset size: 23 GiB

Decision: Process the full dataset.

## Feature Extraction

Model: openai/clip-vit-base-patch32
Architecture: Frozen pretrained CLIP encoder
Embedding dimensions: 512
Precision: Float32
Device: Apple MPS
Batch size: 64
Checkpoint interval: 2048 images
Benchmark speed: 132.45 images/sec
Observed sustained throughput: approximately 119-123 images/sec

Embeddings are stored as incremental NPZ checkpoints.

Each checkpoint contains:
- features
- labels
- hashes
- row_ids
- bad_rows
- input_rows
- model_revision
- dataset_revision

## Completed Work

- Environment configuration
- Virtual environment setup
- Git initialization
- Dependency installation
- GPU verification
- Dataset metadata inspection
- Dataset structure analysis
- CLIP benchmarking
- Dataset downloader implementation
- Category mapping extraction
- Automated feature extraction implementation
- Preliminary exploratory data analysis
- Preliminary embedding quality verification

## Running Processes At Last Observation

Terminal 1:
caffeinate -i python -u ml/preprocessing/download_places365.py

Terminal 2:
caffeinate -i python -u ml/preprocessing/extract_embeddings.py

Do not assume these processes remain active.
Verify progress before restarting anything.

## Preliminary EDA Snapshot

Completed downloads: 7/39
Images analyzed: 323,701
Represented classes: 66
Dataset size analyzed: 4.13 GiB
Observed imbalance ratio: 1.591

These are partial results.

## Preliminary Embedding Quality Snapshot

Completed shards: 4/39
Total embeddings: 184,972
Unique image hashes: 184,738
Duplicate occurrences: 234
Duplicate percentage: 0.12651%
NaN values: 0
Infinite values: 0
Invalid labels: 0
Invalid hashes: 0
Invalid normalizations: 0
Minimum norm: 1.0
Maximum norm: 1.0

Quality verification passed for inspected shards.

## Existing Scripts

tests/check_environment.py
ml/preprocessing/inspect_places365.py
ml/preprocessing/benchmark_clip.py
ml/preprocessing/download_places365.py
ml/preprocessing/extract_classes.py
ml/preprocessing/extract_embeddings.py
ml/preprocessing/dataset_eda.py
ml/preprocessing/verify_embeddings.py

## Remaining ML Work

1. Complete downloading and feature extraction.
2. Verify all 39 shards and reconcile source row counts.
3. Run final EDA.
4. Run final embedding quality verification.
5. Global duplicate and conflicting label analysis.
6. Remove exact duplicates and quarantine label conflicts.
7. Consolidate embeddings using memory-efficient storage.
8. Create reproducible stratified splits.
9. Train SGD Logistic Regression.
10. Train SGD Linear SVM.
11. Train PyTorch MLP.
12. Compare against CLIP zero-shot baseline.
13. Select best model using validation results.
14. Evaluate final model on held-out test data.
15. Export model and evaluation artifacts.

## Planned Website

- React and TypeScript
- Tailwind CSS
- FastAPI
- SQLite
- Video upload
- Text-to-video search
- Image-to-video search
- Combined multimodal search
- Scene classification
- YOLO object detection
- Object tracking
- Timestamp retrieval
- Interactive video player
- Searchable timeline
- Video clip extraction
- Analytics dashboard
- Model evaluation dashboard

Advanced temporal events require separate implementation.

## Current Status

Classifier training has NOT started.
Backend implementation is unverified.
Frontend implementation is unverified.

Next milestone:
Prepare global duplicate analysis, embedding consolidation
and dataset splitting pipeline while extraction continues.

## Progress Update — 26 December 2026, 00:16 PKT

### Phase 4 — Dataset Engineering

Implemented and tested on partial dataset:

- Global exact duplicate audit
- Conflicting label identification
- Clean dataset manifest generation
- Memory-mapped embedding consolidation
- Stratified dataset splitting
- Exact duplicate leakage checks

### Preliminary Cleaning Results

Source images: 231,215
Redundant copies removed: 70
Conflicting samples quarantined: 420
Clean samples: 230,725
Retention: 99.78808%
Represented classes: 47

### Preliminary Consolidation

Feature shape: (230725, 512)
Feature precision: float32
Labels: int16
Storage: 0.4405 GiB
Memory mapping: Enabled

### Preliminary Splitting

Training: 184,580
Validation: 23,072
Testing: 23,073
Random seed: 42
Index overlap: 0
Exact hash overlap: 0
Missing samples: 0

### Additional Implemented Scripts

ml/preprocessing/audit_duplicates.py
ml/preprocessing/create_clean_manifest.py
ml/preprocessing/consolidate_embeddings.py
ml/preprocessing/create_splits.py

### Important

All Phase 4 results are preliminary.
Do not train final models on partial artifacts.

After completing all 39 shards, regenerate:

1. Final EDA
2. Final embedding quality report
3. Global duplicate audit
4. Final clean manifest
5. Final consolidation
6. Final stratified splits
7. Independent split validation

### Pending Development

- Independent split verification
- Logistic Regression using SGD
- Linear SVM using SGD
- Custom PyTorch MLP
- Model evaluation and comparison
- Automated master training pipeline
- FastAPI backend
- React frontend

Classifier training has not started.
