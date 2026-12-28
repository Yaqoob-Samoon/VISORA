# VISORA

Search a video library with a description, jump to the matching part of a clip, and inspect how the scene classifier reached its prediction.

VISORA is a local video search and scene classification project by [Yaqoob Samoon](https://github.com/Yaqoob-Samoon). It combines a React interface, a TypeScript API, a Python inference worker and PostgreSQL with pgvector.

**365 scene categories** · **1,780,091 cleaned images** · **57.34% Top-1** · **86.89% Top-5**

The scores above measure image classification on a custom Places365 split. Video search quality is a separate evaluation task.

## Search a moment

In the example below, the query “tall buildings” retrieves a city clip. The green bar marks the estimated interval and the yellow marker shows the selected frame. **Play match** previews the interval. **Open full video** shows the surrounding footage.

![Search for tall buildings with a city preview and highlighted interval](docs/screenshots/search.webp)

## How it works

```mermaid
flowchart TD
    A[Video upload] --> B[Processing queue]
    B --> C[Scene detection and frame sampling]
    C --> D[CLIP image encoder]
    C --> E[DINOv2 encoder]
    D --> F[512-dimensional vectors in pgvector]
    D --> G[Feature fusion]
    E --> G
    G --> H[Scene MLP]
    H --> I[Frame probabilities averaged per scene]
    J[Text query] --> K[CLIP text encoder]
    K --> L[Cosine similarity]
    F --> L
    L --> M[Group matching frames by time]
    M --> N[Highlighted playback]
    I --> O[Top five scene labels]
```

### Video retrieval

The worker detects scene boundaries and samples up to 15 frames per scene. It stores each frame's timestamp and normalized CLIP embedding. Search compares the text embedding with these stored vectors, so a new query does not require decoding the library again.

The default cosine similarity threshold is 0.23. Consecutive qualifying frames in the same scene form a candidate interval. A rejected frame, a scene cut or a gap over two seconds splits the interval. Results are ranked by their strongest matching frame. Similarity is a ranking score, not a probability.

### Scene classification

The classifier combines a normalized 512-dimensional CLIP image vector and a normalized 768-dimensional DINOv2 CLS vector, in that order. It scales the concatenation by 1/√2. The classifier has two hidden layers with 1,024 and 512 units, batch normalization, ReLU and 30% dropout. Its 365 outputs represent Places365 categories.

The MLP has **2,026,861 trainable parameters**. The pretrained encoders supply features. Only the CLIP vectors are used for text retrieval, so search can match a visual detail even when the predicted scene label differs from the query.

## Experiments

After cleaning and exact-duplicate checks, the project used a stratified random split with seed 42. All 365 classes are represented in every split.

| Split | Images | Purpose |
|---|---:|---|
| Training | 1,424,072 | Fit classifiers |
| Validation | 178,009 | Select model and checkpoint by macro F1 |
| Held-out test | 178,010 | Evaluate the selected checkpoint |

These are custom partitions of the Places365 training data. Direct comparisons with results on the official Places365 benchmark would require the same evaluation protocol.

### Validation results

| Classifier | Top-1 | Top-5 | Macro F1 |
|---|---:|---:|---:|
| Linear SVM | 52.13% | 79.75% | 49.78% |
| Logistic regression | 54.86% | 85.28% | 54.14% |
| CLIP + MLP | 55.37% | 85.58% | 54.43% |
| DINOv2 + MLP | 55.90% | 85.55% | 55.03% |
| **CLIP + DINOv2 + MLP** | **57.39%** | **86.91%** | **56.58%** |

Fusion improved validation Top-1 accuracy by 2.02 percentage points over CLIP + MLP. The selected checkpoint was epoch 20 of 32. The dashboard below shows the four registered classifiers. The table also includes the DINOv2-only experiment.

![Dashboard comparing validation metrics for four registered classifiers](docs/screenshots/comparison.webp)

### Held-out image results

| Top-1 | Top-3 | Top-5 | Macro precision | Macro recall | Macro F1 |
|---:|---:|---:|---:|---:|---:|
| 57.34% | 79.61% | 86.89% | 56.63% | 57.25% | 56.58% |

The model classified 102,075 of 178,010 images correctly on its first choice. Performance varies by category. For example, it correctly identified only 21 of 492 building facade images. The dashboard lets you select an actual class and inspect the distribution of predictions.

[Metrics](artifacts/metrics/v3_final_test/test_metrics.json) · [Per-class report](artifacts/metrics/v3_final_test/classification_report.json) · [Evaluation identity](artifacts/metrics/v3_final_test/evaluation_identity.json)

## Running locally

**A fresh clone needs additional assets.** Git excludes the dataset, model weights, embedding arrays, local credentials and uploaded videos. The following commands assume access to the trained artifacts. The development environment used Python 3.11, Node.js, FFmpeg, PostgreSQL with pgvector, and Apple Silicon with PyTorch MPS.

1. Install the Python dependencies for the project in a virtual environment. The inference code uses PyTorch, Transformers, NumPy, Pillow, OpenCV and PySceneDetect. Install the JavaScript dependencies from the repository root.

   ```bash
   npm ci --prefix backend
   npm ci --prefix frontend
   ```

2. Copy [backend/.env.example](backend/.env.example) to a local backend/.env if one does not already exist. Configure the database connection, Python interpreter, video storage and ML artifact paths. Keep credentials out of Git.

3. Restore the evaluated checkpoint and its matching history under `artifacts/models/checkpoints/visora_v3/fusion/mlp/`. Keep the matching evaluation identity, metrics and class names under `artifacts/metrics/`. Cache `openai/clip-vit-base-patch32` and `facebook/dinov2-base` locally before starting the offline worker. DINOv2 uses revision `f9e44c814b77203eaa57a6bdbbd535f21ede1415`.

4. Initialize the intended local database with the processing queue stopped. Run the registration check first. It rolls back its database changes.

   ```bash
   cd backend
   npm run db:migrate
   npx tsx src/database/register-v3.ts --check
   ```

   After a successful check, run `npx tsx src/database/register-v3.ts --activate` from the backend directory to register the experiment and activate V3. Historical comparison rows require their corresponding experiment imports.

5. From the repository root, start each service in a separate terminal.

   | Service | Command |
   |---|---|
   | API | `npm run dev --prefix backend` |
   | Video queue | `npm run worker --prefix backend` |
   | Web interface | `npm run dev --prefix frontend` |

   Open the local URL printed by Vite. Upload a video, wait for analysis to complete, then search for a visible detail.

## Verification

Run from the repository root with the virtual environment active.

```bash
python -m ml.inference.preview_v3
(cd backend && npm run typecheck && npx vitest run tests/moments.test.ts)
npm run build --prefix frontend
```

The moment tests cover weak matches, repeated appearances and scene boundaries. To test temporal accuracy manually, use one clip with the same location appearing twice and a different location in between. Compare both highlighted ranges against the actual edit points. Include a query for something absent from the clip.

## Limitations

- Short events can fall between samples, particularly in long scenes. Playback boundaries are estimates.
- Similar-looking locations can receive comparable search scores. The default threshold is provisional.
- Single frames provide limited evidence about motion. A frame of a person near a bicycle does not reliably establish whether they are riding it.
- A labeled video retrieval benchmark is still needed to quantify search precision and temporal overlap.
