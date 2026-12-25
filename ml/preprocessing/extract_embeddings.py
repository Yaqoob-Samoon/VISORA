import io
import gc
import json
import time
import hashlib

from pathlib import Path

import numpy as np
import torch
import pyarrow.parquet as pq

from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPImageProcessor

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data/raw/places365"
OUTPUT_DIR = BASE_DIR / "artifacts/embeddings"
METRICS_DIR = BASE_DIR / "artifacts/metrics"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

DOWNLOAD_STATUS = METRICS_DIR / "download_progress.json"
EXTRACTION_STATUS = METRICS_DIR / "extraction_progress.json"

MODEL_NAME = "openai/clip-vit-base-patch32"
DATASET_REVISION = "2bcb4953a4cd2081ace0c81c97081891551128a2"

BATCH_SIZE = 64
CHUNK_SIZE = 2048
WAIT_SECONDS = 30

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("=" * 60)
print("VISORA - AUTOMATED FEATURE EXTRACTION")
print("=" * 60)

print("Device:", device)
print("Model:", MODEL_NAME)
print("Batch size:", BATCH_SIZE)
print("Checkpoint size:", CHUNK_SIZE)

processor = CLIPImageProcessor.from_pretrained(
    MODEL_NAME,
    local_files_only=True
)

model = CLIPModel.from_pretrained(
    MODEL_NAME,
    local_files_only=True
).to(device)

model.eval()

model_revision = getattr(
    model.config, "_commit_hash", None
) or "cached-local"

print("CLIP loaded successfully.")
print("Model revision:", model_revision)


def save_json(path, content):
    temporary = path.with_suffix(".tmp")

    with open(temporary, "w") as f:
        json.dump(content, f, indent=4)

    temporary.replace(path)


def load_download_status():
    if not DOWNLOAD_STATUS.exists():
        return None

    with open(DOWNLOAD_STATUS) as f:
        status = json.load(f)

    if status["revision"] != DATASET_REVISION:
        raise RuntimeError("Dataset revision mismatch.")

    return status


@torch.inference_mode()
def extract_features(images):

    inputs = processor(
        images=images,
        return_tensors="pt"
    )

    pixels = inputs["pixel_values"].to(device)

    outputs = model.vision_model(
        pixel_values=pixels
    )

    features = model.visual_projection(
        outputs.pooler_output
    )

    features = torch.nn.functional.normalize(
        features,
        dim=-1
    )

    features = features.cpu().numpy().astype(np.float32)

    if features.shape != (len(images), 512):
        raise RuntimeError("Unexpected embedding shape.")

    if not np.isfinite(features).all():
        raise RuntimeError("Invalid embedding values.")

    return features


def valid_checkpoint(path, expected_rows):

    if not path.exists():
        return False

    try:
        with np.load(path, allow_pickle=False) as data:

            n = len(data["labels"])

            return (
                data["features"].shape == (n, 512)
                and len(data["hashes"]) == n
                and len(data["row_ids"]) == n
                and int(data["input_rows"]) == expected_rows
                and n + len(data["bad_rows"]) == expected_rows
                and str(data["model_revision"]) == model_revision
                and str(data["dataset_revision"]) == DATASET_REVISION
            )

    except Exception:
        return False


def process_file(filename):

    path = DATA_DIR / filename
    parquet = pq.ParquetFile(path)

    shard_name = path.stem
    shard_dir = OUTPUT_DIR / shard_name
    shard_dir.mkdir(parents=True, exist_ok=True)

    total_rows = parquet.metadata.num_rows

    print("\n" + "=" * 60)
    print("Processing:", shard_name)
    print("Total images:", total_rows)
    print("=" * 60)

    total_valid = 0
    total_invalid = 0
    row_offset = 0

    start = time.time()

    progress = tqdm(
        total=total_rows,
        unit="images"
    )

    for chunk_id, batch in enumerate(
        parquet.iter_batches(
            batch_size=CHUNK_SIZE,
            columns=["image", "label"]
        )
    ):

        output = shard_dir / f"chunk_{chunk_id:04d}.npz"

        if valid_checkpoint(output, batch.num_rows):

            with np.load(output, allow_pickle=False) as saved:
                total_valid += len(saved["labels"])
                total_invalid += len(saved["bad_rows"])

            row_offset += batch.num_rows
            progress.update(batch.num_rows)
            continue

        rows = batch.to_pylist()

        features_list = []
        labels = []
        hashes = []
        row_ids = []
        bad_rows = []

        images = []

        for index, row in enumerate(rows):

            row_id = row_offset + index

            try:
                label = int(row["label"])

                if not 0 <= label < 365:
                    raise ValueError("Invalid class label")

                raw = row["image"]["bytes"]

                with Image.open(io.BytesIO(raw)) as img:
                    image = img.convert("RGB")

                digest = hashlib.sha256(
                    image.tobytes()
                ).hexdigest()

            except (OSError, ValueError, TypeError, KeyError):
                bad_rows.append(row_id)
                continue

            images.append(image)
            labels.append(label)
            hashes.append(digest)
            row_ids.append(row_id)

            if len(images) == BATCH_SIZE:
                features_list.append(
                    extract_features(images)
                )
                images.clear()

        if images:
            features_list.append(
                extract_features(images)
            )
            images.clear()

        if features_list:
            features = np.concatenate(
                features_list,
                axis=0
            )
        else:
            features = np.empty((0, 512), dtype=np.float32)

        assert len(features) == len(labels)

        temporary = output.with_suffix(".tmp")

        with open(temporary, "wb") as f:
            np.savez(
                f,
                features=features,
                labels=np.asarray(labels, dtype=np.int16),
                hashes=np.asarray(hashes, dtype="S64"),
                row_ids=np.asarray(row_ids, dtype=np.int32),
                bad_rows=np.asarray(bad_rows, dtype=np.int32),
                input_rows=batch.num_rows,
                dataset_revision=DATASET_REVISION,
                model_revision=model_revision
            )

        temporary.replace(output)

        total_valid += len(labels)
        total_invalid += len(bad_rows)
        row_offset += batch.num_rows

        progress.update(batch.num_rows)

        progress.set_postfix(
            valid=total_valid,
            corrupted=total_invalid
        )

        save_json(
            EXTRACTION_STATUS,
            {
                "current_file": filename,
                "processed_rows": row_offset,
                "total_rows": total_rows,
                "valid_images": total_valid,
                "invalid_images": total_invalid,
                "last_checkpoint": chunk_id,
                "model": MODEL_NAME,
                "device": str(device)
            }
        )

        del features, features_list, rows

    progress.close()

    if total_valid + total_invalid != total_rows:
        raise RuntimeError("Row count mismatch.")

    elapsed = time.time() - start

    summary = {
        "filename": filename,
        "total_rows": total_rows,
        "valid_images": total_valid,
        "invalid_images": total_invalid,
        "embedding_dimensions": 512,
        "model": MODEL_NAME,
        "model_revision": model_revision,
        "dataset_revision": DATASET_REVISION,
        "last_run_seconds": round(elapsed, 2)
    }

    save_json(shard_dir / "summary.json", summary)

    print("\nFILE COMPLETED")
    print("Valid images:", total_valid)
    print("Corrupted images:", total_invalid)
    print("Elapsed minutes:", round(elapsed / 60, 2))

    gc.collect()

    if device.type == "mps":
        torch.mps.empty_cache()

    return summary


processed = set()

while True:

    status = load_download_status()

    if status is None:
        print("Waiting for download status...")
        time.sleep(WAIT_SECONDS)
        continue

    completed = status["completed"]

    pending = [
        name for name in completed
        if name not in processed
    ]

    for filename in pending:

        process_file(filename)

        processed.add(filename)

        print(
            f"\nProcessed dataset files: "
            f"{len(processed)}/{status['total_files']}"
        )

    if len(processed) == status["total_files"]:
        print("\nALL DATASET FILES PROCESSED")
        break

    if len(completed) + len(status["failed_files"]) == status["total_files"]:
        if status["failed_files"]:
            print("\nSome downloads failed.")
            print("Restart downloader to recover missing files.")
            break

    print("\nWaiting for additional downloaded files...")
    time.sleep(WAIT_SECONDS)

print("\nVISORA EXTRACTION SESSION FINISHED")
