from pathlib import Path
import numpy as np
import argparse
import json
import time
import shutil
import os
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parents[2]

EMBEDDINGS_DIR = BASE_DIR / "artifacts/embeddings"
DATA_DIR = BASE_DIR / "data/processed"
METRICS_DIR = BASE_DIR / "artifacts/metrics"

parser = argparse.ArgumentParser()

parser.add_argument(
    "--stage",
    choices=["partial", "final"],
    default="partial"
)

args = parser.parse_args()

stage = args.stage

MANIFEST = DATA_DIR / f"clean_manifest_{stage}.npz"

OUTPUT_DIR = DATA_DIR / f"consolidated_{stage}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("VISORA - EMBEDDING CONSOLIDATION")
print("=" * 60)

if not MANIFEST.exists():
    raise FileNotFoundError(
        f"Manifest not found: {MANIFEST}"
    )

start = time.time()

with np.load(MANIFEST, allow_pickle=False) as data:

    shard_ids = data["shard_ids"]
    chunk_ids = data["chunk_ids"]
    positions = data["positions"]
    row_ids = data["row_ids"]
    labels = data["labels"]
    hashes = data["hashes"]

total = len(labels)

if total == 0:
    raise ValueError("Empty manifest")

if not all(
    len(array) == total
    for array in [
        shard_ids, chunk_ids, positions, row_ids, hashes
    ]
):
    raise ValueError("Manifest length mismatch")

if stage == "final":

    if set(shard_ids.tolist()) != set(range(39)):
        raise ValueError("Missing dataset shards")

    if set(labels.tolist()) != set(range(365)):
        raise ValueError("Missing scene categories")

    quality_path = METRICS_DIR / "embedding_quality_final.json"

    if not quality_path.exists():
        raise RuntimeError(
            "Run final embedding verification first."
        )

    with open(quality_path) as f:
        quality = json.load(f)

    for key in [
        "nan_values",
        "infinite_values",
        "invalid_labels",
        "invalid_hashes",
        "invalid_normalizations"
    ]:
        if quality[key] != 0:
            raise RuntimeError(
                f"Embedding quality issue: {key}"
            )

required_bytes = total * (512 * 4 + 2)

free_bytes = shutil.disk_usage(OUTPUT_DIR).free

if free_bytes < required_bytes + 1024**3:
    raise RuntimeError("Not enough free storage.")

print("\nStage:", stage)
print("Clean samples:", f"{total:,}")
print("Feature dimensions:", 512)
print("Classes:", len(np.unique(labels)))
print(
    "Expected storage:",
    round(required_bytes / 1024**3, 3),
    "GiB"
)

feature_temp = OUTPUT_DIR / "features.tmp.npy"
label_temp = OUTPUT_DIR / "labels.tmp.npy"

feature_output = OUTPUT_DIR / "features.npy"
label_output = OUTPUT_DIR / "labels.npy"

metadata_path = OUTPUT_DIR / "metadata.json"

metadata_path.unlink(missing_ok=True)

features_map = np.lib.format.open_memmap(
    feature_temp,
    mode="w+",
    dtype=np.float32,
    shape=(total, 512)
)

labels_map = np.lib.format.open_memmap(
    label_temp,
    mode="w+",
    dtype=np.int16,
    shape=(total,)
)

group_keys = (
    shard_ids.astype(np.int64) * 100000
    + chunk_ids.astype(np.int64)
)

if np.any(group_keys[1:] < group_keys[:-1]):
    raise ValueError("Manifest ordering invalid")

boundaries = np.flatnonzero(
    group_keys[1:] != group_keys[:-1]
) + 1

starts = np.r_[0, boundaries]
ends = np.r_[boundaries, total]

processed = 0

with tqdm(total=total, unit="images") as progress:

    for begin, end in zip(starts, ends):

        shard_id = int(shard_ids[begin])
        chunk_id = int(chunk_ids[begin])

        folder = f"train-{shard_id:05d}-of-00039"
        filename = f"chunk_{chunk_id:04d}.npz"

        checkpoint = EMBEDDINGS_DIR / folder / filename

        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)

        selected = positions[begin:end]

        with np.load(
            checkpoint,
            allow_pickle=False
        ) as chunk:

            if np.any(selected < 0):
                raise ValueError("Invalid checkpoint index")

            features = chunk["features"][selected]
            chunk_labels = chunk["labels"][selected]
            chunk_hashes = chunk["hashes"][selected]
            chunk_rows = chunk["row_ids"][selected]

            if features.shape != (end - begin, 512):
                raise ValueError("Feature shape mismatch")

            if features.dtype != np.float32:
                raise ValueError("Unexpected feature precision")

            if not np.isfinite(features).all():
                raise ValueError("Invalid feature values")

            if not np.array_equal(
                chunk_labels,
                labels[begin:end]
            ):
                raise ValueError("Label mismatch")

            if not np.array_equal(
                chunk_hashes,
                hashes[begin:end]
            ):
                raise ValueError("Hash mismatch")

            if not np.array_equal(
                chunk_rows,
                row_ids[begin:end]
            ):
                raise ValueError("Source row mismatch")

            features_map[begin:end] = features
            labels_map[begin:end] = chunk_labels

        processed += end - begin

        progress.update(end - begin)

features_map.flush()
labels_map.flush()

del features_map
del labels_map

if processed != total:
    raise ValueError("Incomplete consolidation")

os.replace(feature_temp, feature_output)
os.replace(label_temp, label_output)

X = np.load(feature_output, mmap_mode="r")
y = np.load(label_output, mmap_mode="r")

assert X.shape == (total, 512)
assert y.shape == (total,)
assert np.array_equal(y, labels)

elapsed = time.time() - start

results = {
    "stage": stage,
    "total_samples": total,
    "feature_dimensions": 512,
    "feature_dtype": str(X.dtype),
    "label_dtype": str(y.dtype),
    "classes": len(np.unique(y)),
    "features_shape": list(X.shape),
    "labels_shape": list(y.shape),
    "storage_gib": round(
        (
            feature_output.stat().st_size
            + label_output.stat().st_size
        ) / 1024**3,
        4
    ),
    "memory_mapping": True,
    "processing_seconds": round(elapsed, 2)
}

with open(metadata_path, "w") as f:
    json.dump(results, f, indent=4)

with open(
    METRICS_DIR / f"consolidation_{stage}.json", "w"
) as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 60)
print("CONSOLIDATION REPORT")
print("=" * 60)

for key, value in results.items():
    print(f"{key}: {value}")

print("\nFeature matrix:", feature_output)
print("Labels:", label_output)

if stage == "partial":
    print("\nPREVIEW ONLY - NOT FOR FINAL TRAINING")

print("\nCONSOLIDATION COMPLETED SUCCESSFULLY")
