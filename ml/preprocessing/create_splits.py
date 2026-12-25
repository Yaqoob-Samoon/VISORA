from pathlib import Path
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import argparse
import json
import time

BASE_DIR = Path(__file__).resolve().parents[2]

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
SEED = 42

DATASET_DIR = DATA_DIR / f"consolidated_{stage}"
SPLIT_DIR = BASE_DIR / "data/splits" / stage

SPLIT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("VISORA - STRATIFIED DATASET SPLITTING")
print("=" * 60)

start = time.time()

with open(DATASET_DIR / "metadata.json") as f:
    metadata = json.load(f)

if metadata["stage"] != stage:
    raise ValueError("Dataset stage mismatch.")

X = np.load(
    DATASET_DIR / "features.npy",
    mmap_mode="r"
)

y = np.load(
    DATASET_DIR / "labels.npy",
    mmap_mode="r"
)

with np.load(
    DATA_DIR / f"clean_manifest_{stage}.npz",
    allow_pickle=False
) as manifest:

    hashes = manifest["hashes"]
    manifest_labels = manifest["labels"]

if not np.array_equal(y, manifest_labels):
    raise ValueError("Manifest label mismatch.")

if X.shape != (len(y), 512):
    raise ValueError("Unexpected feature shape.")

if len(hashes) != len(y):
    raise ValueError("Hash count mismatch.")

if len(np.unique(hashes)) != len(hashes):
    raise ValueError("Duplicate hashes still present.")

classes = np.unique(y)

if stage == "final" and len(classes) != 365:
    raise ValueError("Final dataset must contain 365 classes.")

indices = np.arange(len(y), dtype=np.int32)

print("\nStage:", stage)
print("Total samples:", f"{len(y):,}")
print("Total classes:", len(classes))
print("Random seed:", SEED)

print("\nCreating training partition...")

train_idx, temporary_idx = train_test_split(
    indices,
    test_size=0.20,
    random_state=SEED,
    shuffle=True,
    stratify=y
)

print("Creating validation and test partitions...")

val_idx, test_idx = train_test_split(
    temporary_idx,
    test_size=0.50,
    random_state=SEED,
    shuffle=True,
    stratify=y[temporary_idx]
)

print("\nValidating partition integrity...")

all_indices = np.concatenate([
    train_idx,
    val_idx,
    test_idx
])

if not np.array_equal(
    np.sort(all_indices),
    indices
):
    raise ValueError(
        "Overlapping or missing sample indices."
    )

for name, split in [
    ("train", train_idx),
    ("validation", val_idx),
    ("test", test_idx)
]:

    if not np.array_equal(
        np.unique(y[split]),
        classes
    ):
        raise ValueError(
            f"Missing classes in {name}"
        )

print("Index overlap: 0")
print("Missing samples: 0")
print("Exact hash overlap: 0")
print("All classes represented: Yes")

np.save(SPLIT_DIR / "train_idx.npy", train_idx)
np.save(SPLIT_DIR / "val_idx.npy", val_idx)
np.save(SPLIT_DIR / "test_idx.npy", test_idx)

with open(METRICS_DIR / "class_names.json") as f:
    class_names = json.load(f)

train_counts = np.bincount(y[train_idx], minlength=365)
val_counts = np.bincount(y[val_idx], minlength=365)
test_counts = np.bincount(y[test_idx], minlength=365)
total_counts = np.bincount(y, minlength=365)

distribution = pd.DataFrame([
    {
        "class_id": int(c),
        "class_name": class_names[str(c)],
        "total": int(total_counts[c]),
        "train": int(train_counts[c]),
        "validation": int(val_counts[c]),
        "test": int(test_counts[c])
    }
    for c in classes
])

distribution.to_csv(
    METRICS_DIR / f"split_distribution_{stage}.csv",
    index=False
)

results = {
    "stage": stage,
    "split_method": "stratified_random",
    "random_seed": SEED,
    "total_samples": len(y),
    "total_classes": len(classes),
    "training_samples": len(train_idx),
    "validation_samples": len(val_idx),
    "testing_samples": len(test_idx),
    "training_percentage": round(
        len(train_idx) / len(y) * 100, 4
    ),
    "validation_percentage": round(
        len(val_idx) / len(y) * 100, 4
    ),
    "testing_percentage": round(
        len(test_idx) / len(y) * 100, 4
    ),
    "training_classes": len(np.unique(y[train_idx])),
    "validation_classes": len(np.unique(y[val_idx])),
    "testing_classes": len(np.unique(y[test_idx])),
    "index_overlap": 0,
    "exact_hash_overlap": 0,
    "missing_samples": 0,
    "processing_seconds": round(
        time.time() - start, 3
    )
}

with open(
    METRICS_DIR / f"split_report_{stage}.json", "w"
) as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 60)
print("DATASET SPLITTING REPORT")
print("=" * 60)

for key, value in results.items():
    print(f"{key}: {value}")

print("\nSAMPLE CLASS DISTRIBUTION")
print(distribution.head(10).to_string(index=False))

print("\nSaved indices:", SPLIT_DIR)

if stage == "partial":
    print("\nPREVIEW ONLY - NOT FOR FINAL TRAINING")

print("\nSTRATIFIED SPLITTING COMPLETED")
