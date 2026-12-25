from pathlib import Path
import numpy as np
import json
import time

BASE_DIR = Path(__file__).resolve().parents[2]

EMBEDDINGS_DIR = BASE_DIR / "artifacts/embeddings"
METRICS_DIR = BASE_DIR / "artifacts/metrics"

METRICS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("VISORA - GLOBAL DUPLICATE AUDIT")
print("=" * 60)

start = time.time()

folders = sorted([
    folder for folder in EMBEDDINGS_DIR.iterdir()
    if folder.is_dir()
    and (folder / "summary.json").exists()
])

if not folders:
    raise SystemExit("No completed shards available.")

print("Completed shards:", len(folders))

all_hashes = []
all_labels = []

for index, folder in enumerate(folders, start=1):

    print(
        f"Reading {index}/{len(folders)}:",
        folder.name
    )

    files = sorted(folder.glob("chunk_*.npz"))

    folder_rows = 0

    for file in files:

        with np.load(file, allow_pickle=False) as data:

            hashes = data["hashes"]
            labels = data["labels"]

            if len(hashes) != len(labels):
                raise ValueError("Hash and label mismatch")

            all_hashes.append(hashes)
            all_labels.append(labels)

            folder_rows += len(labels)

    with open(folder / "summary.json") as f:
        summary = json.load(f)

    if folder_rows != summary["valid_images"]:
        raise ValueError("Shard row count mismatch")

hashes = np.concatenate(all_hashes)
labels = np.concatenate(all_labels)

del all_hashes, all_labels

print("\nAnalyzing duplicate groups...")

order = np.argsort(hashes, kind="stable")

sorted_hashes = hashes[order]
sorted_labels = labels[order]

boundaries = np.flatnonzero(
    sorted_hashes[1:] != sorted_hashes[:-1]
) + 1

starts = np.concatenate(([0], boundaries))
ends = np.concatenate((boundaries, [len(hashes)]))

sizes = ends - starts

duplicate_groups = np.flatnonzero(sizes > 1)

same_label_groups = 0
conflicting_groups = 0

redundant_copies = 0
conflicting_images = 0

conflict_examples = []

for group in duplicate_groups:

    start_index = starts[group]
    end_index = ends[group]

    group_labels = np.unique(
        sorted_labels[start_index:end_index]
    )

    group_size = int(sizes[group])

    if len(group_labels) == 1:

        same_label_groups += 1
        redundant_copies += group_size - 1

    else:

        conflicting_groups += 1
        conflicting_images += group_size

        if len(conflict_examples) < 30:

            conflict_examples.append({
                "hash": sorted_hashes[
                    start_index
                ].decode(),
                "labels": group_labels.tolist(),
                "occurrences": group_size
            })

total = len(hashes)

unique_hashes = len(starts)

duplicate_occurrences = total - unique_hashes

clean_samples = (
    total
    - redundant_copies
    - conflicting_images
)

stage = "final" if len(folders) == 39 else "partial"

results = {
    "analysis_stage": stage,
    "completed_shards": len(folders),
    "total_images": total,
    "unique_hashes": unique_hashes,
    "duplicate_groups": len(duplicate_groups),
    "duplicate_occurrences": duplicate_occurrences,
    "same_label_duplicate_groups": same_label_groups,
    "redundant_copies": redundant_copies,
    "conflicting_label_groups": conflicting_groups,
    "conflicting_images": conflicting_images,
    "estimated_clean_samples": clean_samples,
    "duplicate_percentage": round(
        duplicate_occurrences / total * 100, 5
    ),
    "processing_seconds": round(
        time.time() - start, 2
    )
}

print("\n" + "=" * 60)
print("DUPLICATE AUDIT REPORT")
print("=" * 60)

for key, value in results.items():
    print(f"{key}: {value}")

with open(
    METRICS_DIR / f"duplicate_audit_{stage}.json", "w"
) as f:
    json.dump(results, f, indent=4)

with open(
    METRICS_DIR / f"label_conflicts_{stage}.json", "w"
) as f:
    json.dump(conflict_examples, f, indent=4)

if conflict_examples:
    print("\nSample conflicting labels:")

    for example in conflict_examples[:5]:
        print(
            "Labels:", example["labels"],
            "| Occurrences:", example["occurrences"]
        )

print("\nOriginal embeddings remain unchanged.")

if stage == "partial":
    print("Repeat after all 39 shards complete.")

print("\nDUPLICATE AUDIT COMPLETED")
