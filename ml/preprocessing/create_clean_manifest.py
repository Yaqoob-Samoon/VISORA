from pathlib import Path
import numpy as np
import json
import time

BASE_DIR = Path(__file__).resolve().parents[2]

EMBEDDINGS_DIR = BASE_DIR / "artifacts/embeddings"
METRICS_DIR = BASE_DIR / "artifacts/metrics"
OUTPUT_DIR = BASE_DIR / "data/processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("VISORA - CLEAN DATASET MANIFEST")
print("=" * 60)

start = time.time()

folders = sorted([
    folder for folder in EMBEDDINGS_DIR.iterdir()
    if folder.is_dir()
    and (folder / "summary.json").exists()
])

if not folders:
    raise SystemExit("No completed embedding shards.")

expected = {
    f"train-{i:05d}-of-00039"
    for i in range(39)
}

observed = {folder.name for folder in folders}

if not observed.issubset(expected):
    raise ValueError("Unexpected embedding directory.")

stage = "final" if observed == expected else "partial"

print("Completed shards:", len(folders))
print("Processing stage:", stage)

all_hashes = []
all_labels = []
all_shards = []
all_chunks = []
all_positions = []
all_rows = []

source_rows = 0
invalid_rows = 0

for folder in folders:

    shard_id = int(folder.name.split("-")[1])

    print("Reading:", folder.name)

    with open(folder / "summary.json") as f:
        summary = json.load(f)

    source_rows += summary["total_rows"]
    invalid_rows += summary["invalid_images"]

    folder_count = 0

    for file in sorted(folder.glob("chunk_*.npz")):

        chunk_id = int(file.stem.split("_")[1])

        with np.load(file, allow_pickle=False) as data:

            hashes = data["hashes"]
            labels = data["labels"]
            rows = data["row_ids"]

            n = len(labels)

            if not (len(hashes) == len(rows) == n):
                raise ValueError(f"Length mismatch: {file}")

            if np.any((labels < 0) | (labels >= 365)):
                raise ValueError(f"Invalid labels: {file}")

            if np.any(np.char.str_len(hashes) != 64):
                raise ValueError(f"Invalid hashes: {file}")

            all_hashes.append(hashes)
            all_labels.append(labels)

            all_shards.append(
                np.full(n, shard_id, dtype=np.int16)
            )

            all_chunks.append(
                np.full(n, chunk_id, dtype=np.int16)
            )

            all_positions.append(
                np.arange(n, dtype=np.int32)
            )

            all_rows.append(rows)

            folder_count += n

    if folder_count != summary["valid_images"]:
        raise ValueError(
            f"Shard count mismatch: {folder.name}"
        )

hashes = np.concatenate(all_hashes)
labels = np.concatenate(all_labels)
shards = np.concatenate(all_shards)
chunks = np.concatenate(all_chunks)
positions = np.concatenate(all_positions)
rows = np.concatenate(all_rows)

del all_hashes, all_labels, all_shards
del all_chunks, all_positions, all_rows

total = len(labels)

if total + invalid_rows != source_rows:
    raise ValueError("Source row accounting mismatch.")

if stage == "final" and source_rows != 1803460:
    raise ValueError("Full dataset count mismatch.")

print("\nTotal valid embeddings:", total)

print("Identifying duplicate groups...")

order = np.argsort(hashes, kind="stable")
sorted_hashes = hashes[order]

starts = np.r_[
    0,
    np.flatnonzero(
        sorted_hashes[1:] != sorted_hashes[:-1]
    ) + 1
]

ends = np.r_[starts[1:], total]

duplicate_groups = np.flatnonzero(
    (ends - starts) > 1
)

# 0 = retain
# 1 = redundant exact duplicate
# 2 = conflicting labels

reason = np.zeros(total, dtype=np.uint8)

for group in duplicate_groups:

    indices = order[starts[group]:ends[group]]
    group_labels = np.unique(labels[indices])

    if len(group_labels) == 1:
        reason[indices[1:]] = 1
    else:
        reason[indices] = 2

keep = reason == 0

redundant = int(np.sum(reason == 1))
conflicting = int(np.sum(reason == 2))
clean_count = int(np.sum(keep))

if len(np.unique(hashes[keep])) != clean_count:
    raise ValueError("Duplicate removal failed.")

assert clean_count + redundant + conflicting == total

print("\nCreating clean manifest...")

output = OUTPUT_DIR / f"clean_manifest_{stage}.npz"

temporary = output.with_suffix(".tmp")

with open(temporary, "wb") as f:

    np.savez(
        f,
        shard_ids=shards[keep],
        chunk_ids=chunks[keep],
        positions=positions[keep],
        row_ids=rows[keep],
        labels=labels[keep],
        hashes=hashes[keep]
    )

temporary.replace(output)

excluded = OUTPUT_DIR / f"excluded_samples_{stage}.npz"

np.savez(
    excluded,
    shard_ids=shards[~keep],
    chunk_ids=chunks[~keep],
    positions=positions[~keep],
    row_ids=rows[~keep],
    labels=labels[~keep],
    hashes=hashes[~keep],
    reason=reason[~keep]
)

results = {
    "stage": stage,
    "completed_shards": len(folders),
    "source_rows": source_rows,
    "invalid_source_rows": invalid_rows,
    "valid_embeddings": total,
    "redundant_duplicates_removed": redundant,
    "conflicting_samples_quarantined": conflicting,
    "clean_samples": clean_count,
    "remaining_classes": int(
        len(np.unique(labels[keep]))
    ),
    "retention_percentage": round(
        clean_count / total * 100, 5
    ),
    "processing_seconds": round(
        time.time() - start, 2
    )
}

with open(
    METRICS_DIR / f"cleaning_report_{stage}.json",
    "w"
) as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 60)
print("DATA CLEANING REPORT")
print("=" * 60)

for key, value in results.items():
    print(f"{key}: {value}")

print("\nClean manifest:", output)
print("Excluded samples:", excluded)
print("Original embeddings unchanged.")

if stage == "partial":
    print("\nPREVIEW ONLY")
    print("Do not train on this partial manifest.")
    print("Regenerate after all 39 shards complete.")

print("\nMANIFEST GENERATION COMPLETED")
