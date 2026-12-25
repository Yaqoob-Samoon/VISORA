from pathlib import Path
import numpy as np
import json
from collections import Counter

BASE_DIR = Path(__file__).resolve().parents[2]

EMBEDDINGS_DIR = BASE_DIR / "artifacts/embeddings"
METRICS_DIR = BASE_DIR / "artifacts/metrics"

print("=" * 60)
print("VISORA - EMBEDDING QUALITY VERIFICATION")
print("=" * 60)

folders = sorted([
    folder for folder in EMBEDDINGS_DIR.iterdir()
    if folder.is_dir()
    and (folder / "summary.json").exists()
])

if not folders:
    raise SystemExit("No completed embedding files yet.")

total_images = 0
total_nan = 0
total_inf = 0
invalid_labels = 0
invalid_norms = 0
invalid_hashes = 0
total_bytes = 0

hashes = set()
duplicates = 0

class_counts = Counter()

minimum_norm = float("inf")
maximum_norm = 0.0

for folder in folders:

    print("\nChecking:", folder.name)

    chunks = sorted(folder.glob("chunk_*.npz"))

    folder_images = 0

    for chunk in chunks:

        with np.load(chunk, allow_pickle=False) as data:

            features = data["features"]
            labels = data["labels"]
            image_hashes = data["hashes"]

            assert features.ndim == 2
            assert features.shape[1] == 512
            assert features.dtype == np.float32

            assert len(features) == len(labels)
            assert len(features) == len(image_hashes)

            total_nan += int(np.isnan(features).sum())
            total_inf += int(np.isinf(features).sum())

            invalid_labels += int(
                ((labels < 0) | (labels >= 365)).sum()
            )

            if len(features):

                norms = np.linalg.norm(features, axis=1)

                minimum_norm = min(
                    minimum_norm,
                    float(norms.min())
                )

                maximum_norm = max(
                    maximum_norm,
                    float(norms.max())
                )

                invalid_norms += int(
                    (~np.isclose(norms, 1.0, atol=1e-4)).sum()
                )

            for image_hash in image_hashes:
                h = bytes(image_hash)

                if len(h) != 64:
                    invalid_hashes += 1
                    continue

                if h in hashes:
                    duplicates += 1
                else:
                    hashes.add(h)

            class_counts.update(labels.tolist())

            total_images += len(labels)
            folder_images += len(labels)

            total_bytes += chunk.stat().st_size

    with open(folder / "summary.json") as f:
        summary = json.load(f)

    assert folder_images == summary["valid_images"]

    print("Verified images:", folder_images)

results = {
    "completed_shards": len(folders),
    "total_embeddings": total_images,
    "embedding_dimensions": 512,
    "precision": "float32",
    "represented_classes": len(class_counts),
    "nan_values": total_nan,
    "infinite_values": total_inf,
    "invalid_labels": invalid_labels,
    "invalid_hashes": invalid_hashes,
    "invalid_normalizations": invalid_norms,
    "minimum_norm": round(minimum_norm, 6),
    "maximum_norm": round(maximum_norm, 6),
    "unique_image_hashes": len(hashes),
    "exact_duplicate_occurrences": duplicates,
    "duplicate_percentage": round(
        duplicates / max(total_images, 1) * 100, 5
    ),
    "embedding_storage_gib": round(
        total_bytes / 1024**3, 4
    )
}

print("\n" + "=" * 60)
print("QUALITY REPORT")
print("=" * 60)

for key, value in results.items():
    print(f"{key}: {value}")

stage = "final" if len(folders) == 39 else "partial"

with open(
    METRICS_DIR / f"embedding_quality_{stage}.json", "w"
) as f:
    json.dump(results, f, indent=4)

if (
    total_nan == 0
    and total_inf == 0
    and invalid_labels == 0
    and invalid_hashes == 0
    and invalid_norms == 0
    and total_images > 0
):
    print("\nEMBEDDING QUALITY CHECK PASSED")
else:
    print("\nWARNING: QUALITY ISSUES DETECTED")

print("\nReport saved successfully.")
