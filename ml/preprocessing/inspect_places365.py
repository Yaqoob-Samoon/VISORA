from huggingface_hub import hf_hub_download
from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq
import time
import json

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "places365"
METRICS_DIR = BASE_DIR / "artifacts" / "metrics"

DATA_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

DATASET_ID = "ljnlonoljpiljm/places365-256px"
REVISION = "2bcb4953a4cd2081ace0c81c97081891551128a2"
FILE_NAME = "data/train-00000-of-00039.parquet"

print("=" * 60)
print("VISORA - PLACES365 STRUCTURE ANALYSIS")
print("=" * 60)

print("\nDownloading first dataset shard...")

start = time.time()

file_path = hf_hub_download(
    repo_id=DATASET_ID,
    filename=FILE_NAME,
    repo_type="dataset",
    revision=REVISION,
    local_dir=DATA_DIR
)

duration = time.time() - start

size_mb = Path(file_path).stat().st_size / 1024**2

print("\nFILE INFORMATION")
print("File size:", round(size_mb, 2), "MiB")
print("Download time:", round(duration, 2), "seconds")

parquet = pq.ParquetFile(file_path)

print("\nDATASET STRUCTURE")
print("Total images:", parquet.metadata.num_rows)
print("Row groups:", parquet.metadata.num_row_groups)
print("Columns:", parquet.schema_arrow.names)

labels = parquet.read(
    columns=["label"]
).column("label").to_pylist()

counts = Counter(labels)

print("\nCLASS DISTRIBUTION")
print("Unique classes:", len(counts))
print("Minimum images per represented class:", min(counts.values()))
print("Maximum images per class:", max(counts.values()))
print("Average images per represented class:",
      round(len(labels) / len(counts), 2))

print("\nTOP 15 CLASSES")

for label, count in counts.most_common(15):
    print(f"Class {label}: {count} images")

print("\nFIRST 30 LABELS")
print(labels[:30])

results = {
    "dataset": DATASET_ID,
    "revision": REVISION,
    "filename": FILE_NAME,
    "total_images": len(labels),
    "unique_classes": len(counts),
    "file_size_mb": round(size_mb, 2),
    "download_seconds": round(duration, 2),
    "class_distribution": dict(counts)
}

output_file = METRICS_DIR / "dataset_inspection.json"

with open(output_file, "w") as f:
    json.dump(results, f, indent=4)

print("\nResults saved:", output_file)
print("\nDATASET INSPECTION COMPLETED")
print("=" * 60)
