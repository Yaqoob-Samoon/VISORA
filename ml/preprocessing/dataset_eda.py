from pathlib import Path
from collections import Counter
import json
import io

import pandas as pd
import numpy as np
import pyarrow.parquet as pq

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data/raw/places365"
METRICS_DIR = BASE_DIR / "artifacts/metrics"
PLOTS_DIR = BASE_DIR / "artifacts/plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("VISORA - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

with open(METRICS_DIR / "class_names.json") as f:
    class_names = json.load(f)

with open(METRICS_DIR / "download_progress.json") as f:
    progress = json.load(f)

files = progress["completed"]

if not files:
    raise RuntimeError("No completed dataset files found.")

print("\nCompleted files:", len(files))
print("Total dataset files:", progress["total_files"])

complete = len(files) == progress["total_files"]
stage = "final" if complete else "partial"

print("Analysis stage:", stage)

counts = Counter()
samples = {}
total_images = 0
total_bytes = 0

for index, filename in enumerate(files, start=1):

    path = DATA_DIR / filename

    print(f"Analyzing {index}/{len(files)}: {path.name}")

    parquet = pq.ParquetFile(path)

    labels = parquet.read(
        columns=["label"]
    ).column("label").to_pylist()

    if any(label not in range(365) for label in labels):
        raise ValueError("Invalid class label detected")

    counts.update(labels)

    total_images += len(labels)
    total_bytes += path.stat().st_size

    if len(samples) < 20:

        for batch in parquet.iter_batches(
            batch_size=64,
            columns=["image", "label"]
        ):

            for row in batch.to_pylist():

                label = row["label"]

                if label in samples:
                    continue

                try:
                    with Image.open(
                        io.BytesIO(row["image"]["bytes"])
                    ) as image:

                        samples[label] = image.convert("RGB")

                except (OSError, TypeError, KeyError):
                    continue

                if len(samples) >= 20:
                    break

            if len(samples) >= 20:
                break

df = pd.DataFrame([
    {
        "class_id": i,
        "class_name": class_names[str(i)],
        "image_count": counts.get(i, 0)
    }
    for i in range(365)
])

represented = df[df["image_count"] > 0].copy()

df["percentage"] = (
    df["image_count"] / total_images * 100
).round(4)

df.to_csv(
    METRICS_DIR / f"class_distribution_{stage}.csv",
    index=False
)

minimum = int(represented["image_count"].min())
maximum = int(represented["image_count"].max())
average = float(represented["image_count"].mean())
median = float(represented["image_count"].median())

statistics = {
    "dataset": "Places365",
    "analysis_stage": stage,
    "completed_files": len(files),
    "total_files": progress["total_files"],
    "total_images": total_images,
    "represented_classes": len(represented),
    "total_target_classes": 365,
    "minimum_class_size": minimum,
    "maximum_class_size": maximum,
    "mean_class_size": round(average, 2),
    "median_class_size": round(median, 2),
    "observed_imbalance_ratio": round(maximum / minimum, 3),
    "dataset_size_gib": round(total_bytes / 1024**3, 3)
}

with open(
    METRICS_DIR / f"dataset_statistics_{stage}.json", "w"
) as f:
    json.dump(statistics, f, indent=4)

print("\n" + "=" * 60)
print("DATASET STATISTICS")
print("=" * 60)

for key, value in statistics.items():
    print(f"{key}: {value}")

print("\nTOP 10 REPRESENTED CLASSES")
print(
    represented.nlargest(
        10, "image_count"
    ).to_string(index=False)
)

print("\nBOTTOM 10 REPRESENTED CLASSES")
print(
    represented.nsmallest(
        10, "image_count"
    ).to_string(index=False)
)

sns.set_theme(style="whitegrid")

# Plot 1: Most represented categories

top = represented.nlargest(20, "image_count")
top = top.sort_values("image_count")

fig, ax = plt.subplots(figsize=(13, 9))

bars = ax.barh(
    top["class_name"],
    top["image_count"],
    color="#2563EB"
)

ax.bar_label(bars, padding=4)

ax.set_title(
    f"VISORA | Top 20 Scene Categories ({stage})",
    fontsize=17,
    fontweight="bold",
    pad=20
)

ax.set_xlabel("Number of images")
ax.set_ylabel("Scene category")
ax.margins(x=0.15)

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / f"top_categories_{stage}.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# Plot 2: All class counts

fig, ax = plt.subplots(figsize=(16, 6))

ax.bar(
    df["class_id"],
    df["image_count"],
    color="#0D9488",
    width=0.9
)

ax.set_title(
    f"VISORA | Distribution Across 365 Classes ({stage})",
    fontsize=17,
    fontweight="bold"
)

ax.set_xlabel("Class ID")
ax.set_ylabel("Number of images")

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / f"all_classes_{stage}.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# Plot 3: Distribution of class sizes

fig, ax = plt.subplots(figsize=(12, 6))

sns.histplot(
    data=represented,
    x="image_count",
    bins=25,
    color="#7C3AED",
    ax=ax
)

ax.axvline(
    average,
    color="#DC2626",
    linestyle="--",
    label=f"Mean: {average:.1f}"
)

ax.set_title(
    f"VISORA | Class Size Distribution ({stage})",
    fontsize=17,
    fontweight="bold"
)

ax.set_xlabel("Images per represented class")
ax.set_ylabel("Number of classes")
ax.legend()

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / f"class_balance_{stage}.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# Plot 4: Sample images

fig, axes = plt.subplots(4, 5, figsize=(16, 13))

for ax in axes.flat:
    ax.axis("off")

for ax, (label, image) in zip(axes.flat, samples.items()):

    ax.imshow(image)

    ax.set_title(
        class_names[str(label)].title(),
        fontsize=10,
        fontweight="bold"
    )

fig.suptitle(
    "VISORA | Places365 Sample Images",
    fontsize=19,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig(
    PLOTS_DIR / f"sample_images_{stage}.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nVisualizations saved in artifacts/plots/")
print("Statistics saved in artifacts/metrics/")

if not complete:
    print("\nPARTIAL ANALYSIS ONLY")
    print("Run again after all 39 downloads complete.")

print("\nEDA COMPLETED SUCCESSFULLY")
