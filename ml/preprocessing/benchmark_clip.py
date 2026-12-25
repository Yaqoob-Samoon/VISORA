import time
import json
import io
import torch
import pyarrow.parquet as pq

from pathlib import Path
from PIL import Image
from transformers import CLIPModel, CLIPImageProcessor

BASE_DIR = Path(__file__).resolve().parents[2]

DATASET = (
    BASE_DIR / "data/raw/places365/data/"
    "train-00000-of-00039.parquet"
)

METRICS_DIR = BASE_DIR / "artifacts/metrics"
METRICS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "openai/clip-vit-base-patch32"
SAMPLE_SIZE = 256

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("=" * 60)
print("VISORA - CLIP PERFORMANCE BENCHMARK")
print("=" * 60)

print("\nDevice:", device)
print("Model:", MODEL_NAME)

print("\nDownloading and loading CLIP...")

processor = CLIPImageProcessor.from_pretrained(MODEL_NAME)

model = CLIPModel.from_pretrained(MODEL_NAME)
model = model.to(device)
model.eval()

print("CLIP loaded successfully")

print("\nReading sample images...")

parquet = pq.ParquetFile(DATASET)

images = []

for batch in parquet.iter_batches(
    batch_size=64,
    columns=["image"]
):
    for row in batch.to_pylist():
        image_bytes = row["image"]["bytes"]

        with Image.open(io.BytesIO(image_bytes)) as img:
            images.append(img.convert("RGB"))

        if len(images) >= SAMPLE_SIZE:
            break

    if len(images) >= SAMPLE_SIZE:
        break

print("Sample images:", len(images))


def synchronize():
    if device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def extract_features(batch_images):

    inputs = processor(
        images=batch_images,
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

    return features.cpu()


print("\nWarming up GPU...")

extract_features(images[:8])
synchronize()

results = []

for batch_size in [8, 16, 32, 64]:

    print("\n" + "-" * 50)
    print("Testing batch size:", batch_size)

    try:
        synchronize()

        start = time.perf_counter()

        embeddings = []

        for i in range(0, len(images), batch_size):

            batch = images[i:i + batch_size]

            features = extract_features(batch)

            embeddings.append(features)

        synchronize()

        elapsed = time.perf_counter() - start

        embeddings = torch.cat(embeddings, dim=0)

        assert embeddings.shape == (len(images), 512)
        assert torch.isfinite(embeddings).all()

        speed = len(images) / elapsed

        print("Embedding shape:", tuple(embeddings.shape))
        print("Processing time:", round(elapsed, 2), "seconds")
        print("Images per second:", round(speed, 2))

        print("\nEstimated feature extraction time:")

        estimates = {}

        for count in [
            10000,
            50000,
            100000,
            200000,
            500000,
            1803460
        ]:

            hours = count / speed / 3600

            estimates[str(count)] = round(hours, 3)

            print(
                f"{count:,} images: "
                f"{hours:.2f} hours"
            )

        results.append({
            "batch_size": batch_size,
            "images_per_second": round(speed, 2),
            "elapsed_seconds": round(elapsed, 2),
            "estimated_hours": estimates
        })

        del embeddings

    except RuntimeError as error:
        print("Batch failed:", error)

    finally:
        if device.type == "mps":
            torch.mps.empty_cache()

if not results:
    raise RuntimeError("All benchmark runs failed.")

best = max(
    results,
    key=lambda x: x["images_per_second"]
)

print("\n" + "=" * 60)
print("BEST CONFIGURATION")
print("=" * 60)

print("Best batch size:", best["batch_size"])
print("Best speed:", best["images_per_second"], "images/sec")
print("Embedding dimensions: 512")

output = {
    "model": MODEL_NAME,
    "device": str(device),
    "sample_size": len(images),
    "results": results,
    "best_configuration": best
}

with open(METRICS_DIR / "clip_benchmark.json", "w") as f:
    json.dump(output, f, indent=4)

print("\nBenchmark results saved successfully.")
print("VISORA BENCHMARK COMPLETED")
