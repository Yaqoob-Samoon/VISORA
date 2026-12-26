import time
import cv2
import torch
import numpy as np

from ml.inference.engine import VisoraEngine, ROOT


print("=" * 60)
print("VISORA - MODEL INFERENCE VERIFICATION")
print("=" * 60)

start = time.perf_counter()

engine = VisoraEngine()

print("\nMODEL INFORMATION")

print("Device:", engine.device)
print("Checkpoint epoch:", engine.epoch)
print("Validation macro F1:", engine.validation_f1)
print("Classes:", len(engine.class_names))

print(
    "Loading seconds:",
    round(time.perf_counter() - start, 2)
)

print("\nTEST 1 - VALIDATION EMBEDDINGS")

folder = ROOT / "data/processed/consolidated_final"

features = np.load(
    folder / "features.npy",
    mmap_mode="r"
)

labels = np.load(
    folder / "labels.npy",
    mmap_mode="r"
)

val_idx = np.load(
    ROOT / "data/splits/final/val_idx.npy"
)

rng = np.random.default_rng(42)

indices = rng.choice(
    val_idx,
    size=1000,
    replace=False
)

batch = torch.from_numpy(
    features[indices].copy()
).float()

actual = labels[indices]

predictions = engine.classify_embeddings(batch)

assert len(predictions) == 1000
assert all(len(row) == 5 for row in predictions)

top1 = 0
top5 = 0

for truth, prediction in zip(actual, predictions):

    ids = [
        item["class_id"]
        for item in prediction
    ]

    top1 += int(ids[0] == truth)
    top5 += int(truth in ids)

print("Validation sample size:", len(indices))
print("Sample Top-1:", round(top1 / len(indices) * 100, 2), "%")
print("Sample Top-5:", round(top5 / len(indices) * 100, 2), "%")

print("\nFIRST 10 PREDICTIONS")

for i in range(10):

    truth = engine.class_names[str(int(actual[i]))]

    predicted = predictions[i][0]

    print(
        f"Actual: {truth:25s} "
        f"Predicted: {predicted['class_name']:25s} "
        f"Confidence: {predicted['confidence']:.2%}"
    )

print("\nTEST 2 - VIDEO FRAME INFERENCE")

video = ROOT / "storage/test/sample.mp4"

capture = cv2.VideoCapture(str(video))

success, frame = capture.read()

capture.release()

if not success:
    raise RuntimeError("Unable to read sample video")

start = time.perf_counter()

result = engine.analyze_frame(frame)

elapsed = time.perf_counter() - start

embedding = result["embedding"]

assert embedding.shape == (512,)
assert np.isfinite(embedding).all()
assert np.isclose(np.linalg.norm(embedding), 1, atol=1e-4)

print("Embedding shape:", embedding.shape)
print("Embedding norm:", np.linalg.norm(embedding))
print("Inference seconds:", round(elapsed, 4))

print("\nTOP 5 PREDICTIONS")

for item in result["predictions"]:
    print(
        f"{item['rank']}. "
        f"{item['class_name']} "
        f"{item['confidence']:.2%}"
    )

print("\nTEST 3 - BATCH INFERENCE")

from PIL import Image

image = Image.fromarray(
    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
)

batch_result = engine.analyze_images([image] * 8)

assert batch_result["embeddings"].shape == (8, 512)
assert len(batch_result["predictions"]) == 8

similarity = float(
    batch_result["embeddings"][0] @ embedding
)

assert similarity > 0.999

print("Batch size: 8")
print("Single vs batch cosine:", round(similarity, 6))
print("Batch inference: PASSED")

print("\n" + "=" * 60)
print("INFERENCE PIPELINE CHECKS PASSED")
print("=" * 60)
