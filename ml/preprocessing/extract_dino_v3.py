import argparse
import fcntl
import gc
import hashlib
import json
import os
import shutil
import time

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from transformers import AutoImageProcessor, AutoModel

from ml.preprocessing.benchmark_v3 import images


ROOT = Path(__file__).resolve().parents[2]

MANIFEST = ROOT / "data/processed/clean_manifest_final.npz"

CONSOLIDATED = ROOT / "data/processed/consolidated_final"

OUT = ROOT / "artifacts/embeddings/visora_v3/dino"

FEATURES = OUT / "features.npy"
STATUS = OUT / "progress.json"
FINAL = OUT / "metadata.json"

MODEL = "facebook/dinov2-base"

REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"

N = 1780091
DIM = 768
SHARDS = 39

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def save_json(path, data):

    temporary = path.with_suffix(".tmp")

    with temporary.open("w") as file:

        json.dump(data, file, indent=2, allow_nan=False)

        file.flush()
        os.fsync(file.fileno())

    os.replace(temporary, path)


def file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        while block := file.read(1024 * 1024):
            digest.update(block)

    return digest.hexdigest()


def block_hash(matrix, positions):

    digest = hashlib.sha256()

    for start in range(0, len(positions), 2048):

        block = matrix[positions[start:start + 2048]]

        require(
            np.isfinite(block).all(),
            "Non-finite embeddings"
        )

        norms = np.linalg.norm(block, axis=1)

        require(
            np.allclose(norms, 1.0, atol=1e-4),
            "Invalid embedding normalization"
        )

        digest.update(block.tobytes())

    return digest.hexdigest()


def load_manifest():

    print("\nVERIFYING CLEAN MANIFEST")

    with np.load(MANIFEST, allow_pickle=False) as data:

        shards = data["shard_ids"]
        rows = data["row_ids"]
        labels = data["labels"]
        hashes = data["hashes"]

    require(
        all(len(x) == N for x in [
            shards, rows, labels, hashes
        ]),
        "Manifest size mismatch"
    )

    require(
        np.array_equal(
            np.unique(shards),
            np.arange(SHARDS)
        ),
        "Shard coverage mismatch"
    )

    require(
        rows.min() >= 0,
        "Invalid source row"
    )

    source_labels = np.load(
        CONSOLIDATED / "labels.npy",
        mmap_mode="r"
    )

    require(
        np.array_equal(labels, source_labels),
        "CLIP and manifest labels differ"
    )

    clip = np.load(
        CONSOLIDATED / "features.npy",
        mmap_mode="r"
    )

    require(
        clip.shape == (N, 512),
        "Unexpected CLIP embedding shape"
    )

    require(
        len(np.unique(hashes)) == N,
        "Duplicate image hashes detected"
    )

    for shard in range(SHARDS):

        selected = rows[shards == shard]

        require(
            len(np.unique(selected)) == len(selected),
            f"Duplicate source rows in shard {shard}"
        )

    print("[PASS] Manifest size")
    print("[PASS] CLIP label alignment")
    print("[PASS] CLIP feature dimensions")
    print("[PASS] Unique image hashes")
    print("[PASS] Source row uniqueness")
    print("[PASS] All 39 shards available in manifest")

    return shards, rows, hashes


class DinoEncoder:

    def __init__(self):

        print("\nLOADING DINOV2")

        self.processor = AutoImageProcessor.from_pretrained(
            MODEL,
            revision=REVISION,
            local_files_only=True
        )

        self.model = AutoModel.from_pretrained(
            MODEL,
            revision=REVISION,
            local_files_only=True
        ).to(DEVICE).eval()

        require(
            self.model.config.hidden_size == DIM,
            "Incorrect DINOv2 dimensions"
        )

        print("Model:", MODEL)
        print("Device:", DEVICE)
        print("Dimensions:", DIM)
        print("Revision:", REVISION)

    @torch.inference_mode()
    def encode(self, batch):

        pixels = self.processor(
            images=batch,
            return_tensors="pt"
        )["pixel_values"].to(DEVICE)

        output = self.model(pixel_values=pixels)

        features = output.last_hidden_state[:, 0, :]

        features = F.normalize(
            features.float(),
            p=2,
            dim=1
        )

        result = features.cpu().numpy()

        require(
            result.shape == (len(batch), DIM),
            "Incorrect feature shape"
        )

        require(
            np.isfinite(result).all(),
            "Invalid DINOv2 output"
        )

        require(
            np.allclose(
                np.linalg.norm(result, axis=1),
                1.0,
                atol=1e-4
            ),
            "DINOv2 normalization failed"
        )

        return result


def positions_for(shard, shards, rows):

    positions = np.flatnonzero(shards == shard)

    return positions[
        np.argsort(rows[positions], kind="stable")
    ]


def benchmark(encoder, shards, rows, hashes):

    print("\n" + "=" * 65)
    print("DINOV2 BATCH SIZE BENCHMARK")
    print("=" * 65)

    positions = positions_for(
        0, shards, rows
    )[:192]

    samples = list(
        images(
            0,
            rows[positions],
            hashes[positions]
        )
    )

    require(
        len(samples) == 192,
        "Benchmark image count mismatch"
    )

    print("[PASS] 192 source image hashes verified")

    reference = encoder.encode(samples[:8])

    results = []

    for batch_size in [8, 16, 24, 32, 48, 64]:

        try:

            encoder.encode(samples[:batch_size])

            started = time.perf_counter()

            blocks = []

            for start in range(
                0, len(samples), batch_size
            ):

                blocks.append(
                    encoder.encode(
                        samples[start:start + batch_size]
                    )
                )

            output = np.concatenate(blocks)

            elapsed = time.perf_counter() - started

            cosine = (
                output[:8] * reference
            ).sum(axis=1)

            require(
                cosine.min() > 0.999,
                "Batch consistency failure"
            )

            speed = len(samples) / elapsed

            hours = N / speed / 3600

            results.append({
                "batch_size": batch_size,
                "images_per_second": speed,
                "estimated_compute_hours": hours
            })

            print(
                f"Batch {batch_size:2d} | "
                f"{speed:6.2f} images/s | "
                f"{hours:5.2f} compute hours | "
                f"Cosine {cosine.min():.6f}",
                flush=True
            )

        except RuntimeError as error:

            if "out of memory" not in str(error).lower():
                raise

            print(
                f"Batch {batch_size}: insufficient memory"
            )

            break

        finally:

            gc.collect()

            if DEVICE.type == "mps":
                torch.mps.empty_cache()

    require(results, "No successful benchmark")

    best = max(
        results,
        key=lambda x: x["images_per_second"]
    )

    save_json(
        OUT / "benchmark.json",
        {
            "model": MODEL,
            "revision": REVISION,
            "device": str(DEVICE),
            "results": results,
            "best": best
        }
    )

    print("\nFASTEST BATCH:", best["batch_size"])

    print(
        "Best speed:",
        round(best["images_per_second"], 2),
        "images/s"
    )

    print(
        "Compute-only estimate:",
        round(best["estimated_compute_hours"], 2),
        "hours"
    )

    print("\nBENCHMARK COMPLETED")


def format_time(seconds):

    seconds = int(seconds)

    hours, remaining = divmod(seconds, 3600)
    minutes, seconds = divmod(remaining, 60)

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def extract(encoder, shards, rows, hashes, batch_size):

    identity = {
        "model": MODEL,
        "revision": REVISION,
        "manifest_sha256": file_hash(MANIFEST),
        "total_images": N,
        "dimensions": DIM,
        "dtype": "float32",
        "pooling": "cls",
        "normalized": True
    }

    if STATUS.exists():

        state = json.loads(STATUS.read_text())

        require(
            state["identity"] == identity,
            "Extraction identity mismatch"
        )

        require(
            FEATURES.exists(),
            "Checkpoint features missing"
        )

        matrix = np.load(
            FEATURES,
            mmap_mode="r+"
        )

        require(
            matrix.shape == (N, DIM)
            and matrix.dtype == np.float32,
            "Invalid existing feature matrix"
        )

        print("\nRESUMING PREVIOUS EXTRACTION")

    else:

        require(
            not FEATURES.exists(),
            "Existing features without progress metadata"
        )

        require(
            shutil.disk_usage(OUT).free
            > N * DIM * 4 + 2 * 1024**3,
            "Insufficient disk space"
        )

        matrix = np.lib.format.open_memmap(
            FEATURES,
            mode="w+",
            dtype=np.float32,
            shape=(N, DIM)
        )

        state = {
            "identity": identity,
            "completed": {}
        }

        save_json(STATUS, state)

    completed = state["completed"]

    require(
        set(completed).issubset(
            {str(i) for i in range(SHARDS)}
        ),
        "Unknown checkpoint shard"
    )

    previous_count = 0

    for key, info in list(completed.items()):

        positions = positions_for(
            int(key), shards, rows
        )

        try:

            require(
                len(positions) == info["images"],
                "Checkpoint count mismatch"
            )

            require(
                block_hash(matrix, positions)
                == info["sha256"],
                "Checkpoint digest mismatch"
            )

            previous_count += len(positions)

        except RuntimeError:

            print("Reprocessing invalid shard:", key)

            del completed[key]

            save_json(STATUS, state)

    if len(completed) < SHARDS:
        FINAL.unlink(missing_ok=True)

    print("\nVerified completed images:", previous_count)
    print("Remaining images:", N - previous_count)
    print("Batch size:", batch_size)

    started = time.perf_counter()
    session_count = 0
    last_display = started

    for shard in range(SHARDS):

        key = str(shard)

        if key in completed:

            print(
                f"[SKIP] Shard {shard + 1}/{SHARDS}"
            )

            continue

        positions = positions_for(
            shard, shards, rows
        )

        print(
            f"\nProcessing shard {shard + 1}/{SHARDS} | "
            f"{len(positions):,} clean images",
            flush=True
        )

        shard_start = time.perf_counter()

        buffer = []
        cursor = 0

        for image in images(
            shard,
            rows[positions],
            hashes[positions]
        ):

            buffer.append(image)

            if len(buffer) < batch_size:
                continue

            features = encoder.encode(buffer)

            end = cursor + len(buffer)

            matrix[positions[cursor:end]] = features

            session_count += len(buffer)
            cursor = end
            buffer.clear()

            now = time.perf_counter()

            if now - last_display >= 30:

                speed = session_count / (now - started)

                count = previous_count + session_count

                eta = (N - count) / speed

                print(
                    f"{count:,}/{N:,} | "
                    f"{count/N:.2%} | "
                    f"{speed:.2f} images/s | "
                    f"ETA {format_time(eta)}",
                    flush=True
                )

                last_display = now

        if buffer:

            features = encoder.encode(buffer)

            end = cursor + len(buffer)

            matrix[positions[cursor:end]] = features

            session_count += len(buffer)

            cursor = end

            buffer.clear()

        require(
            cursor == len(positions),
            "Shard image count mismatch"
        )

        matrix.flush()

        with FEATURES.open("r+b") as file:
            os.fsync(file.fileno())

        digest = block_hash(matrix, positions)

        elapsed = time.perf_counter() - shard_start

        completed[key] = {
            "images": cursor,
            "sha256": digest,
            "seconds": elapsed,
            "batch_size": batch_size
        }

        save_json(STATUS, state)

        print(
            f"[PASS] Shard {shard + 1}/{SHARDS} | "
            f"{cursor / elapsed:.2f} images/s | "
            f"Checkpoint saved",
            flush=True
        )

        gc.collect()

        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    require(
        len(completed) == SHARDS,
        "Incomplete extraction"
    )

    total = sum(
        item["images"]
        for item in completed.values()
    )

    require(total == N, "Final image count mismatch")

    print("\nVERIFYING ALL COMPLETED SHARDS")

    for shard in range(SHARDS):

        positions = positions_for(
            shard, shards, rows
        )

        require(
            block_hash(matrix, positions)
            == completed[str(shard)]["sha256"],
            f"Final verification failed: {shard}"
        )

    metadata = {
        **identity,
        "completed": True,
        "verified_shards": SHARDS,
        "storage_gib": matrix.nbytes / 1024**3,
        "extraction_seconds": sum(
            item["seconds"]
            for item in completed.values()
        ),
        "features_sha256": file_hash(FEATURES)
    }

    save_json(FINAL, metadata)

    print("\n" + "=" * 65)
    print("VISORA V3 DINOV2 EXTRACTION COMPLETED")
    print("=" * 65)

    print("Images:", total)
    print("Dimensions:", DIM)
    print("Shape:", matrix.shape)
    print("Storage GiB:", round(metadata["storage_gib"], 3))
    print("Verified shards:", SHARDS)
    print("Features:", FEATURES)
    print("Metadata:", FINAL)


def main():

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--benchmark",
        action="store_true"
    )

    mode.add_argument(
        "--run",
        action="store_true"
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=16
    )

    args = parser.parse_args()

    require(args.batch > 0, "Invalid batch size")

    require(
        Path.cwd().resolve() == ROOT,
        "Run from VISORA project root"
    )

    OUT.mkdir(parents=True, exist_ok=True)

    with (OUT / "extraction.lock").open("a") as lock:

        try:

            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB
            )

        except BlockingIOError:

            raise RuntimeError(
                "Another extraction process is running"
            )

        shards, rows, hashes = load_manifest()

        encoder = DinoEncoder()

        if args.benchmark:

            benchmark(
                encoder,
                shards,
                rows,
                hashes
            )

        else:

            extract(
                encoder,
                shards,
                rows,
                hashes,
                args.batch
            )


if __name__ == "__main__":
    main()
