"""VISORA V3 full-dataset DINO and feature-fusion training."""

import argparse
import fcntl
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from ml.training import train_engine as e
from ml.training import train_v2 as policy

cfg = e.cfg
ROOT = cfg.CHECKPOINT_DIR / "visora_v3"

DINO_DIR = (
    cfg.BASE_DIR / "artifacts/embeddings/visora_v3/dino"
)

MANIFEST = (
    cfg.DATA_DIR / "clean_manifest_final.npz"
)

MAX_EPOCHS = 45
BATCH_SIZE = 1024


def file_hash(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(8 * 1024**2), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


class FusedFeatures:

    def __init__(self, clip, dino):
        self.clip = clip
        self.dino = dino
        self.shape = (len(clip), 1280)

    def __getitem__(self, ids):
        features = np.concatenate(
            [self.clip[ids], self.dino[ids]],
            axis=1
        )

        features *= np.float32(1 / np.sqrt(2))

        return features


def prepare_data():

    print("\nVERIFYING V3 TRAINING DATA", flush=True)

    data, baseline_hash = e.final_data()
    clip, labels, train_idx, val_idx = data

    metadata_path = DINO_DIR / "metadata.json"
    features_path = DINO_DIR / "features.npy"

    with metadata_path.open() as stream:
        metadata = json.load(stream)

    require(metadata["completed"] is True,
            "DINO extraction incomplete")

    require(metadata["verified_shards"] == 39,
            "DINO shard verification incomplete")

    require(metadata["normalized"] is True,
            "DINO normalization mismatch")

    require(metadata["model"] == "facebook/dinov2-base",
            "Unexpected DINO encoder")

    require(
        file_hash(MANIFEST) == metadata["manifest_sha256"],
        "Manifest checksum mismatch"
    )

    with np.load(MANIFEST, allow_pickle=False) as manifest:
        require(
            np.array_equal(manifest["labels"], labels),
            "Manifest and CLIP labels differ"
        )

    dino = np.load(features_path, mmap_mode="r")

    require(clip.shape == (1780091, 512),
            "Incorrect CLIP dimensions")

    require(dino.shape == (1780091, 768),
            "Incorrect DINO dimensions")

    require(
        clip.dtype == dino.dtype == np.float32,
        "Unexpected feature dtype"
    )

    print("Verifying DINO feature checksum...", flush=True)

    dino_hash = file_hash(features_path)

    require(
        dino_hash == metadata["features_sha256"],
        "DINO feature checksum mismatch"
    )

    fingerprint = hashlib.sha256(
        (
            baseline_hash
            + dino_hash
            + file_hash(metadata_path)
            + file_hash(Path(__file__))
            + file_hash(Path(e.__file__))
            + file_hash(Path(policy.__file__))
        ).encode()
    ).hexdigest()

    print("[PASS] Feature checksums")
    print("[PASS] Manifest and label alignment")
    print("[PASS] Existing dataset splits")
    print("[PASS] Memory-mapped features")

    print("Training samples:", len(train_idx))
    print("Validation samples:", len(val_idx))
    print("Device:", cfg.DEVICE)

    experiments = {
        "dino": (dino, labels, train_idx, val_idx),
        "fusion": (
            FusedFeatures(clip, dino),
            labels,
            train_idx,
            val_idx
        )
    }

    return experiments, fingerprint


def train(name, data, fingerprint, folder,
          smoke=False, pause=False):

    X, y, train_idx, val_idx = data

    cfg.MODEL_CONFIGS["mlp"].update(
        input_dim=X.shape[1],
        epochs=2 if smoke else MAX_EPOCHS,
        batch_size=32 if smoke else BATCH_SIZE,
        min_delta=policy.DELTA,
        patience=policy.PATIENCE
    )

    config = dict(cfg.MODEL_CONFIGS["mlp"])

    identity = {
        "name": "mlp",
        "encoder": name,
        "dataset": fingerprint,
        "config": config,
        "seed": cfg.SEED,
        "smoke": smoke,
        "engine_version": 3,
        "scheduler": {
            "delta": policy.DELTA,
            "factor": policy.FACTOR,
            "patience": policy.PATIENCE,
            "drops": policy.DROPS
        }
    }

    folder.mkdir(parents=True, exist_ok=True)

    latest = folder / "latest.pt"

    cfg.set_seed(cfg.SEED)

    model = e.build_model("mlp").to(cfg.DEVICE)
    optimizer = e.build_optimizer(model, "mlp")
    criterion = e.build_loss("mlp").to(cfg.DEVICE)

    state = dict(
        identity=identity,
        history=[],
        best_score=-1.0,
        anchor=-1.0,
        stale=0,
        drops=0,
        done=False
    )

    if latest.exists():

        state = torch.load(
            latest,
            map_location="cpu",
            weights_only=True
        )

        require(
            state["identity"] == identity,
            "Checkpoint configuration mismatch"
        )

        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])

        e.export(state, folder)

        print(
            "Restored", name,
            "epoch", len(state["history"]),
            flush=True
        )

    elif (folder / "best.pt").exists():
        raise RuntimeError("Missing latest checkpoint")

    while not state["done"]:

        epoch = len(state["history"]) + 1

        cfg.set_seed(cfg.SEED + epoch)

        started = time.monotonic()

        order = np.random.default_rng(
            cfg.SEED + epoch
        ).permutation(train_idx)

        lr = optimizer.param_groups[0]["lr"]

        tr = e.run_epoch(
            model, criterion, X, y, order,
            config["batch_size"], optimizer,
            quiet=smoke
        )

        val = e.run_epoch(
            model, criterion, X, y, val_idx,
            config["batch_size"],
            quiet=smoke
        )

        score = val["macro_f1"]

        weights = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }

        if score > state["best_score"]:
            state.update(
                best_score=score,
                best_epoch=epoch,
                best_weights=weights
            )

        anchor, stale, drops, stopped = policy.schedule(
            state["anchor"],
            state["stale"],
            state["drops"],
            score
        )

        if drops > state["drops"]:
            for group in optimizer.param_groups:
                group["lr"] *= policy.FACTOR

        state["history"].append({
            "epoch": epoch,
            "train": tr,
            "validation": val,
            "lr": lr,
            "seconds": round(
                time.monotonic() - started, 3
            )
        })

        state.update(
            anchor=anchor,
            stale=stale,
            drops=drops,
            weights=weights,
            optimizer=optimizer.state_dict(),
            done=stopped or epoch >= config["epochs"]
        )

        e.atomic(latest, state)
        e.export(state, folder)

        print(
            f"{name.upper()} | Epoch {epoch:02d} "
            f"| Accuracy {val['accuracy']:.2%} "
            f"| Top-5 {val['top5']:.2%} "
            f"| F1 {score:.5f} "
            f"| Best {state['best_score']:.5f} "
            f"| LR {lr:.6g}",
            flush=True
        )

        if pause:
            break

    return state


def smoke_test(name, data, fingerprint):

    X, y, tr, val = data

    sample = X, y, tr[:128], val[:128]

    with tempfile.TemporaryDirectory() as tmp:

        folder = Path(tmp)

        train(
            name, sample, fingerprint,
            folder, smoke=True, pause=True
        )

        state = train(
            name, sample, fingerprint,
            folder, smoke=True
        )

        require(
            len(state["history"]) == 2 and state["done"],
            "Checkpoint recovery test failed"
        )

        best = torch.load(
            folder / "best.pt",
            map_location="cpu",
            weights_only=True
        )

        e.build_model("mlp").load_state_dict(
            best["model_state_dict"]
        )

    print("[PASS]", name, "smoke and recovery test")


def main():

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument("--check", action="store_true")
    mode.add_argument("--train", action="store_true")

    parser.add_argument(
        "--model",
        choices=["dino", "fusion", "both"],
        default="both"
    )

    args = parser.parse_args()

    names = (
        ["dino", "fusion"]
        if args.model == "both"
        else [args.model]
    )

    ROOT.mkdir(parents=True, exist_ok=True)

    with (ROOT / "training.lock.tmp").open("a") as lock:

        fcntl.flock(
            lock, fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        experiments, fingerprint = prepare_data()

        for name in names:
            smoke_test(
                name,
                experiments[name],
                fingerprint
            )

        if args.check:
            print("V3 CHECK PASSED")
            return

        results = {}

        for name in names:

            print("\nTRAINING:", name.upper())

            state = train(
                name,
                experiments[name],
                fingerprint,
                ROOT / name / "mlp"
            )

            best = state["history"][
                state["best_epoch"] - 1
            ]

            results[name] = {
                "epoch": state["best_epoch"],
                **best["validation"]
            }

        winner = max(
            results,
            key=lambda n: results[n]["macro_f1"]
        )

        if args.model == "both":
            e.atomic(
                ROOT / "comparison.json",
                {
                    "selected": winner,
                    "validation": results
                }
            )

        print("\nV3 TRAINING COMPLETED")
        print(json.dumps(results, indent=2))
        print("Best validation model:", winner)


if __name__ == "__main__":
    main()
