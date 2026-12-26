"""VISORA. Install as ml/training/train_engine.py and run from the repository root.
python -m ml.training.train_engine --smoke
python -m ml.training.train_engine --final --model all
Repeat the same command to resume after a completed epoch.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ml.training import training_config as cfg
from ml.training.models import build_model, build_loss, build_optimizer


def batches(indices, size):
    # Fold a singleton tail into the last batch so BatchNorm always has two examples.
    if len(indices) < 2 or size < 2:
        raise ValueError("At least two examples and batch size >= 2 required")
    start = 0
    while start < len(indices):
        end = min(len(indices), start + size)
        if len(indices) - end == 1:
            end += 1
        yield indices[start:end]
        start = end


def metrics(cm):
    cm = np.asarray(cm, dtype=np.float64)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    diag = cm.diagonal()
    f1 = 2 * diag / np.maximum(support + predicted, 1)
    return dict(accuracy=float(diag.sum() / support.sum()),
                macro_f1=float(f1.mean()),
                weighted_f1=float(f1 @ support / support.sum()))


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    else:
        torch.save(obj, tmp)
    os.replace(tmp, path)


def run_epoch(model, criterion, X, y, idx, size, opt=None, quiet=False):
    training = opt is not None
    model.train(training)
    k = cfg.NUM_CLASSES
    cm = np.zeros((k, k), dtype=np.int64)
    total_loss, hits = 0., 0
    with torch.set_grad_enabled(training), tqdm(
        total=len(idx), desc="train" if training else "validation",
        unit="samples", disable=quiet, leave=False
    ) as bar:
        for ids in batches(idx, size):
            inputs = torch.from_numpy(X[ids]).to(cfg.DEVICE)
            targets = y[ids].astype(np.int64)
            labels = torch.from_numpy(targets).to(cfg.DEVICE)
            if training:
                opt.zero_grad(set_to_none=True)
            scores = model(inputs)
            loss = criterion(scores, labels)
            value = loss.detach().item()
            if not np.isfinite(value):
                raise FloatingPointError("Non-finite loss. Previous checkpoint retained.")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                opt.step()
            top = scores.detach().topk(5, dim=1).indices.cpu().numpy()
            hits += int((top == targets[:, None]).any(axis=1).sum())
            np.add.at(cm, (targets, top[:, 0]), 1)
            total_loss += value * len(ids)
            bar.update(len(ids))
    return dict(**metrics(cm), loss=total_loss / len(idx), top5=hits / len(idx))


def export(state, directory):
    atomic(directory / "history.json", {
        key: state[key] for key in ("identity", "history", "best_epoch", "done")
    })
    atomic(directory / "best.pt", dict(
        identity=state["identity"], model_state_dict=state["best_weights"],
        epoch=state["best_epoch"], validation_macro_f1=state["best_score"]
    ))


def train(name, data, root, fingerprint, smoke=False, pause=False):
    X, y, train_idx, val_idx = data
    config = dict(cfg.MODEL_CONFIGS[name])
    if smoke:
        config.update(epochs=2, batch_size=32)
    directory = root / name
    directory.mkdir(exist_ok=True, parents=True)
    latest = directory / "latest.pt"
    identity = dict(name=name, config=config, seed=cfg.SEED,
                    dataset=fingerprint, smoke=smoke, engine_version=1)
    cfg.set_seed(cfg.SEED)
    model = build_model(name).to(cfg.DEVICE)
    criterion = build_loss(name).to(cfg.DEVICE)
    optimizer = build_optimizer(model, name)
    state = dict(identity=identity, history=[], best_score=-1., anchor=-1.,
                 stale=0, done=False)
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise RuntimeError("Changed data or configuration. Choose a new --run name.")
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        export(state, directory)
        print(name, "restored epoch", len(state["history"]))
        if state["done"]:
            return state
    elif (directory / "best.pt").exists():
        raise RuntimeError("Missing latest.pt. Choose a fresh --run name.")
    for epoch in range(len(state["history"]) + 1, config["epochs"] + 1):
        start = time.monotonic()
        cfg.set_seed(cfg.SEED + epoch)
        order = np.random.default_rng(cfg.SEED + epoch).permutation(train_idx)
        training = run_epoch(model, criterion, X, y, order, config["batch_size"], optimizer, smoke)
        validation = run_epoch(model, criterion, X, y, val_idx, config["batch_size"], quiet=smoke)
        score = validation["macro_f1"]
        weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if score > state["best_score"]:
            state.update(best_score=score, best_epoch=epoch, best_weights=weights)
        if score > state["anchor"] + config["min_delta"]:
            state.update(anchor=score, stale=0)
        else:
            state["stale"] += 1
        state["history"].append(dict(epoch=epoch, train=training, validation=validation,
                                     seconds=round(time.monotonic()-start, 3)))
        state.update(weights=weights, optimizer=optimizer.state_dict(),
                     done=epoch >= config["epochs"] or state["stale"] >= config["patience"])
        atomic(latest, state)
        export(state, directory)
        print(f"{name} epoch {epoch} train loss {training['loss']:.4f} "
              f"val accuracy {validation['accuracy']:.2%} top5 {validation['top5']:.2%} "
              f"macro F1 {score:.4f} best epoch {state['best_epoch']}", flush=True)
        if pause or state["done"]:
            break
    return state


def final_data():
    cfg.verify_final_dataset()
    subprocess.run([sys.executable, "-m", "ml.preprocessing.validate_splits", "--stage", "final"],
                   cwd=cfg.BASE_DIR, check=True)
    folder = cfg.DATA_DIR / "consolidated_final"
    splits = cfg.SPLIT_DIR / "final"
    paths = [folder / "features.npy", folder / "labels.npy",
             splits / "train_idx.npy", splits / "val_idx.npy"]
    digest = hashlib.sha256()
    for path in paths + [cfg.METRICS_DIR / "class_names.json", Path(__file__).with_name("models.py")]:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                digest.update(block)
    return tuple(np.load(path, mmap_mode="r") for path in paths), digest.hexdigest()


def smoke_test(names):
    rng = np.random.default_rng(42)
    X = rng.standard_normal((130, cfg.INPUT_DIM)).astype("float32")
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    y = rng.integers(0, cfg.NUM_CLASSES, len(X), dtype=np.int16)
    data = X, y, np.arange(97), np.arange(97, 130)
    with tempfile.TemporaryDirectory() as tmp:
        for name in names:
            train(name, data, Path(tmp), "synthetic", True, pause=True)
            state = train(name, data, Path(tmp), "synthetic", True)
            if [h["epoch"] for h in state["history"]] != [1, 2] or not state["done"]:
                raise RuntimeError("Failed resume test")
            best = torch.load(Path(tmp)/name/"best.pt", map_location="cpu", weights_only=True)
            build_model(name).load_state_dict(best["model_state_dict"])
            print("PASS:", name, "checkpoint resume and best-model reload")
    print("SMOKE TEST PASSED. Synthetic data only. Temporary files removed.")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--final", action="store_true")
    parser.add_argument("--model", choices=["all", *cfg.MODEL_CONFIGS], default="all")
    parser.add_argument("--run", default="visora_v1")
    args = parser.parse_args()
    if not args.run or not args.run.replace("_", "").isalnum():
        parser.error("Use letters, numbers and underscores for --run")
    names = list(cfg.MODEL_CONFIGS) if args.model == "all" else [args.model]
    print("Device", cfg.DEVICE)
    if args.smoke:
        smoke_test(names)
        return
    data, fingerprint = final_data()
    root = cfg.CHECKPOINT_DIR / args.run
    for name in names:
        train(name, data, root, fingerprint)
    print("Training complete. Compare validation scores before evaluating the test set.")


if __name__ == "__main__":
    main()
