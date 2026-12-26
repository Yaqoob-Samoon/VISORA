"""VISORA adaptive continuation. Run python -m ml.training.train_v2 --check or --train."""
import argparse
import fcntl
import math
import time
import numpy as np
import torch
from ml.training import train_engine as e

cfg = e.cfg
ROOT = cfg.CHECKPOINT_DIR
NAMES = ("logistic_regression", "mlp", "linear_svm")
DELTA = 0.0001  # absolute macro F1, 0.01 percentage points
FACTOR = 0.5
# Reduce after four flat epochs. Allow three reductions, then four more flat epochs.
PATIENCE = 4
DROPS = 3


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def schedule(anchor, flat, drops, score):
    if not math.isfinite(score):
        raise ValueError("Invalid validation score")
    if score > anchor + DELTA:
        return score, 0, drops, False
    if flat + 1 < PATIENCE:
        return anchor, flat + 1, drops, False
    if drops >= DROPS:
        return anchor, flat + 1, drops, True
    return anchor, 0, drops + 1, False


def prepare(name, fingerprint):
    old = ROOT / "visora_v1" / name / "latest.pt"
    folder = ROOT / "visora_v2" / name
    latest = folder / "latest.pt"
    state = load(latest if latest.exists() else old)
    identity = state["identity"]
    if (identity["name"] != name or identity["dataset"] != fingerprint or
        identity["smoke"] or identity["seed"] != cfg.SEED or
        identity["config"] != cfg.MODEL_CONFIGS[name]):
        raise ValueError("Incompatible dataset, model or configuration for " + name)
    policy = dict(delta=DELTA, factor=FACTOR, patience=PATIENCE, drops=DROPS)
    if not latest.exists():
        if (folder / "best.pt").exists() or not state["done"]:
            raise RuntimeError("Missing V2 state or unfinished V1 run")
        identity.update(continuation=policy, parent_epochs=len(state["history"]))
        state.update(done=False, anchor=state["best_score"], stale=0, drops=0)
    elif identity.get("continuation") != policy:
        raise RuntimeError("V2 policy changed. Keep the existing policy for recovery.")
    model = e.build_model(name).to(cfg.DEVICE)
    model.load_state_dict(state["weights"])
    opt = e.build_optimizer(model, name)
    opt.load_state_dict(state["optimizer"])
    criterion = e.build_loss(name).to(cfg.DEVICE)
    return folder, state, model, opt, criterion


def run(name, data, fingerprint, check):
    X, y, train_idx, val_idx = data
    folder, s, model, opt, criterion = prepare(name, fingerprint)
    print(name, "loaded epoch", len(s["history"]), "best F1", s["best_score"], flush=True)
    if check:
        # A disposable optimizer step checks device and restored AdamW buffers.
        # No checkpoint or training history is written.
        e.run_epoch(model, criterion, X, y, train_idx[:128], 128, opt, True)
        e.run_epoch(model, criterion, X, y, val_idx[:128], 128, quiet=True)
        print("PASS", name, "restored optimizer and mini-batches")
        return
    folder.mkdir(parents=True, exist_ok=True)
    batch = cfg.MODEL_CONFIGS[name]["batch_size"]
    while not s["done"]:
        epoch = len(s["history"]) + 1
        cfg.set_seed(cfg.SEED + epoch)
        start = time.monotonic()
        order = np.random.default_rng(cfg.SEED + epoch).permutation(train_idx)
        lr = opt.param_groups[0]["lr"]
        tr = e.run_epoch(model, criterion, X, y, order, batch, opt)
        val = e.run_epoch(model, criterion, X, y, val_idx, batch)
        score = val["macro_f1"]
        weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if score > s["best_score"]:
            s.update(best_score=score, best_epoch=epoch, best_weights=weights)
        anchor, flat, drops, done = schedule(s["anchor"], s["stale"], s["drops"], score)
        if drops > s["drops"]:
            for group in opt.param_groups:
                group["lr"] *= FACTOR
        s["history"].append(dict(epoch=epoch, train=tr, validation=val, lr=lr,
                                 seconds=round(time.monotonic()-start, 3)))
        s.update(anchor=anchor, stale=flat, drops=drops, done=done,
                 weights=weights, optimizer=opt.state_dict())
        e.atomic(folder/"latest.pt", s)
        e.export(s, folder)
        print(f"{name} epoch {epoch} lr {lr:.6g} val accuracy {val['accuracy']:.3%} "
              f"macro F1 {score:.6f} best {s['best_score']:.6f} reductions {drops}", flush=True)
    e.export(s, folder)
    return dict(epoch=s["best_epoch"], **s["history"][s["best_epoch"]-1]["validation"])


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--train", action="store_true")
    args = parser.parse_args()
    with (ROOT/"visora_v2.lock.tmp").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data, fingerprint = e.final_data()
        results = {}
        for name in NAMES:
            results[name] = run(name, data, fingerprint, args.check)
        if args.check:
            print("V2 CHECK PASSED")
            return
        winner = max(results, key=lambda n: results[n]["macro_f1"])
        e.atomic(ROOT/"visora_v2"/"comparison.json", dict(selected=winner, validation=results))
        print("Best validation macro F1:", winner, results[winner])


if __name__ == "__main__":
    main()
