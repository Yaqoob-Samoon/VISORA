import json
import time
from pathlib import Path

import numpy as np
import torch

from sklearn.metrics import f1_score

from ml.training.models import build_model
from ml.training.training_config import (
    DEVICE,
    verify_final_dataset,
)

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data/processed/consolidated_final"
SPLITS = ROOT / "data/splits/final"

CHECKPOINTS = (
    ROOT / "artifacts/models/checkpoints/visora_v2"
)

OUTPUT = (
    ROOT / "artifacts/metrics/ensemble_validation.json"
)

BATCH_SIZE = 2048

WEIGHTS = [1.0, 0.75, 0.50, 0.25, 0.0]


def load_model(name):

    checkpoint = torch.load(
        CHECKPOINTS / name / "best.pt",
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["identity"]["name"] != name:
        raise RuntimeError("Checkpoint identity mismatch")

    model = build_model(name)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(DEVICE).eval()

    print(
        f"Loaded {name} | "
        f"epoch {checkpoint['epoch']} | "
        f"F1 {checkpoint['validation_macro_f1']:.6f}"
    )

    return model


@torch.inference_mode()
def main():

    print("=" * 65)
    print("VISORA - ENSEMBLE VALIDATION")
    print("=" * 65)

    report = verify_final_dataset()

    features = np.load(
        DATA / "features.npy",
        mmap_mode="r"
    )

    labels = np.load(
        DATA / "labels.npy",
        mmap_mode="r"
    )

    indices = np.load(
        SPLITS / "val_idx.npy"
    )

    if (
        len(indices) != report["validation_samples"]
        or len(np.unique(indices)) != len(indices)
        or indices.min() < 0
        or indices.max() >= len(labels)
    ):
        raise RuntimeError("Invalid validation indices")

    if features.shape != (len(labels), 512):
        raise RuntimeError("Unexpected feature shape")

    targets = np.asarray(
        labels[indices],
        dtype=np.int64
    )

    if not np.array_equal(
        np.unique(targets),
        np.arange(365)
    ):
        raise RuntimeError("Unexpected class coverage")

    print("Device:", DEVICE)
    print("Validation images:", len(indices))
    print("Classes:", len(np.unique(targets)))

    mlp = load_model("mlp")
    logistic = load_model("logistic_regression")

    predictions = {
        w: [] for w in WEIGHTS
    }

    top5_hits = {
        w: 0 for w in WEIGHTS
    }

    started = time.perf_counter()

    for start in range(0, len(indices), BATCH_SIZE):

        batch_ids = indices[start:start + BATCH_SIZE]

        x = torch.from_numpy(
            np.asarray(
                features[batch_ids],
                dtype=np.float32
            )
        ).to(DEVICE)

        y = torch.from_numpy(
            targets[start:start + BATCH_SIZE]
        ).to(DEVICE)

        mlp_probs = torch.softmax(
            mlp(x),
            dim=1
        )

        logistic_probs = torch.softmax(
            logistic(x),
            dim=1
        )

        if not (
            torch.isfinite(mlp_probs).all()
            and torch.isfinite(logistic_probs).all()
        ):
            raise RuntimeError("Invalid model output")

        for weight in WEIGHTS:

            combined = (
                weight * mlp_probs
                + (1.0 - weight) * logistic_probs
            )

            top5 = combined.topk(
                5,
                dim=1
            ).indices

            predictions[weight].append(
                top5[:, 0].cpu().numpy()
            )

            top5_hits[weight] += (
                top5 == y[:, None]
            ).any(dim=1).sum().item()

        completed = min(
            start + BATCH_SIZE,
            len(indices)
        )

        if (
            start % (20 * BATCH_SIZE) == 0
            or completed == len(indices)
        ):
            print(
                f"Processed {completed:,}/{len(indices):,}",
                flush=True
            )

    results = []

    print("\n" + "=" * 65)
    print("VALIDATION RESULTS")
    print("=" * 65)

    print(
        f"{'MLP':>7} "
        f"{'LR':>7} "
        f"{'Top-1':>10} "
        f"{'Top-5':>10} "
        f"{'Macro F1':>12} "
        f"{'Weighted F1':>12}"
    )

    for weight in WEIGHTS:

        pred = np.concatenate(
            predictions[weight]
        )

        result = {
            "mlp_weight": weight,
            "logistic_weight": 1.0 - weight,
            "accuracy": float(
                (pred == targets).mean()
            ),
            "top5": float(
                top5_hits[weight] / len(targets)
            ),
            "macro_f1": float(
                f1_score(
                    targets,
                    pred,
                    average="macro",
                    zero_division=0
                )
            ),
            "weighted_f1": float(
                f1_score(
                    targets,
                    pred,
                    average="weighted",
                    zero_division=0
                )
            )
        }

        results.append(result)

        print(
            f"{weight:>6.0%} "
            f"{1-weight:>7.0%} "
            f"{result['accuracy']:>10.3%} "
            f"{result['top5']:>10.3%} "
            f"{result['macro_f1']:>12.6f} "
            f"{result['weighted_f1']:>12.6f}"
        )

    reference = json.loads(
        (CHECKPOINTS / "comparison.json").read_text()
    )["validation"]

    for result, name in [
        (results[0], "mlp"),
        (results[-1], "logistic_regression")
    ]:
        for metric in ("accuracy", "macro_f1", "top5"):
            if abs(
                result[metric] - reference[name][metric]
            ) > 0.0001:
                raise RuntimeError(
                    f"Baseline mismatch: {name} {metric}"
                )

    print("\n[PASS] Existing baseline results reproduced")

    best = max(
        results,
        key=lambda item: item["macro_f1"]
    )

    baseline = results[0]

    improvement = (
        best["macro_f1"] - baseline["macro_f1"]
    )

    elapsed = time.perf_counter() - started

    print("\nBEST VALIDATION CONFIGURATION")

    print("MLP weight:", best["mlp_weight"])
    print("Logistic weight:", best["logistic_weight"])
    print("Accuracy:", f"{best['accuracy']:.3%}")
    print("Top-5:", f"{best['top5']:.3%}")
    print("Macro F1:", f"{best['macro_f1']:.6f}")
    print("Macro F1 improvement:", f"{improvement:+.6f}")
    print("Processing seconds:", round(elapsed, 2))

    output = {
        "split": "validation",
        "samples": len(indices),
        "classes": 365,
        "selection_metric": "macro_f1",
        "results": results,
        "best": best,
        "macro_f1_improvement": improvement,
        "processing_seconds": elapsed
    }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT.write_text(
        json.dumps(
            output,
            indent=2,
            allow_nan=False
        )
    )

    print("\nResults saved:", OUTPUT)
    print("ENSEMBLE VALIDATION COMPLETED")


if __name__ == "__main__":
    main()
