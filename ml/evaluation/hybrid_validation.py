import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sklearn.metrics import f1_score

from ml.inference.engine import VisoraEngine, ENCODER
from ml.inference.text_encoder import TextEncoder

from ml.evaluation.ensemble_validation import load_model
from ml.training.training_config import verify_final_dataset


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data/processed/consolidated_final"
SPLITS = ROOT / "data/splits/final"

METRICS = ROOT / "artifacts/metrics"

OUTPUT = METRICS / "hybrid_validation.json"

BATCH_SIZE = 1024
TEXT_BATCH_SIZE = 64

WEIGHTS = [0.0, 0.05, 0.10, 0.20, 0.30, 1.0]

TEMPLATES = [
    "A photo of {scene}.",
    "A photograph showing {scene}.",
    "A view of {scene}.",
    "A picture of {scene}.",
    "A realistic photo of {scene}.",
    "A scene showing {scene}.",
    "A wide view of {scene}.",
    "A place described as {scene}.",
]


def format_class_name(name):

    name = name.replace("_", " ").strip()

    if "/" not in name:
        return name

    base, detail = name.split("/", 1)

    base = base.strip()
    detail = detail.strip().replace("/", " ")

    if detail == "indoor":
        return f"an indoor {base}"

    if detail == "outdoor":
        return f"an outdoor {base}"

    if detail == "interior":
        return f"the interior of a {base}"

    if detail == "exterior":
        return f"the exterior of a {base}"

    return f"{base} ({detail})"


@torch.inference_mode()
def build_text_prototypes(engine):

    encoder = TextEncoder(engine)

    prompts = []

    for class_id in range(365):

        name = engine.class_names[str(class_id)]

        scene = format_class_name(name)

        for template in TEMPLATES:
            prompts.append(
                template.format(scene=scene)
            )

    print("\nBUILDING TEXT PROTOTYPES")
    print("Classes:", 365)
    print("Templates per class:", len(TEMPLATES))
    print("Total prompts:", len(prompts))

    blocks = []

    for start in range(0, len(prompts), TEXT_BATCH_SIZE):

        batch = prompts[start:start + TEXT_BATCH_SIZE]

        blocks.append(
            encoder.encode(batch)
        )

    embeddings = torch.from_numpy(
        np.concatenate(blocks, axis=0)
    )

    embeddings = embeddings.reshape(
        365,
        len(TEMPLATES),
        512
    )

    prototypes = F.normalize(
        embeddings.mean(dim=1),
        dim=1
    )

    if prototypes.shape != (365, 512):
        raise RuntimeError("Invalid prototype shape")

    if not torch.isfinite(prototypes).all():
        raise RuntimeError("Invalid text prototypes")

    norms = prototypes.norm(dim=1)

    if not torch.allclose(
        norms,
        torch.ones_like(norms),
        atol=1e-5
    ):
        raise RuntimeError("Prototype normalization failed")

    print("Prototype shape:", tuple(prototypes.shape))
    print("[PASS] Text prototypes normalized")

    return prototypes.to(engine.device)


@torch.inference_mode()
def evaluate(engine, logistic, prototypes):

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
        len(indices) != 178009
        or len(np.unique(indices)) != len(indices)
        or indices.min() < 0
        or indices.max() >= len(labels)
    ):
        raise RuntimeError("Invalid validation split")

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
        raise RuntimeError("Incorrect class coverage")

    scale = float(
        engine.encoder.logit_scale.exp().item()
    )

    if not np.isfinite(scale) or scale <= 0:
        raise RuntimeError("Invalid CLIP logit scale")

    print("\nHYBRID VALIDATION")
    print("CLIP logit scale:", round(scale, 4))
    print("Validation images:", len(indices))

    predictions = {w: [] for w in WEIGHTS}
    top5_hits = {w: 0 for w in WEIGHTS}

    started = time.perf_counter()

    for start in range(0, len(indices), BATCH_SIZE):

        ids = indices[start:start + BATCH_SIZE]

        x = torch.from_numpy(
            np.asarray(features[ids], dtype=np.float32)
        ).to(engine.device)

        y = torch.from_numpy(
            targets[start:start + BATCH_SIZE]
        ).to(engine.device)

        mlp_probs = torch.softmax(
            engine.classifier(x),
            dim=1
        )

        lr_probs = torch.softmax(
            logistic(x),
            dim=1
        )

        ensemble_probs = (
            0.5 * mlp_probs
            + 0.5 * lr_probs
        )

        semantic_logits = scale * (
            x @ prototypes.T
        )

        semantic_probs = torch.softmax(
            semantic_logits,
            dim=1
        )

        if not (
            torch.isfinite(ensemble_probs).all()
            and torch.isfinite(semantic_probs).all()
        ):
            raise RuntimeError("Non-finite model output")

        for weight in WEIGHTS:

            combined = (
                (1.0 - weight) * ensemble_probs
                + weight * semantic_probs
            )

            top5 = combined.topk(
                k=5,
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
            start % (25 * BATCH_SIZE) == 0
            or completed == len(indices)
        ):
            print(
                f"Processed {completed:,}/{len(indices):,}",
                flush=True
            )

    results = []

    print("\n" + "=" * 75)
    print("HYBRID CLASSIFICATION RESULTS")
    print("=" * 75)

    print(
        f"{'Ensemble':>10}"
        f"{'CLIP':>10}"
        f"{'Top-1':>12}"
        f"{'Top-5':>12}"
        f"{'Macro F1':>14}"
        f"{'Weighted F1':>15}"
    )

    for weight in WEIGHTS:

        pred = np.concatenate(predictions[weight])

        result = {
            "mlp_weight": (1 - weight) / 2,
            "logistic_weight": (1 - weight) / 2,
            "clip_weight": weight,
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
            f"{1-weight:>10.0%}"
            f"{weight:>10.0%}"
            f"{result['accuracy']:>12.3%}"
            f"{result['top5']:>12.3%}"
            f"{result['macro_f1']:>14.6f}"
            f"{result['weighted_f1']:>15.6f}"
        )

    reference = json.loads(
        (METRICS / "ensemble_validation.json").read_text()
    )

    baseline = results[0]

    for key in ["accuracy", "macro_f1", "top5"]:

        if abs(
            baseline[key] - reference["best"][key]
        ) > 0.0001:
            raise RuntimeError(
                f"Ensemble baseline mismatch: {key}"
            )

    print("\n[PASS] Ensemble baseline reproduced")

    best = max(
        results,
        key=lambda item: item["macro_f1"]
    )

    elapsed = time.perf_counter() - started

    print("\nBEST CONFIGURATION")

    print("MLP weight:", best["mlp_weight"])
    print("Logistic weight:", best["logistic_weight"])
    print("CLIP weight:", best["clip_weight"])

    print("Top-1:", f"{best['accuracy']:.3%}")
    print("Top-5:", f"{best['top5']:.3%}")
    print("Macro F1:", f"{best['macro_f1']:.6f}")

    improvement = (
        best["macro_f1"] - baseline["macro_f1"]
    )

    print("Macro F1 gain:", f"{improvement:+.6f}")
    print("Evaluation seconds:", round(elapsed, 2))

    output = {
        "encoder": ENCODER,
        "split": "validation",
        "samples": len(indices),
        "classes": 365,
        "selection_metric": "macro_f1",
        "templates": TEMPLATES,
        "clip_logit_scale": scale,
        "results": results,
        "best": best,
        "macro_f1_gain": improvement,
        "evaluation_seconds": elapsed
    }

    temporary = OUTPUT.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            output,
            indent=2,
            allow_nan=False
        )
    )

    temporary.replace(OUTPUT)

    print("\nResults saved:", OUTPUT)


def main():

    print("=" * 65)
    print("VISORA - HYBRID CLASSIFICATION")
    print("=" * 65)

    verify_final_dataset()

    engine = VisoraEngine()

    logistic = load_model(
        "logistic_regression"
    ).to(engine.device)

    print("Device:", engine.device)
    print("MLP epoch:", engine.epoch)

    prototypes = build_text_prototypes(engine)

    evaluate(engine, logistic, prototypes)

    print("\nHYBRID VALIDATION COMPLETED")


if __name__ == "__main__":
    main()
