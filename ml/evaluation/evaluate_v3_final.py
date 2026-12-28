import argparse
import hashlib
import json
import time

import numpy as np
import torch

from tqdm import tqdm
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from ml.training import train_v3 as v
from ml.training.models import SceneMLP


OUTPUT = v.cfg.METRICS_DIR / "v3_final_test"

CHECKPOINT = (
    v.ROOT / "fusion" / "mlp" / "best.pt"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--evaluate",
        action="store_true"
    )

    args = parser.parse_args()

    if not args.evaluate:
        print("Use --evaluate to perform final evaluation.")
        return

    require(
        not OUTPUT.exists(),
        "Evaluation directory already exists. "
        "Refusing to overwrite previous results."
    )

    print("=" * 60)
    print("VISORA V3 FINAL TEST EVALUATION")
    print("=" * 60)

    experiments, fingerprint = v.prepare_data()

    X, y, train_idx, val_idx = experiments["fusion"]

    test_path = (
        v.cfg.SPLIT_DIR / "final" / "test_idx.npy"
    )

    test_idx = np.load(
        test_path,
        allow_pickle=False
    )

    require(
        len(test_idx) == 178010,
        "Unexpected test sample count"
    )

    require(
        np.intersect1d(train_idx, test_idx).size == 0,
        "Train-test overlap"
    )

    require(
        np.intersect1d(val_idx, test_idx).size == 0,
        "Validation-test overlap"
    )

    require(
        len(np.unique(test_idx)) == len(test_idx),
        "Duplicate test indices"
    )

    require(
        len(np.unique(y[test_idx])) == 365,
        "Missing test categories"
    )

    print("[PASS] Test split integrity")

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    identity = checkpoint["identity"]
    config = identity["config"]

    require(
        identity["dataset"] == fingerprint,
        "Dataset fingerprint mismatch"
    )

    require(
        identity["encoder"] == "fusion",
        "Incorrect encoder"
    )

    require(
        not identity["smoke"],
        "Smoke checkpoint rejected"
    )

    require(
        checkpoint["epoch"] == 20,
        "Unexpected selected checkpoint"
    )

    require(
        config["input_dim"] == 1280
        and config["num_classes"] == 365,
        "Invalid architecture"
    )

    model = SceneMLP(
        input_dim=config["input_dim"],
        num_classes=config["num_classes"],
        hidden_layers=config["hidden_layers"],
        dropout=config["dropout"],
        batch_normalization=config["batch_normalization"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    device = v.cfg.DEVICE

    model = model.to(device)
    model.eval()

    criterion = torch.nn.CrossEntropyLoss(
        reduction="sum"
    ).to(device)

    class_names = json.loads(
        (
            v.cfg.METRICS_DIR / "class_names.json"
        ).read_text()
    )

    names = [
        f"{i}: {class_names[str(i)]}"
        for i in range(365)
    ]

    n = len(test_idx)
    batch_size = config["batch_size"]

    targets = np.asarray(
        y[test_idx],
        dtype=np.int64
    )

    predictions = np.empty(
        (n, 5),
        dtype=np.int64
    )

    probabilities = np.empty(
        (n, 5),
        dtype=np.float32
    )

    total_loss = 0.0

    print("[PASS] Model loaded")
    print("Device:", device)
    print("Test samples:", n)
    print("Categories:", len(names))
    print("Best epoch:", checkpoint["epoch"])

    OUTPUT.mkdir(parents=True, exist_ok=False)

    save_json(
        OUTPUT / "evaluation_identity.json",
        {
            "model": "VISORA V3 Fusion",
            "dataset_fingerprint": fingerprint,
            "checkpoint_sha256": v.file_hash(CHECKPOINT),
            "test_indices_sha256": v.file_hash(test_path),
            "best_epoch": checkpoint["epoch"],
            "samples": n,
            "classes": 365
        }
    )

    start_time = time.perf_counter()

    with torch.inference_mode():

        for start in tqdm(
            range(0, n, batch_size),
            desc="Final test evaluation"
        ):

            end = min(start + batch_size, n)

            ids = test_idx[start:end]

            features = torch.from_numpy(
                X[ids]
            ).to(device)

            labels = torch.from_numpy(
                targets[start:end].copy()
            ).to(device)

            logits = model(features)

            require(
                torch.isfinite(logits).all().item(),
                "Non-finite predictions"
            )

            total_loss += criterion(
                logits,
                labels
            ).item()

            top = logits.topk(
                5,
                dim=1
            )

            probs = torch.softmax(
                logits,
                dim=1
            )

            top_probs = probs.gather(
                1,
                top.indices
            )

            predictions[start:end] = (
                top.indices.cpu().numpy()
            )

            probabilities[start:end] = (
                top_probs.cpu().numpy()
            )

    elapsed = time.perf_counter() - start_time

    np.savez_compressed(
        OUTPUT / "predictions.npz",
        indices=test_idx,
        targets=targets,
        top5_indices=predictions,
        top5_probabilities=probabilities
    )

    predicted = predictions[:, 0]

    def topk(k):
        return float(
            (
                predictions[:, :k]
                == targets[:, None]
            ).any(axis=1).mean()
        )

    report = classification_report(
        targets,
        predicted,
        labels=np.arange(365),
        target_names=names,
        output_dict=True,
        zero_division=0
    )

    cm = confusion_matrix(
        targets,
        predicted,
        labels=np.arange(365)
    )

    require(
        int(cm.sum()) == n,
        "Confusion matrix count mismatch"
    )

    np.save(
        OUTPUT / "confusion_matrix.npy",
        cm
    )

    save_json(
        OUTPUT / "classification_report.json",
        report
    )

    results = {
        "model": "VISORA V3 Fusion MLP",
        "split": "test",
        "samples": n,
        "classes": 365,
        "best_epoch": checkpoint["epoch"],
        "accuracy": topk(1),
        "top3": topk(3),
        "top5": topk(5),
        "macro_precision":
            report["macro avg"]["precision"],
        "macro_recall":
            report["macro avg"]["recall"],
        "macro_f1":
            report["macro avg"]["f1-score"],
        "weighted_precision":
            report["weighted avg"]["precision"],
        "weighted_recall":
            report["weighted avg"]["recall"],
        "weighted_f1":
            report["weighted avg"]["f1-score"],
        "loss": total_loss / n,
        "correct_predictions":
            int((predicted == targets).sum()),
        "incorrect_predictions":
            int((predicted != targets).sum()),
        "evaluation_seconds": elapsed,
        "cached_features_per_second": n / elapsed
    }

    require(
        results["accuracy"]
        <= results["top3"]
        <= results["top5"],
        "Invalid top-k accuracy ordering"
    )

    save_json(
        OUTPUT / "test_metrics.json",
        results
    )

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)

    print(json.dumps(results, indent=2))

    print("\nResults saved to:", OUTPUT)
    print("[PASS] FINAL EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
