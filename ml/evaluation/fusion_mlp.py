import gc
import json
import time

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import f1_score

from ml.training.models import SceneMLP

from ml.training.training_config import (
    DEVICE,
    set_seed,
)

from ml.evaluation.feature_fusion import (
    KEY,
    load_sample,
    load_encoder,
    validate,
)


ROOT = Path(__file__).resolve().parents[2]

OUTPUT = ROOT / "artifacts/metrics/fusion_mlp.json"

SEEDS = [42, 123, 2026]

EPOCHS = 30
BATCH_SIZE = 1024
PATIENCE = 7

EXPERIMENTS = [
    ("b32",),
    ("dino",),
    ("b32", "dino"),
    ("b16", "dino"),
    ("b32", "b16", "dino")
]


@torch.inference_mode()
def evaluate(model, x, y):

    model.eval()

    predictions = []
    top5_hits = 0

    for start in range(0, len(x), BATCH_SIZE):

        inputs = x[start:start + BATCH_SIZE]
        targets = y[start:start + BATCH_SIZE]

        logits = model(inputs)

        if not torch.isfinite(logits).all():
            raise RuntimeError("Invalid validation logits")

        top5 = logits.topk(5, dim=1).indices

        predictions.append(
            top5[:, 0].cpu().numpy()
        )

        top5_hits += (
            top5 == targets[:, None]
        ).any(dim=1).sum().item()

    pred = np.concatenate(predictions)
    target = y.cpu().numpy()

    return {
        "accuracy": float((pred == target).mean()),
        "top5": float(top5_hits / len(target)),
        "macro_f1": float(
            f1_score(
                target,
                pred,
                average="macro",
                zero_division=0
            )
        ),
        "weighted_f1": float(
            f1_score(
                target,
                pred,
                average="weighted",
                zero_division=0
            )
        )
    }


def train(x_train, y_train, x_val, y_val, seed):

    set_seed(seed)

    model = SceneMLP(
        input_dim=x_train.shape[1],
        num_classes=365,
        hidden_layers=[1024, 512],
        dropout=0.30,
        batch_normalization=True
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3
    )

    criterion = nn.CrossEntropyLoss()

    generator = torch.Generator()
    generator.manual_seed(seed)

    best = None
    stale = 0
    history = []

    started = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):

        model.train()

        order = torch.randperm(
            len(x_train),
            generator=generator
        ).to(DEVICE)

        loss_sum = torch.zeros((), device=DEVICE)
        correct = torch.zeros(
            (), dtype=torch.long, device=DEVICE
        )

        lr = optimizer.param_groups[0]["lr"]

        for start in range(0, len(order), BATCH_SIZE):

            idx = order[start:start + BATCH_SIZE]

            inputs = x_train[idx]
            targets = y_train[idx]

            optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)

            loss = criterion(logits, targets)

            loss.backward()
            optimizer.step()

            loss_sum += loss.detach() * len(idx)

            correct += (
                logits.detach().argmax(dim=1) == targets
            ).sum()

        train_loss = loss_sum.item() / len(x_train)

        if not np.isfinite(train_loss):
            raise RuntimeError("Invalid training loss")

        metrics = evaluate(model, x_val, y_val)

        record = {
            "epoch": epoch,
            "learning_rate": lr,
            "train_loss": train_loss,
            "train_accuracy": correct.item() / len(x_train),
            **metrics
        }

        history.append(record)

        scheduler.step(metrics["macro_f1"])

        if (
            best is None
            or metrics["macro_f1"] > best["macro_f1"]
        ):
            best = record.copy()
            stale = 0
        else:
            stale += 1

        print(
            f"Epoch {epoch:02d} | "
            f"Train {record['train_accuracy']:.2%} | "
            f"Val {metrics['accuracy']:.2%} | "
            f"F1 {metrics['macro_f1']:.5f} | "
            f"Best {best['macro_f1']:.5f}",
            flush=True
        )

        if stale >= PATIENCE:
            print("Early stopping")
            break

    return {
        "seed": seed,
        "best": best,
        "history": history,
        "seconds": time.perf_counter() - started
    }


def save(results):

    report = {
        "sample": KEY,
        "training": 73000,
        "validation": 18250,
        "seeds": SEEDS,
        "maximum_epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "patience": PATIENCE,
        "selection_metric": "macro_f1",
        "hidden_layers": [1024, 512],
        "dropout": 0.30,
        "optimizer": "AdamW",
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "results": results
    }

    temporary = OUTPUT.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False
        )
    )

    temporary.replace(OUTPUT)


def main():

    print("=" * 70)
    print("VISORA - MULTI-ENCODER NEURAL NETWORK BENCHMARK")
    print("=" * 70)

    print("Device:", DEVICE)
    print("Seeds:", SEEDS)

    ids, training, shards, labels = load_sample()

    features = {}

    for name in ["b32", "b16", "dino"]:

        features[name] = load_encoder(
            name,
            ids,
            shards
        )

        print("Loaded:", name, features[name].shape)

    y_train = torch.from_numpy(
        labels[training].astype(np.int64)
    ).to(DEVICE)

    y_val = torch.from_numpy(
        labels[~training].astype(np.int64)
    ).to(DEVICE)

    results = []

    started = time.perf_counter()

    for names in EXPERIMENTS:

        name = " + ".join(names)

        print("\n" + "=" * 70)
        print("EXPERIMENT:", name)
        print("=" * 70)

        if len(names) == 1:

            x = features[names[0]]

        else:

            x = np.concatenate(
                [features[key] for key in names],
                axis=1
            )

            x /= np.sqrt(np.float32(len(names)))

        validate(x, len(ids), x.shape[1])

        x_train = torch.from_numpy(
            x[training]
        ).to(DEVICE)

        x_val = torch.from_numpy(
            x[~training]
        ).to(DEVICE)

        print("Input dimensions:", x.shape[1])

        runs = []

        for seed in SEEDS:

            print("\nSeed:", seed, flush=True)

            run = train(
                x_train,
                y_train,
                x_val,
                y_val,
                seed
            )

            runs.append(run)

            print(
                f"Best epoch: {run['best']['epoch']} | "
                f"Accuracy: {run['best']['accuracy']:.3%} | "
                f"Macro F1: {run['best']['macro_f1']:.6f}"
            )

            gc.collect()

            if DEVICE.type == "mps":
                torch.mps.empty_cache()

        summary = {}

        for metric in [
            "accuracy",
            "top5",
            "macro_f1",
            "weighted_f1"
        ]:

            values = [
                run["best"][metric]
                for run in runs
            ]

            summary[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1))
            }

        result = {
            "name": name,
            "dimensions": int(x.shape[1]),
            "summary": summary,
            "runs": runs
        }

        results.append(result)

        save(results)

        print("\nEXPERIMENT SUMMARY")

        print(
            "Mean accuracy:",
            f"{summary['accuracy']['mean']:.3%}"
        )

        print(
            "Mean Macro F1:",
            f"{summary['macro_f1']['mean']:.6f}"
        )

        del x, x_train, x_val

        gc.collect()

        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    ranked = sorted(
        results,
        key=lambda item: item["summary"]["macro_f1"]["mean"],
        reverse=True
    )

    print("\n" + "=" * 85)
    print("FINAL NEURAL NETWORK BENCHMARK")
    print("=" * 85)

    print(
        f"{'Encoder':<25}"
        f"{'Top-1':>12}"
        f"{'Top-5':>12}"
        f"{'Macro F1':>14}"
        f"{'F1 Std':>12}"
    )

    for result in ranked:

        s = result["summary"]

        print(
            f"{result['name']:<25}"
            f"{s['accuracy']['mean']:>12.3%}"
            f"{s['top5']['mean']:>12.3%}"
            f"{s['macro_f1']['mean']:>14.6f}"
            f"{s['macro_f1']['std']:>12.6f}"
        )

    baseline = results[0]["summary"]
    best = ranked[0]["summary"]

    print("\nBest encoder:", ranked[0]["name"])

    print(
        "Mean Top-1 gain:",
        f"{100 * (best['accuracy']['mean'] - baseline['accuracy']['mean']):+.3f} pp"
    )

    print(
        "Mean Macro F1 gain:",
        f"{best['macro_f1']['mean'] - baseline['macro_f1']['mean']:+.6f}"
    )

    print(
        "Total minutes:",
        round((time.perf_counter() - started) / 60, 2)
    )

    print("Results saved:", OUTPUT)
    print("NEURAL NETWORK BENCHMARK COMPLETED")


if __name__ == "__main__":
    main()
