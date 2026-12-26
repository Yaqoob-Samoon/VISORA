import gc
import hashlib
import json
import time

from pathlib import Path

import numpy as np

from ml.preprocessing.benchmark_v3 import score, validate


ROOT = Path(__file__).resolve().parents[2]

KEY = (
    "23773246a5e3449349a01ae4da26cb92"
    "8129a222356100a6576ce030bf209207"
)

CACHE = ROOT / "artifacts/embeddings/v3_benchmark" / KEY[:16]

REPORTS = ROOT / "artifacts/metrics/v3_benchmark" / KEY[:16]

DATA = ROOT / "data/processed/consolidated_final"

OUTPUT = ROOT / "artifacts/metrics/feature_fusion.json"

DIMENSIONS = {
    "b32": 512,
    "b16": 512,
    "dino": 768
}

EXPERIMENTS = [
    ("b32",),
    ("b16",),
    ("dino",),
    ("b32", "dino"),
    ("b16", "dino"),
    ("b32", "b16", "dino")
]


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def load_sample():

    keys = [
        "indices",
        "training",
        "shards",
        "rows",
        "hashes",
        "labels"
    ]

    with np.load(
        CACHE / "sample.npz",
        allow_pickle=False
    ) as sample:

        arrays = [sample[key] for key in keys]

    digest = hashlib.sha256(
        b"".join(x.tobytes() for x in arrays)
    ).hexdigest()

    require(digest == KEY, "Sample identity mismatch")

    ids, training, shards, rows, hashes, labels = arrays

    require(
        all(x.shape == (91250,) for x in arrays),
        "Unexpected sample shape"
    )

    require(training.dtype == np.bool_, "Invalid role mask")

    require(training.sum() == 73000, "Training count mismatch")

    require((~training).sum() == 18250, "Validation count mismatch")

    require(
        len(np.unique(ids)) == len(ids),
        "Duplicate sample indices"
    )

    require(
        len(np.unique(hashes)) == len(ids),
        "Duplicate image hashes"
    )

    require(
        np.array_equal(np.unique(shards), np.arange(39)),
        "Incorrect shard coverage"
    )

    require(
        np.array_equal(
            np.lexsort((rows, shards)),
            np.arange(len(ids))
        ),
        "Incorrect sample ordering"
    )

    source_labels = np.load(
        DATA / "labels.npy",
        mmap_mode="r"
    )

    require(
        ids.min() >= 0 and ids.max() < len(source_labels),
        "Invalid source indices"
    )

    require(
        np.array_equal(source_labels[ids], labels),
        "Source labels mismatch"
    )

    for role, mask, count in [
        ("train", training, 200),
        ("val", ~training, 50)
    ]:

        split = np.load(
            ROOT / "data/splits/final" / f"{role}_idx.npy"
        )

        require(
            np.isin(ids[mask], split).all(),
            f"{role} membership mismatch"
        )

        require(
            np.array_equal(
                np.bincount(labels[mask], minlength=365),
                np.full(365, count)
            ),
            f"{role} class balance mismatch"
        )

    print("[PASS] Sample identity")
    print("[PASS] Training and validation membership")
    print("[PASS] Image hash uniqueness")
    print("[PASS] Class distribution")
    print("[PASS] Source label alignment")

    return ids, training, shards, labels


def load_encoder(name, ids, shards):

    dim = DIMENSIONS[name]

    if name == "b32":

        features = np.load(
            DATA / "features.npy",
            mmap_mode="r"
        )[ids]

        validate(features, len(ids), dim)

        return features

    folder = CACHE / name

    meta = json.loads(
        (folder / "encoder.json").read_text()
    )

    reference = json.loads(
        (REPORTS / f"{name}.json").read_text()
    )

    require(
        meta["sample"] == KEY
        and reference["sample"] == KEY,
        f"{name} sample mismatch"
    )

    require(
        meta["revision"] == reference["revision"]
        and meta["repo"] == reference["repo"],
        f"{name} encoder mismatch"
    )

    features = np.empty(
        (len(ids), dim),
        dtype=np.float32
    )

    for shard in np.unique(shards):

        positions = np.flatnonzero(shards == shard)

        file = folder / f"{int(shard):02d}.npz"

        with np.load(file, allow_pickle=False) as part:

            require(
                str(part["sample"]) == KEY,
                f"{name} shard sample mismatch"
            )

            require(
                str(part["revision"]) == meta["revision"],
                f"{name} shard revision mismatch"
            )

            block = part["features"]

            validate(block, len(positions), dim)

            features[positions] = block

    validate(features, len(ids), dim)

    return features


def main():

    print("=" * 75)
    print("VISORA - MULTI-ENCODER FEATURE FUSION")
    print("=" * 75)

    started = time.perf_counter()

    ids, training, shards, labels = load_sample()

    print("\nTraining images:", int(training.sum()))
    print("Validation images:", int((~training).sum()))
    print("Classes:", len(np.unique(labels)))
    print("Classifier: Ridge alpha=1.0")

    features = {}

    print("\nLOADING CACHED FEATURES")

    for name in DIMENSIONS:

        features[name] = load_encoder(
            name,
            ids,
            shards
        )

        x = features[name]

        print(
            f"[PASS] {name:6} | "
            f"{x.shape} | "
            f"{x.nbytes / 1024**2:.1f} MiB"
        )

    results = []

    for names in EXPERIMENTS:

        name = " + ".join(names)

        print("\n" + "-" * 65)
        print("Evaluating:", name, flush=True)

        experiment_start = time.perf_counter()

        if len(names) == 1:

            x = features[names[0]]

        else:

            x = np.concatenate(
                [features[key] for key in names],
                axis=1
            )

            x /= np.sqrt(np.float32(len(names)))

        validate(x, len(ids), x.shape[1])

        metrics = score(
            x,
            labels,
            training
        )

        elapsed = time.perf_counter() - experiment_start

        if len(names) == 1:

            reference = json.loads(
                (REPORTS / f"{names[0]}.json").read_text()
            )

            require(
                reference["sample"] == KEY,
                "Reference sample mismatch"
            )

            for metric in ["top1", "top5", "macro_f1"]:

                require(
                    abs(metrics[metric] - reference[metric])
                    < 0.0002,
                    f"{name} baseline mismatch: {metric}"
                )

            print("[PASS] Original benchmark reproduced")

        result = {
            "name": name,
            "encoders": list(names),
            "dimensions": int(x.shape[1]),
            "top1": float(metrics["top1"]),
            "top5": float(metrics["top5"]),
            "macro_f1": float(metrics["macro_f1"]),
            "seconds": elapsed
        }

        results.append(result)

        print("Dimensions:", result["dimensions"])
        print("Top-1:", f"{result['top1']:.3%}")
        print("Top-5:", f"{result['top5']:.3%}")
        print("Macro F1:", f"{result['macro_f1']:.6f}")
        print("Seconds:", round(elapsed, 2))

        del x
        gc.collect()

    print("\n" + "=" * 80)
    print("FINAL FEATURE FUSION RESULTS")
    print("=" * 80)

    print(
        f"{'Encoder':<25}"
        f"{'Dim':>7}"
        f"{'Top-1':>12}"
        f"{'Top-5':>12}"
        f"{'Macro F1':>13}"
        f"{'Seconds':>10}"
    )

    ranked = sorted(
        results,
        key=lambda item: item["macro_f1"],
        reverse=True
    )

    for result in ranked:

        print(
            f"{result['name']:<25}"
            f"{result['dimensions']:>7}"
            f"{result['top1']:>12.3%}"
            f"{result['top5']:>12.3%}"
            f"{result['macro_f1']:>13.6f}"
            f"{result['seconds']:>10.2f}"
        )

    best = ranked[0]

    b32 = results[0]

    best_single = max(
        results[:3],
        key=lambda item: item["macro_f1"]
    )

    print("\nBEST CONFIGURATION")
    print("Encoder:", best["name"])
    print("Dimensions:", best["dimensions"])

    print(
        "Top-1 gain vs B/32:",
        f"{(best['top1'] - b32['top1']) * 100:+.3f} pp"
    )

    print(
        "Top-1 gain vs best single encoder:",
        f"{(best['top1'] - best_single['top1']) * 100:+.3f} pp"
    )

    print(
        "Macro F1 gain vs B/32:",
        f"{best['macro_f1'] - b32['macro_f1']:+.6f}"
    )

    print(
        "Macro F1 gain vs best single encoder:",
        f"{best['macro_f1'] - best_single['macro_f1']:+.6f}"
    )

    output = {
        "sample": KEY,
        "training": int(training.sum()),
        "validation": int((~training).sum()),
        "classes": 365,
        "probe": "Ridge one-hot alpha=1",
        "fusion": "equal-weight normalized concatenation",
        "selection_metric": "macro_f1",
        "results": results,
        "best": best,
        "best_single": best_single,
        "total_seconds": time.perf_counter() - started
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

    print(
        "\nTotal seconds:",
        round(output["total_seconds"], 2)
    )

    print("Results saved:", OUTPUT)
    print("FEATURE FUSION BENCHMARK COMPLETED")


if __name__ == "__main__":
    main()
