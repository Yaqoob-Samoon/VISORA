from pathlib import Path
import numpy as np
import argparse
import json
import time

BASE_DIR = Path(__file__).resolve().parents[2]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--stage",
    choices=["partial", "final"],
    default="partial"
)

args = parser.parse_args()
stage = args.stage

DATA_DIR = BASE_DIR / "data/processed"
DATASET_DIR = DATA_DIR / f"consolidated_{stage}"
SPLIT_DIR = BASE_DIR / "data/splits" / stage
METRICS_DIR = BASE_DIR / "artifacts/metrics"

start = time.time()

print("=" * 60)
print("VISORA - INDEPENDENT DATASET VALIDATION")
print("=" * 60)

X = np.load(
    DATASET_DIR / "features.npy",
    mmap_mode="r"
)

y = np.load(
    DATASET_DIR / "labels.npy",
    mmap_mode="r"
)

train = np.load(SPLIT_DIR / "train_idx.npy")
val = np.load(SPLIT_DIR / "val_idx.npy")
test = np.load(SPLIT_DIR / "test_idx.npy")

with np.load(
    DATA_DIR / f"clean_manifest_{stage}.npz",
    allow_pickle=False
) as manifest:

    hashes = manifest["hashes"]
    original_labels = manifest["labels"]
    shard_ids = manifest["shard_ids"]
    row_ids = manifest["row_ids"]

total = len(y)
classes = np.unique(y)

checks = {}

def check(name, condition):

    passed = bool(condition)
    checks[name] = passed

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")

    if not passed:
        raise ValueError(f"Validation failed: {name}")


print("\n1. DATASET STRUCTURE")

check("Dataset is nonempty", total > 0)
check("Feature dimensions", X.shape == (total, 512))
check("Feature precision", X.dtype == np.float32)
check("Label datatype", y.dtype == np.int16)
check("Label range", np.all((y >= 0) & (y < 365)))
check("Manifest hash count", len(hashes) == total)
check("Label consistency", np.array_equal(y, original_labels))

if stage == "final":

    check(
        "All 365 categories present",
        np.array_equal(classes, np.arange(365))
    )

    check(
        "All 39 shards represented",
        np.array_equal(np.unique(shard_ids), np.arange(39))
    )


print("\n2. SAMPLE ID INTEGRITY")

source_ids = (
    shard_ids.astype(np.int64) * 1000000
    + row_ids.astype(np.int64)
)

check(
    "Unique original sample references",
    len(np.unique(source_ids)) == total
)


print("\n3. SPLIT INDEX VALIDATION")

splits = {
    "train": train,
    "validation": val,
    "test": test
}

for name, indices in splits.items():

    check(
        f"{name}: integer indices",
        np.issubdtype(indices.dtype, np.integer)
    )

    check(
        f"{name}: valid index range",
        np.all((indices >= 0) & (indices < total))
    )

    check(
        f"{name}: no repeated indices",
        len(np.unique(indices)) == len(indices)
    )

    check(
        f"{name}: all classes present",
        np.array_equal(np.unique(y[indices]), classes)
    )


print("\n4. DATA LEAKAGE VALIDATION")

check(
    "Train-validation index separation",
    np.intersect1d(train, val).size == 0
)

check(
    "Train-test index separation",
    np.intersect1d(train, test).size == 0
)

check(
    "Validation-test index separation",
    np.intersect1d(val, test).size == 0
)

combined = np.concatenate([train, val, test])

check(
    "Complete dataset coverage",
    np.array_equal(
        np.sort(combined),
        np.arange(total)
    )
)

check(
    "No exact duplicate image hashes globally",
    len(np.unique(hashes)) == total
)


print("\n5. STRATIFICATION VALIDATION")

overall_counts = np.bincount(y, minlength=365)

for name, indices in splits.items():

    actual_counts = np.bincount(
        y[indices],
        minlength=365
    )

    expected_counts = (
        overall_counts * len(indices) / total
    )

    deviation = np.max(
        np.abs(actual_counts - expected_counts)
    )

    check(
        f"{name}: stratified class distribution",
        deviation <= 2.0
    )

check(
    "Training ratio approximately 80%",
    abs(len(train) / total - 0.8) <= 0.001
)

check(
    "Validation ratio approximately 10%",
    abs(len(val) / total - 0.1) <= 0.001
)

check(
    "Testing ratio approximately 10%",
    abs(len(test) / total - 0.1) <= 0.001
)


print("\n6. NUMERICAL FEATURE VALIDATION")

batch_size = 8192

invalid_values = 0
invalid_norms = 0

for i in range(0, total, batch_size):

    batch = X[i:i + batch_size]

    invalid_values += int(
        np.sum(~np.isfinite(batch))
    )

    norms = np.linalg.norm(batch, axis=1)

    invalid_norms += int(
        np.sum(
            ~np.isclose(
                norms,
                1.0,
                atol=1e-4
            )
        )
    )

check(
    "No NaN or infinite values",
    invalid_values == 0
)

check(
    "All embeddings normalized",
    invalid_norms == 0
)

results = {
    "stage": stage,
    "validation_passed": all(checks.values()),
    "total_checks": len(checks),
    "passed_checks": sum(checks.values()),
    "failed_checks": len(checks) - sum(checks.values()),
    "total_samples": total,
    "total_classes": len(classes),
    "training_samples": len(train),
    "validation_samples": len(val),
    "testing_samples": len(test),
    "feature_dimensions": 512,
    "invalid_values": invalid_values,
    "invalid_norms": invalid_norms,
    "exact_duplicate_leakage": False,
    "processing_seconds": round(
        time.time() - start, 3
    ),
    "checks": checks
}

output = (
    METRICS_DIR /
    f"independent_validation_{stage}.json"
)

with open(output, "w") as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 60)
print("FINAL VALIDATION REPORT")
print("=" * 60)

for key, value in results.items():

    if key != "checks":
        print(f"{key}: {value}")

print("\nReport saved:", output)

if stage == "partial":
    print("\nPREVIEW VALIDATION PASSED")
    print("Final dataset validation still required.")
else:
    print("\nFINAL DATASET VALIDATION PASSED")

print("=" * 60)
