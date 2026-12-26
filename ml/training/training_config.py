from pathlib import Path
import random
import json
import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data/processed"
SPLIT_DIR = BASE_DIR / "data/splits"

MODEL_DIR = BASE_DIR / "artifacts/models"
CHECKPOINT_DIR = MODEL_DIR / "checkpoints"

METRICS_DIR = BASE_DIR / "artifacts/metrics"
TRAINING_METRICS_DIR = METRICS_DIR / "training"

PLOTS_DIR = BASE_DIR / "artifacts/plots/training"

for directory in [
    MODEL_DIR,
    CHECKPOINT_DIR,
    TRAINING_METRICS_DIR,
    PLOTS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

SEED = 42

INPUT_DIM = 512
NUM_CLASSES = 365

EXPECTED_SOURCE_ROWS = 1803460
EXPECTED_SHARDS = 39

CLIP_MODEL = "openai/clip-vit-base-patch32"

DATASET_REVISION = (
    "2bcb4953a4cd2081ace0c81c97081891551128a2"
)

def get_device():

    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


DEVICE = get_device()


def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


MODEL_CONFIGS = {

    "logistic_regression": {
        "input_dim": INPUT_DIM,
        "num_classes": NUM_CLASSES,
        "epochs": 15,
        "batch_size": 2048,
        "learning_rate": 0.003,
        "weight_decay": 0.0001,
        "optimizer": "AdamW",
        "loss": "cross_entropy",
        "patience": 3,
        "min_delta": 0.0005
    },

    "linear_svm": {
        "input_dim": INPUT_DIM,
        "num_classes": NUM_CLASSES,
        "epochs": 15,
        "batch_size": 2048,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "optimizer": "AdamW",
        "loss": "multiclass_hinge",
        "margin": 1.0,
        "patience": 3,
        "min_delta": 0.0005
    },

    "mlp": {
        "input_dim": INPUT_DIM,
        "num_classes": NUM_CLASSES,
        "hidden_layers": [1024, 512],
        "dropout": 0.30,
        "batch_normalization": True,
        "activation": "ReLU",
        "epochs": 25,
        "batch_size": 1024,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "optimizer": "AdamW",
        "loss": "cross_entropy",
        "patience": 5,
        "min_delta": 0.0005
    }
}

TRAINING_POLICY = {
    "seed": SEED,
    "feature_precision": "float32",
    "label_precision": "int64",
    "selection_metric": "validation_macro_f1",
    "shuffle_training": True,
    "shuffle_validation": False,
    "save_best_model": True,
    "save_latest_checkpoint": True,
    "early_stopping": True,
    "test_during_training": False,
    "mixed_precision": False,
    "num_workers": 0
}


def verify_final_dataset():

    validation_file = (
        METRICS_DIR /
        "independent_validation_final.json"
    )

    cleaning_file = (
        METRICS_DIR /
        "cleaning_report_final.json"
    )

    if not validation_file.exists():
        raise RuntimeError(
            "Final validation report is missing."
        )

    if not cleaning_file.exists():
        raise RuntimeError(
            "Final cleaning report is missing."
        )

    with open(validation_file) as f:
        validation = json.load(f)

    with open(cleaning_file) as f:
        cleaning = json.load(f)

    if validation["stage"] != "final":
        raise RuntimeError("Partial validation detected.")

    if not validation["validation_passed"]:
        raise RuntimeError("Validation failed.")

    if validation["failed_checks"] != 0:
        raise RuntimeError("Failed validation checks.")

    if validation["total_classes"] != NUM_CLASSES:
        raise RuntimeError("Incorrect class count.")

    if validation["exact_duplicate_leakage"]:
        raise RuntimeError("Duplicate leakage detected.")

    if cleaning["source_rows"] != EXPECTED_SOURCE_ROWS:
        raise RuntimeError("Incomplete source dataset.")

    if cleaning["completed_shards"] != EXPECTED_SHARDS:
        raise RuntimeError("Incomplete embedding shards.")

    if cleaning["clean_samples"] != validation["total_samples"]:
        raise RuntimeError("Sample count mismatch.")

    required_files = [
        DATA_DIR / "consolidated_final/features.npy",
        DATA_DIR / "consolidated_final/labels.npy",
        SPLIT_DIR / "final/train_idx.npy",
        SPLIT_DIR / "final/val_idx.npy",
        SPLIT_DIR / "final/test_idx.npy"
    ]

    for file in required_files:
        if not file.exists():
            raise FileNotFoundError(file)

    return validation


if __name__ == "__main__":

    set_seed()

    print("=" * 60)
    print("VISORA - TRAINING CONFIGURATION")
    print("=" * 60)

    print("Selected device:", DEVICE)
    print("Random seed:", SEED)
    print("Input dimensions:", INPUT_DIM)
    print("Target classes:", NUM_CLASSES)
    print("Source images:", EXPECTED_SOURCE_ROWS)
    print("Models configured:", len(MODEL_CONFIGS))

    for name, config in MODEL_CONFIGS.items():

        print("\n" + "-" * 50)
        print("MODEL:", name.upper())

        for key, value in config.items():
            print(f"{key}: {value}")

    configuration = {
        "dataset_revision": DATASET_REVISION,
        "clip_model": CLIP_MODEL,
        "source_images": EXPECTED_SOURCE_ROWS,
        "device": str(DEVICE),
        "models": MODEL_CONFIGS,
        "training_policy": TRAINING_POLICY
    }

    output = TRAINING_METRICS_DIR / "training_config.json"

    with open(output, "w") as f:
        json.dump(configuration, f, indent=4)

    print("\nConfiguration saved successfully.")

    try:
        verify_final_dataset()
        print("Final training prerequisites available.")

    except (RuntimeError, FileNotFoundError) as error:

        print("\nFinal training status: NOT READY")
        print("Reason:", error)
        print("Expected while extraction is running.")

    print("\nCONFIGURATION COMPLETED")
