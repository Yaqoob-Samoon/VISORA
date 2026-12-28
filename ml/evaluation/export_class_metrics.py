"""Export aggregate counts only. Does not run inference."""
import json
from pathlib import Path
import numpy as np

def export(root):
    metrics = root / "artifacts/metrics"
    folder = metrics / "v3_final_test"
    cm = np.load(folder / "confusion_matrix.npy", allow_pickle=False)
    report = json.loads((folder / "test_metrics.json").read_text())
    names = json.loads((metrics / "class_names.json").read_text())
    if (cm.shape != (365, 365) or cm.dtype.kind not in 'iu' or (cm < 0).any()
            or report["split"] != "test" or report["best_epoch"] != 20
            or int(cm.sum()) != report["samples"] or report["samples"] != 178010
            or int(cm.trace()) != report["correct_predictions"] or int(cm.trace()) != 102075
            or int(cm.sum()-cm.trace()) != report["incorrect_predictions"]):
        raise ValueError("Expected the original V3 epoch 20 test matrix")
    support = cm.sum(1)
    predicted = cm.sum(0)
    if not support.all():
        raise ValueError("Missing class")
    diag = cm.diagonal()
    for key, value in {
        "macro_precision": (diag / np.maximum(predicted, 1)).mean(),
        "macro_recall": (diag / support).mean(),
        "macro_f1": (2 * diag / (support + predicted)).mean()
    }.items():
        if not np.isclose(value, report[key], atol=1e-8, rtol=0):
            raise ValueError("Metric mismatch: " + key)
    labels = [names[str(i)] for i in range(365)]
    classes = json.loads((folder / "classification_report.json").read_text())
    for i, name in enumerate(labels):
        if classes[f"{i}: {name}"]["support"] != support[i]:
            raise ValueError("Class mapping or support mismatch")
    data = {"names": labels, "matrix": cm.tolist()}
    out = root / "frontend/public/visora-v3-classes.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",",":")))
    tmp.replace(out)
    print("PASS: 365 classes, 178010 samples, 102075 correct, 75935 errors")
    print(out)

if __name__ == "__main__":
    export(Path(__file__).resolve().parents[2])
