from huggingface_hub import HfApi
from pathlib import Path
import json
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]

METRICS_DIR = BASE_DIR / "artifacts/metrics"
METRICS_DIR.mkdir(parents=True, exist_ok=True)

DATASET_ID = "ljnlonoljpiljm/places365-256px"
REVISION = "2bcb4953a4cd2081ace0c81c97081891551128a2"

print("=" * 60)
print("VISORA - SCENE CATEGORY EXTRACTION")
print("=" * 60)

api = HfApi()

info = api.dataset_info(
    DATASET_ID,
    revision=REVISION
)

metadata = info.card_data.to_dict()

dataset_info = metadata["dataset_info"]

if isinstance(dataset_info, list):
    dataset_info = dataset_info[0]

features = dataset_info["features"]

label_feature = next(
    feature for feature in features
    if feature["name"] == "label"
)

names = label_feature["dtype"]["class_label"]["names"]

if isinstance(names, list):
    class_mapping = {
        str(i): name
        for i, name in enumerate(names)
    }
else:
    class_mapping = {
        str(k): v
        for k, v in names.items()
    }

assert len(class_mapping) == 365
assert set(map(int, class_mapping)) == set(range(365))

with open(METRICS_DIR / "class_names.json", "w") as f:
    json.dump(class_mapping, f, indent=4)

df = pd.DataFrame([
    {
        "class_id": int(k),
        "class_name": v
    }
    for k, v in class_mapping.items()
]).sort_values("class_id")

df.to_csv(
    METRICS_DIR / "class_names.csv",
    index=False
)

print("\nTotal categories:", len(df))

print("\nFIRST 15 CATEGORIES")
print(df.head(15).to_string(index=False))

print("\nLAST 15 CATEGORIES")
print(df.tail(15).to_string(index=False))

print("\nVISORA RELEVANT CATEGORIES")

keywords = [
    "parking", "street", "highway",
    "office", "classroom", "warehouse",
    "airport", "hospital", "station",
    "restaurant", "building", "market",
    "shop", "road", "garage",
    "factory", "library", "corridor"
]

matches = df[
    df["class_name"].str.contains(
        "|".join(keywords),
        case=False,
        na=False
    )
]

print(matches.to_string(index=False))

print("\nRelevant categories found:", len(matches))

print("\nFILES SAVED")
print("artifacts/metrics/class_names.json")
print("artifacts/metrics/class_names.csv")

print("\nCLASS EXTRACTION COMPLETED")
