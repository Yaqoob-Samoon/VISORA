from huggingface_hub import HfApi, hf_hub_download
from pathlib import Path
import pyarrow.parquet as pq
import json
import time
import shutil

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data/raw/places365"
METRICS_DIR = BASE_DIR / "artifacts/metrics"

DATA_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

DATASET_ID = "ljnlonoljpiljm/places365-256px"
REVISION = "2bcb4953a4cd2081ace0c81c97081891551128a2"

print("=" * 60)
print("VISORA - FULL DATASET DOWNLOADER")
print("=" * 60)

api = HfApi()

info = api.dataset_info(
    DATASET_ID,
    revision=REVISION,
    files_metadata=True
)

files = sorted(
    [f for f in info.siblings
     if f.rfilename.endswith(".parquet")],
    key=lambda f: f.rfilename
)

total_size = sum(f.size for f in files)
free_space = shutil.disk_usage(DATA_DIR).free

print("Total files:", len(files))
print("Dataset size:", round(total_size / 1024**3, 2), "GiB")
print("Free storage:", round(free_space / 1024**3, 2), "GiB")

def valid_file(path, expected_size):
    if not path.exists():
        return False
    if path.stat().st_size != expected_size:
        return False
    try:
        return pq.ParquetFile(path).metadata.num_rows > 0
    except Exception:
        return False

remaining = sum(
    f.size for f in files
    if not valid_file(DATA_DIR / f.rfilename, f.size)
)

if free_space < remaining + 5 * 1024**3:
    raise RuntimeError("Insufficient free storage.")

completed = []
failed = []
start = time.time()

for index, file in enumerate(files, start=1):

    filename = file.rfilename
    local_path = DATA_DIR / filename

    print("\n" + "=" * 60)
    print(f"FILE {index}/{len(files)}")
    print(filename)

    if valid_file(local_path, file.size):
        print("Already downloaded. Skipping.")
        completed.append(filename)

    else:
        success = False

        for attempt in range(1, 4):
            try:
                print(f"Download attempt {attempt}/3")

                hf_hub_download(
                    repo_id=DATASET_ID,
                    filename=filename,
                    repo_type="dataset",
                    revision=REVISION,
                    local_dir=DATA_DIR,
                    force_download=local_path.exists()
                )

                if not valid_file(local_path, file.size):
                    raise RuntimeError("File validation failed.")

                completed.append(filename)
                success = True

                print("Download completed successfully.")
                break

            except Exception as error:
                print("Error:", error)

                if attempt < 3:
                    print("Retrying in 15 seconds...")
                    time.sleep(15)

        if not success:
            failed.append(filename)

    progress = {
        "dataset": DATASET_ID,
        "revision": REVISION,
        "total_files": len(files),
        "completed_files": len(completed),
        "failed_files": failed,
        "completed": completed,
        "progress_percent": round(
            len(completed) / len(files) * 100, 2
        )
    }

    checkpoint = METRICS_DIR / "download_progress.json"
    temp = checkpoint.with_suffix(".tmp")

    with open(temp, "w") as f:
        json.dump(progress, f, indent=4)

    temp.replace(checkpoint)

    print("Overall progress:",
          progress["progress_percent"], "%")

elapsed = (time.time() - start) / 60

print("\n" + "=" * 60)
print("DOWNLOAD SUMMARY")
print("=" * 60)
print("Completed:", len(completed))
print("Failed:", len(failed))
print("Elapsed minutes:", round(elapsed, 2))

if failed:
    print("Run the script again to retry failed files.")
    raise SystemExit(1)

print("ALL DATASET FILES DOWNLOADED SUCCESSFULLY")
