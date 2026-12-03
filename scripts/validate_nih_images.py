
import csv
from pathlib import Path
from PIL import Image

DATASET = Path(r"E:\AI-Research\datasets\NIH_ChestXray14")
IMAGE_DIR = DATASET / "images"
METADATA = DATASET / "Data_Entry_2017_v2020.csv"
MANIFEST = DATASET / "manifests" / "required_images.csv"

with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
    required = [row["Image Index"] for row in csv.DictReader(f)]

with METADATA.open(encoding="utf-8-sig", newline="") as f:
    metadata = {
        row["Image Index"]: row
        for row in csv.DictReader(f)
    }

valid = []
invalid = []
missing = []
view_counts = {"AP": 0, "PA": 0, "Other": 0}

for filename in required:
    path = IMAGE_DIR / filename

    if not path.exists():
        missing.append(filename)
        continue

    try:
        with Image.open(path) as image:
            image.verify()

        valid.append(filename)

        view = metadata.get(filename, {}).get("View Position", "Other")
        if view in view_counts:
            view_counts[view] += 1
        else:
            view_counts["Other"] += 1

    except Exception as error:
        invalid.append((filename, str(error)))

print("\n=== NIH IMAGE VALIDATION ===")
print("Required:", len(required))
print("Valid images:", len(valid))
print("Missing:", len(missing))
print("Invalid:", len(invalid))
print("View distribution:", view_counts)

if invalid:
    print("\nInvalid examples:", invalid[:5])
