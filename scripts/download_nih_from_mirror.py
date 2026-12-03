from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
from PIL import Image
import csv
import os
import time

ROOT = Path(r"E:\AI-Research\datasets\NIH_ChestXray14")
MANIFEST = ROOT / "manifests" / "required_images.csv"
IMAGE_DIR = ROOT / "images"
LOG = ROOT / "downloads" / "mirror_download_log.csv"

BASE_URL = "https://nih-chest-x-rays.s3.us-east-2.amazonaws.com/images_1024x1024/"
WORKERS = 4
RETRIES = 3

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
LOG.parent.mkdir(parents=True, exist_ok=True)

with MANIFEST.open("r", newline="", encoding="utf-8-sig") as f:
    names = sorted({
        row["Image Index"].strip()
        for row in csv.DictReader(f)
        if row.get("Image Index", "").strip()
    })

existing = [n for n in names if (IMAGE_DIR / n).is_file()]
missing = [n for n in names if not (IMAGE_DIR / n).is_file()]

print(f"Manifest images: {len(names)}")
print(f"Already present: {len(existing)}")
print(f"To download: {len(missing)}")
print(f"Workers: {WORKERS}")

def download_one(name):
    destination = IMAGE_DIR / name
    temp = destination.with_suffix(destination.suffix + ".part")
    url = BASE_URL + name

    for attempt in range(1, RETRIES + 1):
        try:
            req = Request(url, headers={"User-Agent": "CXR-Research/1.0"})
            with urlopen(req, timeout=60) as response, temp.open("wb") as out:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)

            with Image.open(temp) as img:
                img.verify()

            with Image.open(temp) as img:
                if img.size != (1024, 1024):
                    raise ValueError(f"Unexpected dimensions: {img.size}")
                if img.mode not in ("L", "RGBA"):
                    raise ValueError(f"Unexpected image mode: {img.mode}")

                if img.mode == "RGBA":
                    alpha_min, alpha_max = img.getchannel("A").getextrema()
                    if alpha_min != 255 or alpha_max != 255:
                        raise ValueError("RGBA image contains transparency")

            os.replace(temp, destination)
            return name, "VALID", destination.stat().st_size

        except Exception as exc:
            temp.unlink(missing_ok=True)
            if attempt == RETRIES:
                return name, f"FAILED: {type(exc).__name__}: {exc}", 0
            time.sleep(attempt * 2)

def append_log(rows):
    write_header = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["Image Index", "Status", "Bytes"])
        writer.writerows(rows)

completed = 0
failed = []

with ThreadPoolExecutor(max_workers=WORKERS) as pool:
    futures = [pool.submit(download_one, name) for name in missing]

    for future in as_completed(futures):
        name, status, size = future.result()
        append_log([[name, status, size]])
        completed += 1

        if status != "VALID":
            failed.append((name, status))

        if completed % 100 == 0 or completed == len(missing):
            print(
                f"Progress: {completed}/{len(missing)} | "
                f"Valid: {completed - len(failed)} | Failed: {len(failed)}"
            )

print("\nDOWNLOAD SUMMARY")
print(f"Valid downloads this run: {completed - len(failed)}")
print(f"Failed downloads: {len(failed)}")

if failed:
    print("\nFailed filenames:")
    for name, reason in failed:
        print(name, reason)

remaining = [n for n in names if not (IMAGE_DIR / n).is_file()]
print(f"\nManifest files still missing: {len(remaining)}")
