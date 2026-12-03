
import argparse
import csv
import tarfile
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--archives", nargs="+", required=True)
    args = parser.parse_args()

    root = Path(args.dataset)
    manifest_path = root / "manifests" / "required_images.csv"
    image_dir = root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    with manifest_path.open(encoding="utf-8-sig", newline="") as f:
        required = {
            row["Image Index"]
            for row in csv.DictReader(f)
        }

    extracted = 0

    for archive_name in args.archives:
        archive_path = root / "downloads" / archive_name

        if not archive_path.is_file():
            print(f"SKIPPED: {archive_name} not found")
            continue

        print(f"\nInspecting {archive_name}")

        with tarfile.open(archive_path, "r:gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue

                filename = Path(member.name).name

                if filename not in required:
                    continue

                destination = image_dir / filename

                if destination.exists():
                    continue

                source = tar.extractfile(member)
                if source is None:
                    continue

                with source, destination.open("wb") as output:
                    output.write(source.read())

                extracted += 1

                if extracted % 50 == 0:
                    print(f"New images extracted: {extracted}")

        print(f"Finished: {archive_name}")

    present = sum(
        1 for filename in required
        if (image_dir / filename).is_file()
    )

    print("\n=== EXTRACTION SUMMARY ===")
    print(f"Required images: {len(required)}")
    print(f"Newly extracted this run: {extracted}")
    print(f"Available images: {present}")
    print(f"Still missing: {len(required) - present}")

if __name__ == "__main__":
    main()
