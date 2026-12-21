"""Validate a real representation manifest before analysis."""
import csv
import sys
from pathlib import Path

REQUIRED = {"sample_id", "patient_id", "split", "view_position",
            "weak_label", "model", "representation", "artifact_path"}

def main(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(row for row in f if not row.lstrip().startswith("#"))
        fields = set(reader.fieldnames or [])
        missing = REQUIRED - fields
        if missing:
            raise SystemExit(f"Missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise SystemExit("Manifest contains no data rows.")
    for i, row in enumerate(rows, start=2):
        for key in REQUIRED:
            if not row.get(key, "").strip():
                raise SystemExit(f"Row {i}: empty required field {key}")
    # A patient must not occur in more than one split.
    patient_splits = {}
    for row in rows:
        patient_splits.setdefault(row["patient_id"], set()).add(row["split"])
    leaked = [p for p, splits in patient_splits.items() if len(splits) > 1]
    if leaked:
        raise SystemExit(f"Patient leakage detected for {len(leaked)} patient IDs.")
    print(f"Manifest structure OK: {len(rows)} records; patient split check passed.")
    print("This validates metadata structure only, not the scientific validity of the experiment.")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/validate_manifest.py path/to/manifest.csv")
    main(Path(sys.argv[1]))
