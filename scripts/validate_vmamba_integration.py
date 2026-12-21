from pathlib import Path
import numpy as np
import pandas as pd

import scripts.run_repeated_matched_drift_experiment as rep
import scripts.run_label_matched_drift_experiment as base

SOURCE_ROOT = Path(
    r"E:\AI-Research\experiment-results\vmamba_external_handoff"
    r"\artifacts\vmamba_nih_v3\representations"
)

OUTPUT_ROOT = Path(
    r"E:\AI-Research\experiment-results"
) / "vmamba_repeated_matched_experiment"

SPLITS = ["train", "validation", "test"]

COLUMN_MAP = {
    "Image Index": "image_name",
    "Patient ID": "patient_id",
    "View Position": "view",
    "label_binary": "true_label",
}

def load_vmamba():
    spaces = {"output": {}, "embedding": {}}
    metadata = {}

    for split in SPLITS:
        folder = SOURCE_ROOT / split

        npz_path = folder / f"vmamba_v3_{split}_representations.npz"
        csv_path = folder / f"vmamba_v3_{split}_metadata.csv"

        if not npz_path.is_file() or not csv_path.is_file():
            raise FileNotFoundError(f"Missing VMamba files for {split}")

        df = pd.read_csv(csv_path).rename(columns=COLUMN_MAP)

        required = [
            "image_name", "patient_id", "view", "true_label"
        ]

        if not all(c in df.columns for c in required):
            raise ValueError(f"{split}: required metadata columns missing")

        with np.load(npz_path, allow_pickle=True) as data:
            labels = data["labels"]
            names = data["image_names"].astype(str)
            patients = data["patient_ids"].astype(str)
            views = data["views"].astype(str)

            checks = {
                "image_name": names,
                "patient_id": patients,
                "view": views,
                "true_label": labels,
            }

            for column, values in checks.items():
                actual = df[column].astype(str).to_numpy()
                expected = values.astype(str)

                if not np.array_equal(actual, expected):
                    raise ValueError(
                        f"{split}: {column} alignment failed"
                    )

            logits = data["logits"]
            embeddings = data["embeddings"]

            if not np.isfinite(logits).all():
                raise ValueError(f"{split}: non-finite logits")

            if not np.isfinite(embeddings).all():
                raise ValueError(f"{split}: non-finite embeddings")

            spaces["output"][split] = (
                logits.reshape(-1, 1).astype(np.float64)
            )

            spaces["embedding"][split] = (
                embeddings.astype(np.float64)
            )

        df["view"] = df["view"].astype(str).str.upper()
        df["patient_id"] = df["patient_id"].astype(str)
        df["true_label"] = df["true_label"].astype(int)

        metadata[split] = df

        print(
            f"{split.upper()}: rows={len(df)}, "
            f"output={spaces['output'][split].shape}, "
            f"embedding={spaces['embedding'][split].shape}, "
            f"views={df['view'].value_counts().to_dict()}"
        )

    if len(metadata["train"].query("view == 'PA'")) != 1355:
        raise ValueError("Training PA reference must contain 1355 samples")

    return spaces, metadata


def main():
    print("VMAMBA INTEGRATION VALIDATION")
    print("=" * 55)

    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite: "
            f"{OUTPUT_ROOT}"
        )

    spaces, metadata = load_vmamba()

    for replicate in range(rep.N_REPLICATES):
        cohorts = rep.select_replicate_cohorts(
            metadata,
            replicate,
        )

        if set(cohorts) != {
            "validation_pa", "test_pa", "test_ap"
        }:
            raise ValueError("Unexpected cohort structure")

    print("\nAll 30 cohort selections validated.")
    print("Feature spaces:", list(spaces))
    print("Output directory:", OUTPUT_ROOT)
    print("\nVALIDATION PASSED. No drift experiment was run.")


if __name__ == "__main__":
    main()
