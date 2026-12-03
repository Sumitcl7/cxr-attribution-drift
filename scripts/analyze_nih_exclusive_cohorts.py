import argparse
from pathlib import Path

import pandas as pd


LABELS = [
    "No Finding",
    "Infiltration",
    "Effusion",
    "Atelectasis",
    "Nodule",
    "Mass",
    "Pneumothorax",
    "Consolidation",
    "Pleural_Thickening",
    "Cardiomegaly",
    "Emphysema",
    "Edema",
    "Fibrosis",
    "Pneumonia",
    "Hernia",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze NIH AP-only vs PA-only patient cohorts."
    )

    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Path to NIH metadata CSV.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.csv is None:
        data_root = Path.cwd()

        # Try project environment variable first.
        import os

        env_root = os.environ.get("CXR_DATA_ROOT")

        if env_root:
            csv_path = (
                Path(env_root)
                / "NIH_ChestXray14"
                / "Data_Entry_2017_v2020.csv"
            )
        else:
            raise SystemExit(
                "CXR_DATA_ROOT is not set.\n"
                "Run with --csv <path> instead."
            )
    else:
        csv_path = args.csv

    if not csv_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {csv_path}")

    print("=" * 80)
    print("NIH EXCLUSIVE AP/PA COHORT ANALYSIS")
    print("=" * 80)

    df = pd.read_csv(csv_path)

    print(f"\nMetadata rows: {len(df):,}")
    print(f"Unique patients: {df['Patient ID'].nunique():,}")

    # ------------------------------------------------------------------
    # Determine patient-level view groups
    # ------------------------------------------------------------------

    patient_views = (
        df.groupby("Patient ID")["View Position"]
        .agg(lambda values: set(values))
    )

    pa_only_patients = set(
        patient_views[patient_views == {"PA"}].index
    )

    ap_only_patients = set(
        patient_views[patient_views == {"AP"}].index
    )

    mixed_patients = set(
        patient_views[patient_views == {"AP", "PA"}].index
    )

    print("\n=== PATIENT GROUPS ===")
    print(f"PA-only patients : {len(pa_only_patients):,}")
    print(f"AP-only patients : {len(ap_only_patients):,}")
    print(f"Mixed patients   : {len(mixed_patients):,}")

    # ------------------------------------------------------------------
    # Keep only exclusive-view patients
    # ------------------------------------------------------------------

    df["patient_group"] = df["Patient ID"].map(
        lambda patient_id: (
            "PA-only"
            if patient_id in pa_only_patients
            else (
                "AP-only"
                if patient_id in ap_only_patients
                else "mixed"
            )
        )
    )

    exclusive = df[
        df["patient_group"].isin(["PA-only", "AP-only"])
    ].copy()

    print("\n=== EXCLUSIVE COHORT IMAGE COUNTS ===")
    print(
        exclusive.groupby("patient_group")
        .size()
        .to_string()
    )

    print("\n=== EXCLUSIVE COHORT PATIENT COUNTS ===")
    print(
        exclusive.groupby("patient_group")["Patient ID"]
        .nunique()
        .to_string()
    )

    # ------------------------------------------------------------------
    # Age
    # ------------------------------------------------------------------

    print("\n=== AGE ===")

    age_summary = (
        exclusive.groupby("patient_group")["Patient Age"]
        .agg(
            count="count",
            mean="mean",
            median="median",
            std="std",
            min="min",
            max="max",
        )
        .round(2)
    )

    print(age_summary)

    # ------------------------------------------------------------------
    # Sex
    # ------------------------------------------------------------------

    print("\n=== SEX (%) ===")

    sex_summary = (
        pd.crosstab(
            exclusive["patient_group"],
            exclusive["Patient Sex"],
            normalize="index",
        )
        .mul(100)
        .round(2)
    )

    print(sex_summary)

    # ------------------------------------------------------------------
    # Images per patient
    # ------------------------------------------------------------------

    print("\n=== IMAGES PER PATIENT ===")

    images_per_patient = (
        exclusive.groupby(
            ["patient_group", "Patient ID"]
        )
        .size()
        .reset_index(name="images")
    )

    image_summary = (
        images_per_patient.groupby("patient_group")["images"]
        .agg(
            mean="mean",
            median="median",
            std="std",
            min="min",
            max="max",
        )
        .round(2)
    )

    print(image_summary)

    # Distribution
    print("\nImages-per-patient distribution:")

    distribution = pd.crosstab(
        images_per_patient["images"],
        images_per_patient["patient_group"],
    )

    print(distribution.head(15))

    # ------------------------------------------------------------------
    # Label prevalence
    # ------------------------------------------------------------------

    print("\n=== LABEL PREVALENCE (%) ===")

    rows = []

    for label in LABELS:
        row = {"Label": label}

        for group in ["PA-only", "AP-only"]:
            group_df = exclusive[
                exclusive["patient_group"] == group
            ]

            contains_label = group_df["Finding Labels"].fillna(
                ""
            ).apply(
                lambda value: label in value.split("|")
            )

            row[f"{group} %"] = round(
                contains_label.mean() * 100,
                3,
            )

        rows.append(row)

    label_summary = pd.DataFrame(rows)

    print(
        label_summary.to_string(index=False)
    )

    # ------------------------------------------------------------------
    # No Finding
    # ------------------------------------------------------------------

    print("\n=== NO FINDING ===")

    no_finding = []

    for group in ["PA-only", "AP-only"]:
        group_df = exclusive[
            exclusive["patient_group"] == group
        ]

        percentage = (
            group_df["Finding Labels"]
            .fillna("")
            .apply(lambda value: value == "No Finding")
            .mean()
            * 100
        )

        no_finding.append(
            {
                "Group": group,
                "No Finding %": round(percentage, 3),
            }
        )

    print(
        pd.DataFrame(no_finding).to_string(index=False)
    )

    # ------------------------------------------------------------------
    # Multi-label burden
    # ------------------------------------------------------------------

    print("\n=== NUMBER OF LABELS PER IMAGE ===")

    exclusive["num_labels"] = (
        exclusive["Finding Labels"]
        .fillna("")
        .apply(lambda value: len(value.split("|")))
    )

    multilabel_summary = (
        exclusive.groupby(
            ["patient_group", "num_labels"]
        )
        .size()
        .unstack(fill_value=0)
    )

    print(multilabel_summary)

    # ------------------------------------------------------------------
    # Leakage sanity check
    # ------------------------------------------------------------------

    print("\n=== LEAKAGE SANITY CHECK ===")

    pa_ids = set(
        exclusive.loc[
            exclusive["patient_group"] == "PA-only",
            "Patient ID",
        ]
    )

    ap_ids = set(
        exclusive.loc[
            exclusive["patient_group"] == "AP-only",
            "Patient ID",
        ]
    )

    overlap = pa_ids.intersection(ap_ids)

    print(f"PA-only patient IDs : {len(pa_ids):,}")
    print(f"AP-only patient IDs : {len(ap_ids):,}")
    print(f"Patient overlap     : {len(overlap):,}")

    if overlap:
        print("WARNING: Patient leakage detected!")
    else:
        print("PASS: No patient overlap between AP-only and PA-only.")

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()