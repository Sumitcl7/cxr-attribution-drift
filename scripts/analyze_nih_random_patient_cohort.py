from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze a fixed-seed random one-image-per-patient NIH cohort."
    )
    parser.add_argument(
        "--csv",
        required=True,
        help="Path to NIH Data_Entry_2017 CSV.",
    )
    parser.add_argument(
        "--output",
        default="artifacts/nih_random_patient_cohort_seed42.csv",
        help="Output CSV path.",
    )
    return parser.parse_args()


def standardize_age(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def calculate_age_smd(ap_age: pd.Series, pa_age: pd.Series) -> float:
    ap_mean = ap_age.mean()
    pa_mean = pa_age.mean()

    ap_var = ap_age.var(ddof=1)
    pa_var = pa_age.var(ddof=1)

    pooled_sd = np.sqrt((ap_var + pa_var) / 2)

    if pooled_sd == 0:
        return 0.0

    return float((ap_mean - pa_mean) / pooled_sd)


def parse_labels(value: str) -> list[str]:
    return [x.strip() for x in str(value).split("|") if x.strip()]


def main() -> None:
    args = parse_args()

    csv_path = Path(args.csv)
    output_path = Path(args.output)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required_columns = [
        "Image Index",
        "Finding Labels",
        "Patient ID",
        "Patient Age",
        "Patient Sex",
        "View Position",
    ]

    missing = [c for c in required_columns if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # ------------------------------------------------------------------
    # Basic cleanup
    # ------------------------------------------------------------------
    df["Patient Age"] = standardize_age(df["Patient Age"])

    # Keep only frontal AP/PA images.
    df = df[df["View Position"].isin(["AP", "PA"])].copy()

    # ------------------------------------------------------------------
    # Identify patients who have ONLY AP or ONLY PA images.
    #
    # This prevents the same patient from appearing in both groups.
    # ------------------------------------------------------------------
    patient_views = (
        df.groupby("Patient ID")["View Position"]
        .agg(lambda x: set(x))
        .reset_index(name="views")
    )

    ap_only_patients = set(
        patient_views.loc[
            patient_views["views"].apply(lambda x: x == {"AP"}),
            "Patient ID",
        ]
    )

    pa_only_patients = set(
        patient_views.loc[
            patient_views["views"].apply(lambda x: x == {"PA"}),
            "Patient ID",
        ]
    )

    eligible = df[
        df["Patient ID"].isin(ap_only_patients | pa_only_patients)
    ].copy()

    eligible["patient_group"] = np.where(
        eligible["Patient ID"].isin(ap_only_patients),
        "AP-only",
        "PA-only",
    )

    # ------------------------------------------------------------------
    # Fixed-seed random selection:
    # exactly ONE image per patient.
    #
    # The seed is explicitly fixed so the cohort can be reproduced.
    # ------------------------------------------------------------------
    rng = np.random.default_rng(SEED)

    selected_indices = []

    for _, patient_df in eligible.groupby("Patient ID", sort=True):
        indices = patient_df.index.to_numpy()

        selected_index = rng.choice(indices)

        selected_indices.append(selected_index)

    cohort = eligible.loc[selected_indices].copy()

    # Stable ordering for reproducibility.
    cohort = cohort.sort_values(
        ["patient_group", "Patient ID", "Image Index"]
    ).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Leakage check
    # ------------------------------------------------------------------
    ap_patients = set(
        cohort.loc[
            cohort["patient_group"] == "AP-only",
            "Patient ID",
        ]
    )

    pa_patients = set(
        cohort.loc[
            cohort["patient_group"] == "PA-only",
            "Patient ID",
        ]
    )

    overlap = ap_patients & pa_patients

    # ------------------------------------------------------------------
    # Basic counts
    # ------------------------------------------------------------------
    print("=" * 80)
    print("NIH FIXED-SEED RANDOM ONE-IMAGE-PER-PATIENT ANALYSIS")
    print("=" * 80)

    print()
    print(f"RANDOM SEED: {SEED}")

    print()
    print("=== PATIENT COUNTS ===")
    print(f"AP-only: {len(ap_patients):,}")
    print(f"PA-only: {len(pa_patients):,}")

    print()
    print("=== ONE-IMAGE-PER-PATIENT COHORT ===")
    print(cohort["patient_group"].value_counts().sort_index())

    print()
    print("Images:")
    print(cohort["patient_group"].value_counts().sort_index())

    # ------------------------------------------------------------------
    # Age
    # ------------------------------------------------------------------
    print()
    print("=== AGE ===")

    age_summary = (
        cohort.groupby("patient_group")["Patient Age"]
        .agg(["count", "mean", "median", "std", "min", "max"])
    )

    print(age_summary.round(3))

    ap_age = cohort.loc[
        cohort["patient_group"] == "AP-only",
        "Patient Age",
    ].dropna()

    pa_age = cohort.loc[
        cohort["patient_group"] == "PA-only",
        "Patient Age",
    ].dropna()

    age_smd = calculate_age_smd(ap_age, pa_age)

    # ------------------------------------------------------------------
    # Sex
    # ------------------------------------------------------------------
    print()
    print("=== SEX (%) ===")

    sex_table = pd.crosstab(
        cohort["patient_group"],
        cohort["Patient Sex"],
        normalize="index",
    ) * 100

    print(sex_table.round(3))

    # ------------------------------------------------------------------
    # Disease labels
    # ------------------------------------------------------------------
    all_labels: set[str] = set()

    for value in cohort["Finding Labels"]:
        all_labels.update(parse_labels(value))

    all_labels = sorted(all_labels)

    prevalence_rows = []

    for label in all_labels:
        row = {"Label": label}

        for group in ["PA-only", "AP-only"]:
            group_df = cohort[cohort["patient_group"] == group]

            contains_label = group_df["Finding Labels"].apply(
                lambda x: label in parse_labels(x)
            )

            row[f"{group} %"] = contains_label.mean() * 100

        row["Absolute difference"] = abs(
            row["PA-only %"] - row["AP-only %"]
        )

        prevalence_rows.append(row)

    prevalence = pd.DataFrame(prevalence_rows)

    prevalence = prevalence.sort_values(
        "Absolute difference",
        ascending=False,
    )

    print()
    print("=== LABEL PREVALENCE (%) ===")
    print(prevalence.round(3).to_string(index=False))

    # ------------------------------------------------------------------
    # Number of labels per image
    # ------------------------------------------------------------------
    cohort["num_labels"] = cohort["Finding Labels"].apply(
        lambda x: len(parse_labels(x))
    )

    label_count_table = pd.crosstab(
        cohort["patient_group"],
        cohort["num_labels"],
    )

    print()
    print("=== NUMBER OF LABELS PER IMAGE ===")
    print(label_count_table)

    # ------------------------------------------------------------------
    # Balance metrics
    # ------------------------------------------------------------------
    print()
    print("=== AGE STANDARDIZED MEAN DIFFERENCE ===")
    print(f"Age SMD (AP - PA): {age_smd:.4f}")

    print()
    print("=== SEX DIFFERENCE ===")

    for sex in ["F", "M"]:
        ap_fraction = (
            cohort.loc[
                cohort["patient_group"] == "AP-only",
                "Patient Sex",
            ]
            .eq(sex)
            .mean()
        )

        pa_fraction = (
            cohort.loc[
                cohort["patient_group"] == "PA-only",
                "Patient Sex",
            ]
            .eq(sex)
            .mean()
        )

        print(
            f"{sex}: "
            f"AP={ap_fraction:.4f}, "
            f"PA={pa_fraction:.4f}, "
            f"difference={ap_fraction - pa_fraction:+.4f}"
        )

    print()
    print("=== ABSOLUTE LABEL PREVALENCE DIFFERENCE ===")
    print(prevalence.round(3).to_string(index=False))

    # ------------------------------------------------------------------
    # Leakage
    # ------------------------------------------------------------------
    print()
    print("=== LEAKAGE CHECK ===")
    print(f"AP patients: {len(ap_patients):,}")
    print(f"PA patients: {len(pa_patients):,}")
    print(f"Overlap: {len(overlap):,}")

    if overlap:
        print("FAIL: Patient overlap detected.")
    else:
        print("PASS: No patient overlap.")

    # ------------------------------------------------------------------
    # One-image-per-patient verification
    # ------------------------------------------------------------------
    images_per_patient = cohort.groupby("Patient ID").size()

    print()
    print("=== ONE-IMAGE-PER-PATIENT CHECK ===")
    print(
        f"Maximum images per patient: "
        f"{images_per_patient.max()}"
    )

    if images_per_patient.max() == 1:
        print("PASS: Exactly one image per patient.")
    else:
        print("FAIL: More than one image selected for a patient.")

    # ------------------------------------------------------------------
    # Save frozen candidate cohort
    # ------------------------------------------------------------------
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cohort.to_csv(output_path, index=False)

    print()
    print("=== OUTPUT ===")
    print(f"Saved cohort: {output_path}")

    print()
    print("=" * 80)
    print("RANDOM COHORT ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()