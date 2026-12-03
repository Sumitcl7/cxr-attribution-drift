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
        description="Analyze one-image-per-patient NIH AP-only vs PA-only cohorts."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="Path to NIH metadata CSV.",
    )
    return parser.parse_args()


def label_vector(series):
    result = {}
    values = series.fillna("").astype(str)

    for label in LABELS:
        result[label] = values.apply(
            lambda x: label in x.split("|")
        )

    return pd.DataFrame(result, index=series.index)


def main():
    args = parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(args.csv)

    print("=" * 80)
    print("NIH ONE-IMAGE-PER-PATIENT BALANCE ANALYSIS")
    print("=" * 80)

    df = pd.read_csv(args.csv)

    # ---------------------------------------------------------------
    # Patient-level view classification
    # ---------------------------------------------------------------

    patient_views = (
        df.groupby("Patient ID")["View Position"]
        .agg(lambda values: set(values))
    )

    pa_only = set(
        patient_views[patient_views == {"PA"}].index
    )

    ap_only = set(
        patient_views[patient_views == {"AP"}].index
    )

    print("\n=== PATIENT COUNTS ===")
    print(f"PA-only: {len(pa_only):,}")
    print(f"AP-only: {len(ap_only):,}")

    df["patient_group"] = df["Patient ID"].map(
        lambda x: (
            "PA-only"
            if x in pa_only
            else "AP-only"
            if x in ap_only
            else "mixed"
        )
    )

    exclusive = df[
        df["patient_group"].isin(["PA-only", "AP-only"])
    ].copy()

    # ---------------------------------------------------------------
    # Deterministic one-image-per-patient selection
    # ---------------------------------------------------------------
    #
    # Sort by Patient ID and Image Index.
    # Then select the first image for every patient.
    #
    # This is deliberately simple and deterministic.
    # We are NOT matching yet.
    # ---------------------------------------------------------------

    one_per_patient = (
        exclusive
        .sort_values(["Patient ID", "Image Index"])
        .drop_duplicates("Patient ID", keep="first")
        .copy()
    )

    print("\n=== ONE-IMAGE-PER-PATIENT COHORT ===")
    print(
        one_per_patient.groupby("patient_group")["Patient ID"]
        .nunique()
        .to_string()
    )

    print("\nImages:")
    print(
        one_per_patient.groupby("patient_group")
        .size()
        .to_string()
    )

    # ---------------------------------------------------------------
    # Age
    # ---------------------------------------------------------------

    print("\n=== AGE ===")

    age = (
        one_per_patient.groupby("patient_group")["Patient Age"]
        .agg(
            count="count",
            mean="mean",
            median="median",
            std="std",
            min="min",
            max="max",
        )
        .round(3)
    )

    print(age)

    # ---------------------------------------------------------------
    # Sex
    # ---------------------------------------------------------------

    print("\n=== SEX (%) ===")

    sex = (
        pd.crosstab(
            one_per_patient["patient_group"],
            one_per_patient["Patient Sex"],
            normalize="index",
        )
        .mul(100)
        .round(3)
    )

    print(sex)

    # ---------------------------------------------------------------
    # Label prevalence
    # ---------------------------------------------------------------

    print("\n=== LABEL PREVALENCE (%) ===")

    rows = []

    for label in LABELS:
        row = {"Label": label}

        for group in ["PA-only", "AP-only"]:
            subset = one_per_patient[
                one_per_patient["patient_group"] == group
            ]

            prevalence = (
                subset["Finding Labels"]
                .fillna("")
                .apply(
                    lambda value: label in value.split("|")
                )
                .mean()
                * 100
            )

            row[f"{group} %"] = round(prevalence, 3)

        rows.append(row)

    label_table = pd.DataFrame(rows)

    print(label_table.to_string(index=False))

    # ---------------------------------------------------------------
    # Multi-label burden
    # ---------------------------------------------------------------

    print("\n=== NUMBER OF LABELS PER IMAGE ===")

    one_per_patient["num_labels"] = (
        one_per_patient["Finding Labels"]
        .fillna("")
        .apply(lambda value: len(value.split("|")))
    )

    print(
        pd.crosstab(
            one_per_patient["patient_group"],
            one_per_patient["num_labels"],
        )
    )

    # ---------------------------------------------------------------
    # Standardized Mean Difference for age
    # ---------------------------------------------------------------

    print("\n=== AGE STANDARDIZED MEAN DIFFERENCE ===")

    pa_age = one_per_patient.loc[
        one_per_patient["patient_group"] == "PA-only",
        "Patient Age",
    ].astype(float)

    ap_age = one_per_patient.loc[
        one_per_patient["patient_group"] == "AP-only",
        "Patient Age",
    ].astype(float)

    pooled_sd = (
        (
            (len(pa_age) - 1) * pa_age.var()
            + (len(ap_age) - 1) * ap_age.var()
        )
        / (len(pa_age) + len(ap_age) - 2)
    ) ** 0.5

    age_smd = (
        (ap_age.mean() - pa_age.mean())
        / pooled_sd
    )

    print(f"Age SMD (AP - PA): {age_smd:.4f}")

    # ---------------------------------------------------------------
    # Sex standardized difference
    # ---------------------------------------------------------------

    print("\n=== SEX DIFFERENCE ===")

    sex_fraction = (
        pd.crosstab(
            one_per_patient["patient_group"],
            one_per_patient["Patient Sex"],
            normalize="index",
        )
    )

    for sex_value in sorted(
        one_per_patient["Patient Sex"].dropna().unique()
    ):
        pa_fraction = sex_fraction.loc[
            "PA-only", sex_value
        ]

        ap_fraction = sex_fraction.loc[
            "AP-only", sex_value
        ]

        print(
            f"{sex_value}: "
            f"AP={ap_fraction:.4f}, "
            f"PA={pa_fraction:.4f}, "
            f"difference={ap_fraction - pa_fraction:+.4f}"
        )

    # ---------------------------------------------------------------
    # Disease prevalence differences
    # ---------------------------------------------------------------

    print("\n=== ABSOLUTE LABEL PREVALENCE DIFFERENCE ===")

    comparison = label_table.copy()

    comparison["Absolute difference"] = (
        comparison["AP-only %"]
        - comparison["PA-only %"]
    ).abs()

    comparison = comparison.sort_values(
        "Absolute difference",
        ascending=False,
    )

    print(
        comparison.to_string(index=False)
    )

    # ---------------------------------------------------------------
    # Patient overlap sanity check
    # ---------------------------------------------------------------

    print("\n=== LEAKAGE CHECK ===")

    pa_ids = set(
        one_per_patient.loc[
            one_per_patient["patient_group"] == "PA-only",
            "Patient ID",
        ]
    )

    ap_ids = set(
        one_per_patient.loc[
            one_per_patient["patient_group"] == "AP-only",
            "Patient ID",
        ]
    )

    overlap = pa_ids & ap_ids

    print(f"PA patients: {len(pa_ids):,}")
    print(f"AP patients: {len(ap_ids):,}")
    print(f"Overlap: {len(overlap):,}")

    if len(overlap) == 0:
        print("PASS: No patient overlap.")
    else:
        print("FAIL: Patient overlap detected.")

    print("\n" + "=" * 80)
    print("BALANCE ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()