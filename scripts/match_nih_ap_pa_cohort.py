import argparse
from pathlib import Path

import numpy as np
import pandas as pd


LABELS = [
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
        description="Construct and evaluate a candidate matched NIH AP/PA cohort."
    )

    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="Path to NIH metadata CSV.",
    )

    parser.add_argument(
        "--age-caliper",
        type=float,
        default=5.0,
        help="Maximum allowed absolute age difference.",
    )

    return parser.parse_args()


def add_label_columns(df):
    labels = df["Finding Labels"].fillna("").astype(str)

    for label in LABELS:
        df[f"label__{label}"] = labels.apply(
            lambda value: int(label in value.split("|"))
        )

    return df


def standardized_mean_difference(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    pooled_sd = np.sqrt(
        (
            ((len(a) - 1) * np.var(a, ddof=1))
            + ((len(b) - 1) * np.var(b, ddof=1))
        )
        / (len(a) + len(b) - 2)
    )

    if pooled_sd == 0:
        return 0.0

    return (np.mean(a) - np.mean(b)) / pooled_sd


def build_exclusive_cohorts(df):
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

    df["patient_group"] = df["Patient ID"].map(
        lambda patient_id: (
            "PA-only"
            if patient_id in pa_only
            else "AP-only"
            if patient_id in ap_only
            else "mixed"
        )
    )

    exclusive = df[
        df["patient_group"].isin(["PA-only", "AP-only"])
    ].copy()

    return exclusive


def select_one_image_per_patient(df):
    # Deterministic selection.
    # We sort by Patient ID and Image Index and retain the first image.
    return (
        df.sort_values(["Patient ID", "Image Index"])
        .drop_duplicates("Patient ID", keep="first")
        .copy()
    )


def distance(pa_row, ap_row):
    """
    Matching distance.

    Components:
      - exact sex match
      - age difference
      - multi-label disease-profile mismatch

    Lower is better.
    """

    if pa_row["Patient Sex"] != ap_row["Patient Sex"]:
        return np.inf

    age_difference = abs(
        float(pa_row["Patient Age"])
        - float(ap_row["Patient Age"])
    )

    pa_labels = np.array(
        [pa_row[f"label__{label}"] for label in LABELS],
        dtype=float,
    )

    ap_labels = np.array(
        [ap_row[f"label__{label}"] for label in LABELS],
        dtype=float,
    )

    # Hamming distance over disease labels.
    disease_difference = np.mean(
        pa_labels != ap_labels
    )

    # Age is measured in years.
    # Disease mismatch is scaled so it contributes meaningfully
    # without overwhelming age.
    return age_difference + 10.0 * disease_difference


def greedy_match(pa_df, ap_df, age_caliper):
    """
    Greedy 1:1 matching without replacement.

    AP patients are the limiting cohort, so each AP patient is
    considered once.

    Candidates must:
      1. have the same sex
      2. satisfy the age caliper

    Among eligible PA patients, the lowest composite distance
    is selected.
    """

    pa_records = pa_df.to_dict("records")
    ap_records = ap_df.to_dict("records")

    available_pa = {
        row["Patient ID"]: row
        for row in pa_records
    }

    matches = []

    # Process AP patients in deterministic order.
    for ap_row in sorted(
        ap_records,
        key=lambda row: (
            row["Patient Sex"],
            float(row["Patient Age"]),
            row["Patient ID"],
        ),
    ):
        candidates = []

        for patient_id, pa_row in available_pa.items():

            if pa_row["Patient Sex"] != ap_row["Patient Sex"]:
                continue

            age_difference = abs(
                float(pa_row["Patient Age"])
                - float(ap_row["Patient Age"])
            )

            if age_difference > age_caliper:
                continue

            d = distance(pa_row, ap_row)

            if np.isfinite(d):
                candidates.append(
                    (d, patient_id, pa_row)
                )

        if not candidates:
            continue

        candidates.sort(
            key=lambda item: (
                item[0],
                item[1],
            )
        )

        best_distance, best_id, best_pa = candidates[0]

        matches.append(
            {
                "AP Patient ID": ap_row["Patient ID"],
                "PA Patient ID": best_pa["Patient ID"],
                "AP Image Index": ap_row["Image Index"],
                "PA Image Index": best_pa["Image Index"],
                "AP Age": ap_row["Patient Age"],
                "PA Age": best_pa["Patient Age"],
                "AP Sex": ap_row["Patient Sex"],
                "PA Sex": best_pa["Patient Sex"],
                "Match Distance": best_distance,
                "Age Difference": abs(
                    float(ap_row["Patient Age"])
                    - float(best_pa["Patient Age"])
                ),
            }
        )

        del available_pa[best_id]

    return pd.DataFrame(matches)


def print_balance(before, matched, matches):
    print("\n" + "=" * 80)
    print("BALANCE BEFORE MATCHING")
    print("=" * 80)

    pa_before = before[
        before["patient_group"] == "PA-only"
    ]

    ap_before = before[
        before["patient_group"] == "AP-only"
    ]

    print("\nPatient counts:")
    print(f"PA-only: {len(pa_before):,}")
    print(f"AP-only: {len(ap_before):,}")

    age_smd_before = standardized_mean_difference(
        ap_before["Patient Age"],
        pa_before["Patient Age"],
    )

    print(f"\nAge SMD: {age_smd_before:.4f}")

    print("\nSex:")
    print(
        pd.crosstab(
            before["patient_group"],
            before["Patient Sex"],
            normalize="index",
        )
        .mul(100)
        .round(2)
    )

    print("\n" + "=" * 80)
    print("MATCHING RESULT")
    print("=" * 80)

    print(f"\nMatched pairs: {len(matches):,}")

    if len(matches) == 0:
        print("No matches found.")
        return

    print(
        f"AP retention: "
        f"{len(matches) / len(ap_before) * 100:.2f}%"
    )

    print(
        f"PA retention: "
        f"{len(matches) / len(pa_before) * 100:.2f}%"
    )

    print(
        f"Mean age difference: "
        f"{matches['Age Difference'].mean():.3f}"
    )

    print(
        f"Median age difference: "
        f"{matches['Age Difference'].median():.3f}"
    )

    print(
        f"Maximum age difference: "
        f"{matches['Age Difference'].max():.3f}"
    )

    print("\n" + "=" * 80)
    print("BALANCE AFTER MATCHING")
    print("=" * 80)

    ap_ids = set(matches["AP Patient ID"])
    pa_ids = set(matches["PA Patient ID"])

    matched_ap = before[
        before["Patient ID"].isin(ap_ids)
    ]

    matched_pa = before[
        before["Patient ID"].isin(pa_ids)
    ]

    age_smd_after = standardized_mean_difference(
        matched_ap["Patient Age"],
        matched_pa["Patient Age"],
    )

    print(f"\nAge SMD before: {age_smd_before:.4f}")
    print(f"Age SMD after : {age_smd_after:.4f}")

    print("\nSex after matching:")

    sex_after = pd.DataFrame(
        {
            "AP": matched_ap["Patient Sex"]
            .value_counts(normalize=True),
            "PA": matched_pa["Patient Sex"]
            .value_counts(normalize=True),
        }
    ).fillna(0)

    print(
        (sex_after * 100).round(3)
    )

    print("\nDisease prevalence after matching:")

    rows = []

    for label in LABELS:
        ap_prev = matched_ap[
            f"label__{label}"
        ].mean() * 100

        pa_prev = matched_pa[
            f"label__{label}"
        ].mean() * 100

        rows.append(
            {
                "Label": label,
                "AP %": round(ap_prev, 3),
                "PA %": round(pa_prev, 3),
                "Absolute Difference (pp)": round(
                    abs(ap_prev - pa_prev),
                    3,
                ),
            }
        )

    disease_balance = pd.DataFrame(rows)

    print(
        disease_balance.sort_values(
            "Absolute Difference (pp)",
            ascending=False,
        ).to_string(index=False)
    )

    print("\n" + "=" * 80)
    print("LEAKAGE CHECK")
    print("=" * 80)

    overlap = ap_ids.intersection(pa_ids)

    print(f"AP matched patients: {len(ap_ids):,}")
    print(f"PA matched patients: {len(pa_ids):,}")
    print(f"Patient overlap: {len(overlap):,}")

    if len(overlap) == 0:
        print("PASS: No patient overlap.")
    else:
        print("FAIL: Patient overlap detected!")


def main():
    args = parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {args.csv}"
        )

    print("=" * 80)
    print("NIH AP/PA CANDIDATE MATCHING")
    print("=" * 80)

    df = pd.read_csv(args.csv)

    print(
        f"\nLoaded {len(df):,} metadata rows."
    )

    exclusive = build_exclusive_cohorts(df)

    one_per_patient = select_one_image_per_patient(
        exclusive
    )

    one_per_patient = add_label_columns(
        one_per_patient
    )

    print("\nOne-image-per-patient cohort:")
    print(
        one_per_patient.groupby("patient_group")[
            "Patient ID"
        ].nunique()
    )

    matches = greedy_match(
        pa_df=one_per_patient[
            one_per_patient["patient_group"] == "PA-only"
        ],
        ap_df=one_per_patient[
            one_per_patient["patient_group"] == "AP-only"
        ],
        age_caliper=args.age_caliper,
    )

    print_balance(
        before=one_per_patient,
        matched=matches,
        matches=matches,
    )

    print("\n" + "=" * 80)
    print("MATCHING ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()