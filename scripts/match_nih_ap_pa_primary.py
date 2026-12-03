from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


AGE_CALIPER = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create the primary patient-disjoint NIH AP/PA cohort."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input one-image-per-patient cohort CSV.",
    )
    parser.add_argument(
        "--output",
        default="artifacts/nih_primary_ap_pa_cohort.csv",
        help="Output matched cohort CSV.",
    )
    return parser.parse_args()


def calculate_age_smd(
    ap_age: pd.Series,
    pa_age: pd.Series,
) -> float:
    ap_mean = ap_age.mean()
    pa_mean = pa_age.mean()

    ap_var = ap_age.var(ddof=1)
    pa_var = pa_age.var(ddof=1)

    pooled_sd = np.sqrt((ap_var + pa_var) / 2)

    if pooled_sd == 0:
        return 0.0

    return float((ap_mean - pa_mean) / pooled_sd)


def parse_labels(value: str) -> list[str]:
    return [
        x.strip()
        for x in str(value).split("|")
        if x.strip()
    ]


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    df = pd.read_csv(input_path)

    required_columns = [
        "Image Index",
        "Finding Labels",
        "Patient ID",
        "Patient Age",
        "Patient Sex",
        "View Position",
        "patient_group",
    ]

    missing = [
        c for c in required_columns
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # ---------------------------------------------------------------
    # Normalize identifiers immediately.
    # This is important for the uniqueness checks.
    # ---------------------------------------------------------------
    df["Patient ID"] = (
        df["Patient ID"]
        .astype(str)
        .str.strip()
    )

    df["Image Index"] = (
        df["Image Index"]
        .astype(str)
        .str.strip()
    )

    df["Patient Sex"] = (
        df["Patient Sex"]
        .astype(str)
        .str.strip()
    )

    df["Patient Age"] = pd.to_numeric(
        df["Patient Age"],
        errors="coerce",
    )

    # ---------------------------------------------------------------
    # Split cohorts.
    # ---------------------------------------------------------------
    ap = df[
        df["patient_group"] == "AP-only"
    ].copy()

    pa = df[
        df["patient_group"] == "PA-only"
    ].copy()

    if ap.empty or pa.empty:
        raise ValueError(
            "AP-only or PA-only cohort is empty."
        )

    # ---------------------------------------------------------------
    # Sanity check:
    # input should already contain exactly one image per patient.
    # ---------------------------------------------------------------
    ap_counts = ap.groupby("Patient ID").size()
    pa_counts = pa.groupby("Patient ID").size()

    if ap_counts.max() != 1:
        raise ValueError(
            "Input AP cohort contains multiple images "
            "for at least one patient."
        )

    if pa_counts.max() != 1:
        raise ValueError(
            "Input PA cohort contains multiple images "
            "for at least one patient."
        )

    # ---------------------------------------------------------------
    # Sort deterministically.
    # ---------------------------------------------------------------
    ap = ap.sort_values(
        [
            "Patient Age",
            "Patient ID",
            "Image Index",
        ]
    ).reset_index(drop=True)

    pa = pa.sort_values(
        [
            "Patient Age",
            "Patient ID",
            "Image Index",
        ]
    ).reset_index(drop=True)

    # ---------------------------------------------------------------
    # Matching.
    #
    # Rules:
    #   1. Exact sex match
    #   2. Age difference <= 5 years
    #   3. Nearest available age
    #   4. Without replacement
    #
    # AP is the smaller cohort, so AP patients are iterated once.
    # ---------------------------------------------------------------
    used_pa_ids: set[str] = set()

    matched_rows: list[dict] = []

    for _, ap_row in ap.iterrows():

        ap_patient_id = str(
            ap_row["Patient ID"]
        )

        ap_sex = str(
            ap_row["Patient Sex"]
        )

        ap_age = float(
            ap_row["Patient Age"]
        )

        eligible = pa[
            (pa["Patient Sex"] == ap_sex)
            & (
                ~pa["Patient ID"].isin(
                    used_pa_ids
                )
            )
            & (
                (
                    pa["Patient Age"]
                    - ap_age
                ).abs()
                <= AGE_CALIPER
            )
        ].copy()

        if eligible.empty:
            continue

        eligible["age_difference"] = (
            eligible["Patient Age"]
            - ap_age
        ).abs()

        # Deterministic tie-breaking.
        eligible = eligible.sort_values(
            [
                "age_difference",
                "Patient ID",
            ]
        )

        pa_row = eligible.iloc[0]

        pa_patient_id = str(
            pa_row["Patient ID"]
        )

        # -----------------------------------------------------------
        # HARD SAFETY CHECK:
        # Never allow a PA patient to be reused.
        # -----------------------------------------------------------
        if pa_patient_id in used_pa_ids:
            raise RuntimeError(
                f"BUG: PA patient reused: "
                f"{pa_patient_id}"
            )

        used_pa_ids.add(
            pa_patient_id
        )

        matched_rows.append(
            {
                "AP Patient ID":
                    ap_patient_id,
                "AP Image Index":
                    ap_row["Image Index"],
                "AP Age":
                    ap_row["Patient Age"],
                "AP Sex":
                    ap_row["Patient Sex"],
                "AP Finding Labels":
                    ap_row["Finding Labels"],

                "PA Patient ID":
                    pa_patient_id,
                "PA Image Index":
                    pa_row["Image Index"],
                "PA Age":
                    pa_row["Patient Age"],
                "PA Sex":
                    pa_row["Patient Sex"],
                "PA Finding Labels":
                    pa_row["Finding Labels"],

                "Age Difference":
                    abs(
                        ap_age
                        - float(
                            pa_row["Patient Age"]
                        )
                    ),
            }
        )

    matches = pd.DataFrame(
        matched_rows
    )

    if matches.empty:
        raise RuntimeError(
            "No AP/PA pairs were created."
        )

    # ---------------------------------------------------------------
    # HARD VALIDATION OF MATCH TABLE.
    # ---------------------------------------------------------------
    if matches["AP Patient ID"].duplicated().any():
        raise RuntimeError(
            "BUG: AP patient reused."
        )

    if matches["PA Patient ID"].duplicated().any():
        raise RuntimeError(
            "BUG: PA patient reused."
        )

    cross_overlap = (
        set(matches["AP Patient ID"])
        & set(matches["PA Patient ID"])
    )

    if cross_overlap:
        raise RuntimeError(
            "BUG: AP and PA patient IDs overlap: "
            f"{len(cross_overlap)}"
        )

    # ---------------------------------------------------------------
    # Convert matches into long-format cohort.
    # ---------------------------------------------------------------
    ap_rows = pd.DataFrame(
        {
            "Image Index":
                matches["AP Image Index"],
            "Finding Labels":
                matches["AP Finding Labels"],
            "Patient ID":
                matches["AP Patient ID"],
            "Patient Age":
                matches["AP Age"],
            "Patient Sex":
                matches["AP Sex"],
            "View Position":
                "AP",
            "patient_group":
                "AP-only",
        }
    )

    pa_rows = pd.DataFrame(
        {
            "Image Index":
                matches["PA Image Index"],
            "Finding Labels":
                matches["PA Finding Labels"],
            "Patient ID":
                matches["PA Patient ID"],
            "Patient Age":
                matches["PA Age"],
            "Patient Sex":
                matches["PA Sex"],
            "View Position":
                "PA",
            "patient_group":
                "PA-only",
        }
    )

    cohort = pd.concat(
        [
            ap_rows,
            pa_rows,
        ],
        ignore_index=True,
    )

    cohort = cohort.sort_values(
        [
            "patient_group",
            "Patient ID",
        ]
    ).reset_index(drop=True)

    # ---------------------------------------------------------------
    # Final cohort validation.
    # ---------------------------------------------------------------
    images_per_patient = (
        cohort.groupby("Patient ID")
        .size()
    )

    if images_per_patient.max() != 1:
        raise RuntimeError(
            "BUG: Final cohort contains "
            "multiple images for a patient."
        )

    ap_patients = set(
        ap_rows["Patient ID"]
    )

    pa_patients = set(
        pa_rows["Patient ID"]
    )

    overlap = (
        ap_patients & pa_patients
    )

    if overlap:
        raise RuntimeError(
            "BUG: Patient overlap detected."
        )

    if len(ap_patients) != len(pa_patients):
        raise RuntimeError(
            "BUG: Final cohort is not 1:1."
        )

    # ---------------------------------------------------------------
    # Metrics.
    # ---------------------------------------------------------------
    ap_age = ap_rows[
        "Patient Age"
    ].dropna()

    pa_age = pa_rows[
        "Patient Age"
    ].dropna()

    age_smd = calculate_age_smd(
        ap_age,
        pa_age,
    )

    sex_table = pd.crosstab(
        cohort["patient_group"],
        cohort["Patient Sex"],
        normalize="index",
    ) * 100

    # ---------------------------------------------------------------
    # Disease prevalence.
    # ---------------------------------------------------------------
    labels: set[str] = set()

    for value in cohort[
        "Finding Labels"
    ]:
        labels.update(
            parse_labels(value)
        )

    prevalence_rows = []

    for label in sorted(labels):

        ap_contains = ap_rows[
            "Finding Labels"
        ].apply(
            lambda x:
                label in parse_labels(x)
        )

        pa_contains = pa_rows[
            "Finding Labels"
        ].apply(
            lambda x:
                label in parse_labels(x)
        )

        ap_prev = (
            ap_contains.mean() * 100
        )

        pa_prev = (
            pa_contains.mean() * 100
        )

        prevalence_rows.append(
            {
                "Label": label,
                "PA-only %": pa_prev,
                "AP-only %": ap_prev,
                "Absolute difference":
                    abs(
                        pa_prev
                        - ap_prev
                    ),
            }
        )

    prevalence = pd.DataFrame(
        prevalence_rows
    )

    prevalence = prevalence.sort_values(
        "Absolute difference",
        ascending=False,
    )

    # ---------------------------------------------------------------
    # Report.
    # ---------------------------------------------------------------
    print("=" * 80)
    print("NIH PRIMARY AP/PA COHORT — CORRECTED MATCHER")
    print("=" * 80)

    print()
    print("=== MATCHING RULE ===")
    print(
        "Image selection: fixed random seed = 42"
    )
    print(
        "Matching: 1:1 without replacement"
    )
    print(
        "Sex: exact match"
    )
    print(
        f"Age caliper: +/- {AGE_CALIPER} years"
    )
    print(
        "Objective: nearest available age"
    )
    print(
        "Disease labels: NOT used as matching constraint"
    )

    print()
    print("=== MATCHED COHORT SIZE ===")
    print(
        f"AP patients: {len(ap_patients):,}"
    )
    print(
        f"PA patients: {len(pa_patients):,}"
    )
    print(
        f"Total images: {len(cohort):,}"
    )
    print(
        f"Pairs: {len(matches):,}"
    )

    print()
    print("=== RETENTION ===")
    print(
        f"AP retention: "
        f"{len(ap_patients) / len(ap) * 100:.2f}%"
    )
    print(
        f"PA retention: "
        f"{len(pa_patients) / len(pa) * 100:.2f}%"
    )

    print()
    print("=== AGE ===")

    age_summary = (
        cohort.groupby(
            "patient_group"
        )["Patient Age"]
        .agg(
            [
                "count",
                "mean",
                "median",
                "std",
                "min",
                "max",
            ]
        )
    )

    print(
        age_summary.round(3)
    )

    print()
    print(
        f"Age SMD (AP - PA): "
        f"{age_smd:.4f}"
    )

    print()
    print("=== SEX (%) ===")
    print(
        sex_table.round(3)
    )

    print()
    print("=== PAIRED AGE DIFFERENCE ===")

    print(
        matches[
            "Age Difference"
        ]
        .agg(
            [
                "mean",
                "median",
                "max",
            ]
        )
        .round(3)
    )

    print()
    print(
        "=== DISEASE PREVALENCE DIFFERENCES ==="
    )

    print(
        prevalence.round(3)
        .to_string(index=False)
    )

    print()
    print("=== LEAKAGE / UNIQUENESS CHECK ===")

    print(
        f"AP unique patients: "
        f"{len(ap_patients):,}"
    )

    print(
        f"PA unique patients: "
        f"{len(pa_patients):,}"
    )

    print(
        f"AP/PA overlap: "
        f"{len(overlap):,}"
    )

    print(
        f"Maximum images per patient: "
        f"{images_per_patient.max()}"
    )

    print()

    if len(overlap) == 0:
        print(
            "PASS: No AP/PA patient overlap."
        )
    else:
        print(
            "FAIL: AP/PA patient overlap."
        )

    if (
        images_per_patient.max()
        == 1
    ):
        print(
            "PASS: Exactly one image per patient."
        )
    else:
        print(
            "FAIL: Multiple images per patient."
        )

    if (
        len(ap_patients)
        == len(pa_patients)
    ):
        print(
            "PASS: 1:1 patient matching."
        )
    else:
        print(
            "FAIL: Cohort sizes are not 1:1."
        )

    print()
    print("=== BALANCE CRITERIA ===")

    if abs(age_smd) < 0.10:
        print(
            "Age SMD < 0.10: PASS"
        )
    else:
        print(
            "Age SMD < 0.10: FAIL"
        )

    exact_sex = True

    for sex in ["F", "M"]:

        ap_count = (
            ap_rows[
                "Patient Sex"
            ]
            .eq(sex)
            .sum()
        )

        pa_count = (
            pa_rows[
                "Patient Sex"
            ]
            .eq(sex)
            .sum()
        )

        if ap_count != pa_count:
            exact_sex = False

    if exact_sex:
        print(
            "Exact sex balance: PASS"
        )
    else:
        print(
            "Exact sex balance: FAIL"
        )

    print()
    print("=== OUTPUT ===")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    cohort.to_csv(
        output_path,
        index=False,
    )

    print(
        f"Saved cohort: {output_path}"
    )

    print()
    print("=" * 80)
    print(
        "CORRECTED PRIMARY COHORT CONSTRUCTION COMPLETE"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()