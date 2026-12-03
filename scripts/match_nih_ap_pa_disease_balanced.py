from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


AGE_CALIPER = 5
MAX_DISEASE_DISTANCE = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a disease-balanced NIH AP/PA sensitivity cohort."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input fixed-seed one-image-per-patient cohort CSV.",
    )
    parser.add_argument(
        "--output",
        default="artifacts/nih_disease_balanced_sensitivity_cohort.csv",
        help="Output sensitivity cohort CSV.",
    )
    return parser.parse_args()


def parse_labels(value: str) -> set[str]:
    return {
        x.strip()
        for x in str(value).split("|")
        if x.strip()
    }


def calculate_age_smd(
    ap_age: pd.Series,
    pa_age: pd.Series,
) -> float:
    pooled_sd = np.sqrt(
        (
            ap_age.var(ddof=1)
            + pa_age.var(ddof=1)
        )
        / 2
    )

    if pooled_sd == 0:
        return 0.0

    return float(
        (ap_age.mean() - pa_age.mean())
        / pooled_sd
    )


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    df = pd.read_csv(input_path)

    required = [
        "Image Index",
        "Finding Labels",
        "Patient ID",
        "Patient Age",
        "Patient Sex",
        "View Position",
        "patient_group",
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # ---------------------------------------------------------------
    # Normalize identifiers.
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
    # Verify the input itself is one-image-per-patient.
    # ---------------------------------------------------------------
    patient_counts = (
        df.groupby("Patient ID")
        .size()
    )

    if patient_counts.max() != 1:
        raise RuntimeError(
            "Input cohort contains more than one image "
            "for at least one patient."
        )

    ap = df[
        df["patient_group"] == "AP-only"
    ].copy()

    pa = df[
        df["patient_group"] == "PA-only"
    ].copy()

    # ---------------------------------------------------------------
    # Build a fixed 14-disease binary representation.
    # ---------------------------------------------------------------
    disease_labels = sorted(
        {
            label
            for value in df["Finding Labels"]
            for label in parse_labels(value)
        }
    )

    ap_vectors = np.zeros(
        (len(ap), len(disease_labels)),
        dtype=np.int8,
    )

    pa_vectors = np.zeros(
        (len(pa), len(disease_labels)),
        dtype=np.int8,
    )

    label_to_index = {
        label: i
        for i, label in enumerate(disease_labels)
    }

    for i, value in enumerate(
        ap["Finding Labels"]
    ):
        for label in parse_labels(value):
            ap_vectors[
                i,
                label_to_index[label],
            ] = 1

    for i, value in enumerate(
        pa["Finding Labels"]
    ):
        for label in parse_labels(value):
            pa_vectors[
                i,
                label_to_index[label],
            ] = 1

    # ---------------------------------------------------------------
    # Deterministic ordering.
    # ---------------------------------------------------------------
    ap = ap.reset_index(drop=True)
    pa = pa.reset_index(drop=True)

    # ---------------------------------------------------------------
    # Disease-balanced matching.
    #
    # Rules:
    #   1. Exact sex
    #   2. Age difference <= 5 years
    #   3. Disease Hamming distance <= 2
    #   4. One-to-one without replacement
    #   5. Among eligible candidates, minimize:
    #
    #        disease Hamming distance
    #        then age difference
    #
    # The maximum disease distance is fixed BEFORE seeing results.
    # ---------------------------------------------------------------
    used_pa: set[str] = set()
    matches: list[dict] = []

    # Process AP patients deterministically.
    ap_order = ap.sort_values(
        [
            "Patient Age",
            "Patient ID",
        ]
    ).reset_index()

    pa_id_to_index = {
        str(row["Patient ID"]): i
        for i, row in pa.iterrows()
    }

    for _, ap_row in ap_order.iterrows():

        ap_original_index = int(
            ap_row["index"]
        )

        ap_patient_id = str(
            ap_row["Patient ID"]
        )

        ap_age = float(
            ap_row["Patient Age"]
        )

        ap_sex = str(
            ap_row["Patient Sex"]
        )

        # Candidate PA rows.
        candidate_mask = (
            (pa["Patient Sex"] == ap_sex)
            & (
                ~pa["Patient ID"].isin(
                    used_pa
                )
            )
            & (
                (
                    pa["Patient Age"]
                    - ap_age
                ).abs()
                <= AGE_CALIPER
            )
        )

        candidate_indices = np.flatnonzero(
            candidate_mask.to_numpy()
        )

        if len(candidate_indices) == 0:
            continue

        # Calculate disease Hamming distance.
        ap_vector = ap_vectors[
            ap_original_index
        ]

        disease_distances = (
            np.sum(
                np.abs(
                    pa_vectors[
                        candidate_indices
                    ]
                    - ap_vector
                ),
                axis=1,
            )
        )

        candidate_ages = pa.iloc[
            candidate_indices
        ]["Patient Age"].to_numpy()

        age_distances = np.abs(
            candidate_ages - ap_age
        )

        # First filter using the predefined
        # disease-distance threshold.
        valid = (
            disease_distances
            <= MAX_DISEASE_DISTANCE
        )

        if not np.any(valid):
            continue

        valid_indices = (
            candidate_indices[valid]
        )

        valid_disease = (
            disease_distances[valid]
        )

        valid_age = (
            age_distances[valid]
        )

        # Lexicographic deterministic objective:
        # disease distance first, age difference second.
        order = np.lexsort(
            (
                pa.iloc[
                    valid_indices
                ]["Patient ID"].astype(str).to_numpy(),
                valid_age,
                valid_disease,
            )
        )

        selected_position = order[0]
        selected_pa_index = int(
            valid_indices[selected_position]
        )

        pa_row = pa.iloc[
            selected_pa_index
        ]

        pa_patient_id = str(
            pa_row["Patient ID"]
        )

        if pa_patient_id in used_pa:
            raise RuntimeError(
                f"PA patient reused: {pa_patient_id}"
            )

        used_pa.add(pa_patient_id)

        matches.append(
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

                "Disease Hamming Distance":
                    int(
                        np.sum(
                            np.abs(
                                pa_vectors[
                                    selected_pa_index
                                ]
                                - ap_vector
                            )
                        )
                    ),
            }
        )

    matches_df = pd.DataFrame(matches)

    if matches_df.empty:
        raise RuntimeError(
            "No disease-balanced AP/PA pairs were created."
        )

    # ---------------------------------------------------------------
    # Hard uniqueness checks.
    # ---------------------------------------------------------------
    if (
        matches_df["AP Patient ID"]
        .duplicated()
        .any()
    ):
        raise RuntimeError(
            "AP patient reused."
        )

    if (
        matches_df["PA Patient ID"]
        .duplicated()
        .any()
    ):
        raise RuntimeError(
            "PA patient reused."
        )

    ap_patients = set(
        matches_df["AP Patient ID"]
    )

    pa_patients = set(
        matches_df["PA Patient ID"]
    )

    overlap = (
        ap_patients & pa_patients
    )

    if overlap:
        raise RuntimeError(
            "AP/PA patient overlap detected."
        )

    # ---------------------------------------------------------------
    # Long-format cohort.
    # ---------------------------------------------------------------
    ap_rows = pd.DataFrame(
        {
            "Image Index":
                matches_df["AP Image Index"],
            "Finding Labels":
                matches_df["AP Finding Labels"],
            "Patient ID":
                matches_df["AP Patient ID"],
            "Patient Age":
                matches_df["AP Age"],
            "Patient Sex":
                matches_df["AP Sex"],
            "View Position":
                "AP",
            "patient_group":
                "AP-only",
        }
    )

    pa_rows = pd.DataFrame(
        {
            "Image Index":
                matches_df["PA Image Index"],
            "Finding Labels":
                matches_df["PA Finding Labels"],
            "Patient ID":
                matches_df["PA Patient ID"],
            "Patient Age":
                matches_df["PA Age"],
            "Patient Sex":
                matches_df["PA Sex"],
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

    # ---------------------------------------------------------------
    # Final one-image-per-patient check.
    # ---------------------------------------------------------------
    image_counts = (
        cohort.groupby("Patient ID")
        .size()
    )

    if image_counts.max() != 1:
        raise RuntimeError(
            "Final cohort contains multiple images "
            "for at least one patient."
        )

    # ---------------------------------------------------------------
    # Metrics.
    # ---------------------------------------------------------------
    age_smd = calculate_age_smd(
        ap_rows["Patient Age"],
        pa_rows["Patient Age"],
    )

    sex_table = pd.crosstab(
        cohort["patient_group"],
        cohort["Patient Sex"],
        normalize="index",
    ) * 100

    # ---------------------------------------------------------------
    # Disease prevalence.
    # ---------------------------------------------------------------
    prevalence_rows = []

    for label in disease_labels:

        ap_present = ap_rows[
            "Finding Labels"
        ].apply(
            lambda x:
                label in parse_labels(x)
        )

        pa_present = pa_rows[
            "Finding Labels"
        ].apply(
            lambda x:
                label in parse_labels(x)
        )

        ap_prev = (
            ap_present.mean() * 100
        )

        pa_prev = (
            pa_present.mean() * 100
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
    ).sort_values(
        "Absolute difference",
        ascending=False,
    )

    # ---------------------------------------------------------------
    # Report.
    # ---------------------------------------------------------------
    print("=" * 80)
    print("NIH DISEASE-BALANCED SENSITIVITY COHORT")
    print("=" * 80)

    print()
    print("=== PREDEFINED RULES ===")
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
        f"Maximum disease Hamming distance: "
        f"{MAX_DISEASE_DISTANCE}"
    )
    print(
        "Priority: disease distance, then age difference"
    )

    print()
    print("=== COHORT SIZE ===")
    print(
        f"AP patients: {len(ap_patients):,}"
    )
    print(
        f"PA patients: {len(pa_patients):,}"
    )
    print(
        f"Pairs: {len(matches_df):,}"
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
    print(
        f"Age SMD (AP - PA): "
        f"{age_smd:.4f}"
    )

    print(
        "Mean paired age difference: "
        f"{matches_df['Age Difference'].mean():.3f}"
    )

    print()
    print("=== SEX (%) ===")
    print(
        sex_table.round(3)
    )

    print()
    print("=== DISEASE MATCH QUALITY ===")

    print(
        matches_df[
            "Disease Hamming Distance"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print()
    print(
        "Mean disease Hamming distance: "
        f"{matches_df['Disease Hamming Distance'].mean():.3f}"
    )

    print()
    print("=== DISEASE PREVALENCE ===")
    print(
        prevalence.round(3)
        .to_string(index=False)
    )

    print()
    print("=== UNIQUENESS / LEAKAGE ===")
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
        f"{image_counts.max()}"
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
        "DISEASE-BALANCED SENSITIVITY COHORT COMPLETE"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()