import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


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

INVALID_COST = 1e6


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fast candidate-restricted global AP/PA matching."
    )

    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--age-caliper",
        type=float,
        default=5.0,
    )

    parser.add_argument(
        "--candidates",
        type=int,
        default=25,
        help="Number of closest candidate PA patients retained per AP patient.",
    )

    return parser.parse_args()


def build_exclusive_cohorts(df):
    patient_views = (
        df.groupby("Patient ID")["View Position"]
        .agg(lambda values: set(values))
    )

    pa_ids = set(
        patient_views[patient_views == {"PA"}].index
    )

    ap_ids = set(
        patient_views[patient_views == {"AP"}].index
    )

    df["patient_group"] = df["Patient ID"].map(
        lambda x: (
            "PA-only"
            if x in pa_ids
            else "AP-only"
            if x in ap_ids
            else "mixed"
        )
    )

    return df[
        df["patient_group"].isin(["PA-only", "AP-only"])
    ].copy()


def select_one_image_per_patient(df):
    return (
        df.sort_values(["Patient ID", "Image Index"])
        .drop_duplicates("Patient ID", keep="first")
        .copy()
    )


def add_label_matrix(df):
    labels = df["Finding Labels"].fillna("").astype(str)

    matrix = np.zeros(
        (len(df), len(LABELS)),
        dtype=np.int8,
    )

    for j, label in enumerate(LABELS):
        matrix[:, j] = labels.apply(
            lambda value: int(label in value.split("|"))
        ).to_numpy()

    return matrix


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

    return (
        np.mean(a) - np.mean(b)
    ) / pooled_sd


def build_candidate_edges(
    ap_df,
    pa_df,
    ap_labels,
    pa_labels,
    age_caliper,
    max_candidates,
):
    """
    Construct a small candidate graph.

    For each AP patient:

      1. Require identical sex.
      2. Require age difference <= caliper.
      3. Calculate disease Hamming distance.
      4. Retain only the closest candidates.

    This avoids constructing the full AP x PA matrix.
    """

    ap_age = ap_df["Patient Age"].to_numpy(dtype=float)
    pa_age = pa_df["Patient Age"].to_numpy(dtype=float)

    ap_sex = ap_df["Patient Sex"].to_numpy()
    pa_sex = pa_df["Patient Sex"].to_numpy()

    edges = []

    for i in range(len(ap_df)):

        sex_mask = pa_sex == ap_sex[i]

        age_mask = (
            np.abs(pa_age - ap_age[i])
            <= age_caliper
        )

        valid = np.flatnonzero(
            sex_mask & age_mask
        )

        if len(valid) == 0:
            continue

        # Vectorized disease Hamming distance.
        disease_distance = np.mean(
            ap_labels[i] != pa_labels[valid],
            axis=1,
        )

        age_distance = np.abs(
            pa_age[valid] - ap_age[i]
        )

        # Same objective used by the previous greedy matcher.
        total_cost = (
            age_distance
            + 10.0 * disease_distance
        )

        if len(valid) > max_candidates:
            keep = np.argpartition(
                total_cost,
                max_candidates - 1,
            )[:max_candidates]

            valid = valid[keep]
            total_cost = total_cost[keep]
            disease_distance = disease_distance[keep]
            age_distance = age_distance[keep]

        order = np.argsort(total_cost)

        for k in order:
            edges.append(
                {
                    "ap_index": i,
                    "pa_index": int(valid[k]),
                    "cost": float(total_cost[k]),
                    "age_difference": float(age_distance[k]),
                    "disease_distance": float(
                        disease_distance[k]
                    ),
                }
            )

    return edges


def global_match(
    ap_df,
    pa_df,
    ap_labels,
    pa_labels,
    age_caliper,
    max_candidates,
):
    edges = build_candidate_edges(
        ap_df,
        pa_df,
        ap_labels,
        pa_labels,
        age_caliper,
        max_candidates,
    )

    print(
        f"\nCandidate edges retained: {len(edges):,}"
    )

    if not edges:
        return pd.DataFrame()

    # We now have a sparse candidate graph.
    #
    # Build a rectangular cost matrix only over the retained
    # candidates. Invalid entries remain at INVALID_COST.

    cost = np.full(
        (len(ap_df), len(pa_df)),
        INVALID_COST,
        dtype=np.float64,
    )

    for edge in edges:
        cost[
            edge["ap_index"],
            edge["pa_index"],
        ] = edge["cost"]

    print(
        f"Optimization matrix shape: "
        f"{cost.shape[0]:,} × {cost.shape[1]:,}"
    )

    row_ind, col_ind = linear_sum_assignment(cost)

    matches = []

    for i, j in zip(row_ind, col_ind):

        if cost[i, j] >= INVALID_COST:
            continue

        ap_row = ap_df.iloc[i]
        pa_row = pa_df.iloc[j]

        matches.append(
            {
                "AP Patient ID": ap_row["Patient ID"],
                "PA Patient ID": pa_row["Patient ID"],
                "AP Image Index": ap_row["Image Index"],
                "PA Image Index": pa_row["Image Index"],
                "AP Age": ap_row["Patient Age"],
                "PA Age": pa_row["Patient Age"],
                "AP Sex": ap_row["Patient Sex"],
                "PA Sex": pa_row["Patient Sex"],
                "Age Difference": abs(
                    float(ap_row["Patient Age"])
                    - float(pa_row["Patient Age"])
                ),
                "Total Match Cost": float(
                    cost[i, j]
                ),
            }
        )

    return pd.DataFrame(matches)


def evaluate(df, matches):
    print("\n" + "=" * 80)
    print("GLOBAL MATCHING RESULT")
    print("=" * 80)

    ap_all = df[
        df["patient_group"] == "AP-only"
    ]

    pa_all = df[
        df["patient_group"] == "PA-only"
    ]

    print(f"\nAP candidates: {len(ap_all):,}")
    print(f"PA candidates: {len(pa_all):,}")
    print(f"Matched pairs: {len(matches):,}")

    if matches.empty:
        print("\nNo valid matches found.")
        return

    ap_ids = set(matches["AP Patient ID"])
    pa_ids = set(matches["PA Patient ID"])

    matched_ap = ap_all[
        ap_all["Patient ID"].isin(ap_ids)
    ]

    matched_pa = pa_all[
        pa_all["Patient ID"].isin(pa_ids)
    ]

    print(
        f"AP retention: "
        f"{len(ap_ids) / len(ap_all) * 100:.2f}%"
    )

    print(
        f"PA retention: "
        f"{len(pa_ids) / len(pa_all) * 100:.2f}%"
    )

    # ---------------------------------------------------------------
    # Age
    # ---------------------------------------------------------------

    before_age_smd = standardized_mean_difference(
        ap_all["Patient Age"],
        pa_all["Patient Age"],
    )

    after_age_smd = standardized_mean_difference(
        matched_ap["Patient Age"],
        matched_pa["Patient Age"],
    )

    print("\n=== AGE ===")
    print(
        f"Before SMD: {before_age_smd:.4f}"
    )
    print(
        f"After SMD : {after_age_smd:.4f}"
    )

    print(
        f"Mean paired age difference: "
        f"{matches['Age Difference'].mean():.4f}"
    )

    print(
        f"Median paired age difference: "
        f"{matches['Age Difference'].median():.4f}"
    )

    print(
        f"Maximum paired age difference: "
        f"{matches['Age Difference'].max():.4f}"
    )

    # ---------------------------------------------------------------
    # Sex
    # ---------------------------------------------------------------

    print("\n=== SEX AFTER MATCHING ===")

    sex = pd.DataFrame(
        {
            "AP": matched_ap["Patient Sex"]
            .value_counts(normalize=True),
            "PA": matched_pa["Patient Sex"]
            .value_counts(normalize=True),
        }
    ).fillna(0)

    print(
        (sex * 100).round(3)
    )

    # ---------------------------------------------------------------
    # Disease balance
    # ---------------------------------------------------------------

    print("\n=== DISEASE BALANCE AFTER MATCHING ===")

    rows = []

    for label in LABELS:

        ap_prev = (
            matched_ap["Finding Labels"]
            .fillna("")
            .apply(
                lambda x: label in x.split("|")
            )
            .mean()
            * 100
        )

        pa_prev = (
            matched_pa["Finding Labels"]
            .fillna("")
            .apply(
                lambda x: label in x.split("|")
            )
            .mean()
            * 100
        )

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

    disease = pd.DataFrame(rows)

    print(
        disease.sort_values(
            "Absolute Difference (pp)",
            ascending=False,
        ).to_string(index=False)
    )

    # ---------------------------------------------------------------
    # Leakage
    # ---------------------------------------------------------------

    print("\n=== LEAKAGE CHECK ===")

    overlap = ap_ids.intersection(pa_ids)

    print(
        f"AP matched patients: {len(ap_ids):,}"
    )

    print(
        f"PA matched patients: {len(pa_ids):,}"
    )

    print(
        f"Patient overlap: {len(overlap):,}"
    )

    if len(overlap) == 0:
        print("PASS: No patient overlap.")
    else:
        print("FAIL: Patient overlap detected!")

    # ---------------------------------------------------------------
    # Predefined criteria
    # ---------------------------------------------------------------

    print("\n" + "=" * 80)
    print("PREDEFINED BALANCE CRITERIA")
    print("=" * 80)

    age_pass = abs(after_age_smd) < 0.10

    print(
        f"Age |SMD| < 0.10: "
        f"{'PASS' if age_pass else 'FAIL'}"
        f" ({abs(after_age_smd):.4f})"
    )

    sex_pass = (
        matched_ap["Patient Sex"].value_counts()
        .sort_index()
        .equals(
            matched_pa["Patient Sex"]
            .value_counts()
            .sort_index()
        )
    )

    print(
        f"Exact sex balance: "
        f"{'PASS' if sex_pass else 'FAIL'}"
    )

    leakage_pass = len(overlap) == 0

    print(
        f"Patient overlap = 0: "
        f"{'PASS' if leakage_pass else 'FAIL'}"
    )

    print(
        "\nDisease differences are reported for "
        "predefined interpretation; rare labels are "
        "not forced to exact equality."
    )


def main():
    args = parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(args.csv)

    print("=" * 80)
    print("NIH FAST CANDIDATE-RESTRICTED GLOBAL AP/PA MATCHING")
    print("=" * 80)

    df = pd.read_csv(args.csv)

    print(
        f"\nLoaded rows: {len(df):,}"
    )

    df = build_exclusive_cohorts(df)

    df = select_one_image_per_patient(df)

    ap_df = df[
        df["patient_group"] == "AP-only"
    ].reset_index(drop=True)

    pa_df = df[
        df["patient_group"] == "PA-only"
    ].reset_index(drop=True)

    print(
        f"\nAP patients: {len(ap_df):,}"
    )

    print(
        f"PA patients: {len(pa_df):,}"
    )

    ap_labels = add_label_matrix(ap_df)
    pa_labels = add_label_matrix(pa_df)

    print(
        f"\nBuilding candidate graph "
        f"(age caliper={args.age_caliper}, "
        f"top candidates={args.candidates})..."
    )

    matches = global_match(
        ap_df,
        pa_df,
        ap_labels,
        pa_labels,
        args.age_caliper,
        args.candidates,
    )

    evaluate(
        df,
        matches,
    )

    print("\n" + "=" * 80)
    print("FAST GLOBAL MATCHING COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()