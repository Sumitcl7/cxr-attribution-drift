from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import (
    chi2_contingency,
    fisher_exact,
    mannwhitneyu,
)

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = ROOT / "artifacts" / "nih_patient_splits" / "nih_primary_patient_splits_seed42.csv"
OUTPUT_DIR = Path(r"E:\AI-Research\experiment-results\confounding_analysis")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SPLIT_FILE)

REQUIRED = [
    "Image Index", "Finding Labels", "Patient ID",
    "Patient Age", "Patient Sex", "View Position", "split"
]
missing = [c for c in REQUIRED if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

df["view"] = df["View Position"].astype(str).str.strip().str.upper()
df["split"] = df["split"].astype(str).str.strip().str.lower()
df["sex"] = df["Patient Sex"].astype(str).str.strip().str.upper()
df["age"] = pd.to_numeric(df["Patient Age"], errors="coerce")

# Exact binary target convention used in the project.
df["positive_label"] = (
    df["Finding Labels"].astype(str).str.strip().ne("No Finding")
)

# Individual disease labels, excluding the No Finding category.
def parse_labels(value):
    labels = [x.strip() for x in str(value).split("|")]
    return [x for x in labels if x and x != "No Finding"]

df["disease_labels"] = df["Finding Labels"].apply(parse_labels)

# Confirm one image per patient and no patient leakage across splits.
duplicate_patients = int(df["Patient ID"].duplicated().sum())
if duplicate_patients:
    raise ValueError(
        f"Expected one image per patient; found {duplicate_patients} duplicate patient rows."
    )

split_patient_sets = {
    split: set(group["Patient ID"].astype(str))
    for split, group in df.groupby("split")
}

for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
    overlap = split_patient_sets.get(a, set()) & split_patient_sets.get(b, set())
    if overlap:
        raise ValueError(f"Patient leakage between {a} and {b}: {len(overlap)}")

def proportion(count, total):
    return float(count / total) if total else None

def compare_binary(ap_values, pa_values):
    # Table rows: AP, PA; columns: positive, negative.
    ap_pos = int(np.sum(ap_values))
    pa_pos = int(np.sum(pa_values))
    table = [
        [ap_pos, len(ap_values) - ap_pos],
        [pa_pos, len(pa_values) - pa_pos],
    ]

    if min(map(min, table)) < 5:
        _, p = fisher_exact(table)
        test_name = "Fisher exact"
    else:
        _, p, _, _ = chi2_contingency(table, correction=False)
        test_name = "Chi-square"

    return {
        "ap_positive": ap_pos,
        "ap_total": int(len(ap_values)),
        "ap_rate": proportion(ap_pos, len(ap_values)),
        "pa_positive": pa_pos,
        "pa_total": int(len(pa_values)),
        "pa_rate": proportion(pa_pos, len(pa_values)),
        "difference_ap_minus_pa": (
            proportion(ap_pos, len(ap_values))
            - proportion(pa_pos, len(pa_values))
        ),
        "test": test_name,
        "p_value": float(p),
    }

def compare_age(ap_age, pa_age):
    ap = ap_age.dropna().to_numpy(dtype=float)
    pa = pa_age.dropna().to_numpy(dtype=float)

    if len(ap) < 2 or len(pa) < 2:
        raise ValueError("Insufficient valid age observations")

    _, p = mannwhitneyu(ap, pa, alternative="two-sided")

    pooled_sd = np.sqrt((np.var(ap, ddof=1) + np.var(pa, ddof=1)) / 2)
    smd = (np.mean(ap) - np.mean(pa)) / pooled_sd if pooled_sd > 0 else None

    return {
        "ap_n": int(len(ap)),
        "pa_n": int(len(pa)),
        "ap_mean": float(np.mean(ap)),
        "pa_mean": float(np.mean(pa)),
        "ap_median": float(np.median(ap)),
        "pa_median": float(np.median(pa)),
        "ap_min": float(np.min(ap)),
        "ap_max": float(np.max(ap)),
        "pa_min": float(np.min(pa)),
        "pa_max": float(np.max(pa)),
        "standardized_mean_difference": (
            float(smd) if smd is not None else None
        ),
        "mann_whitney_p_value": float(p),
    }

def analyse_split(split_name):
    part = df[df["split"] == split_name].copy()
    ap = part[part["view"] == "AP"]
    pa = part[part["view"] == "PA"]

    if len(ap) == 0 or len(pa) == 0:
        raise ValueError(f"{split_name}: missing AP or PA group")

    overlap = (
        set(ap["Patient ID"].astype(str))
        & set(pa["Patient ID"].astype(str))
    )
    if overlap:
        raise ValueError(f"{split_name}: AP/PA patient overlap {len(overlap)}")

    # Age: retain the full 0-100 range and explicitly report excluded values.
    valid_age = part["age"].between(0, 100)
    ap_age = ap.loc[ap["age"].between(0, 100), "age"]
    pa_age = pa.loc[pa["age"].between(0, 100), "age"]

    age_result = compare_age(ap_age, pa_age)

    age_result["excluded_age_rows"] = int((~valid_age).sum())
    age_result["age_missing_rows"] = int(part["age"].isna().sum())
    age_result["age_over_100_rows"] = int((part["age"] > 100).sum())
    age_result["age_below_zero_rows"] = int((part["age"] < 0).sum())
    age_result["age_rule"] = "Age 0 through 100 included"

    # Sex comparison, including explicit counts for categories present.
    sex_categories = sorted(
        set(ap["sex"].unique()) | set(pa["sex"].unique())
    )
    sex_counts = {
        category: {
            "ap_count": int((ap["sex"] == category).sum()),
            "pa_count": int((pa["sex"] == category).sum()),
            "ap_rate": proportion(
                int((ap["sex"] == category).sum()), len(ap)
            ),
            "pa_rate": proportion(
                int((pa["sex"] == category).sum()), len(pa)
            ),
        }
        for category in sex_categories
    }

    sex_table = [
        [int((ap["sex"] == "M").sum()), int((ap["sex"] == "F").sum())],
        [int((pa["sex"] == "M").sum()), int((pa["sex"] == "F").sum())],
    ]

    if min(map(min, sex_table)) < 5:
        _, sex_p = fisher_exact(sex_table)
        sex_test = "Fisher exact"
    else:
        _, sex_p, _, _ = chi2_contingency(sex_table, correction=False)
        sex_test = "Chi-square"

    # Binary No Finding versus any finding.
    disease_result = compare_binary(
        ap["positive_label"].to_numpy(),
        pa["positive_label"].to_numpy(),
    )

    # Individual disease-label prevalence.
    all_labels = sorted({
        label
        for labels in part["disease_labels"]
        for label in labels
    })

    individual_diseases = {}
    for label in all_labels:
        ap_has = ap["disease_labels"].apply(lambda x: label in x).to_numpy()
        pa_has = pa["disease_labels"].apply(lambda x: label in x).to_numpy()
        individual_diseases[label] = compare_binary(ap_has, pa_has)

    return {
        "split": split_name,
        "sample_counts": {
            "total": int(len(part)),
            "ap": int(len(ap)),
            "pa": int(len(pa)),
        },
        "patient_audit": {
            "ap_unique_patients": int(ap["Patient ID"].nunique()),
            "pa_unique_patients": int(pa["Patient ID"].nunique()),
            "ap_pa_overlap": len(overlap),
        },
        "binary_disease_prevalence": disease_result,
        "age": age_result,
        "sex": {
            "categories": sex_counts,
            "male_female_test": sex_test,
            "male_female_p_value": float(sex_p),
            "note": "Unknown or other categories are reported in counts but excluded from the male/female test.",
        },
        "individual_disease_prevalence": individual_diseases,
    }

results = {
    "cohort": "NIH ChestX-ray14 primary patient-disjoint cohort",
    "source": str(SPLIT_FILE),
    "total_images": int(len(df)),
    "global_duplicate_patient_rows": duplicate_patients,
    "splits": {
        "validation": analyse_split("validation"),
        "test": analyse_split("test"),
    },
    "interpretation_notes": [
        "AP versus PA is a view-associated comparison, not a pure acquisition-only intervention.",
        "Disease prevalence, age and sex differences may confound view-associated separability.",
        "Age summaries include values from 0 through 100; excluded and missing values are reported.",
        "Individual disease p-values are unadjusted and should be treated as exploratory.",
        "Statistical association does not establish causation.",
    ],
}

json_path = OUTPUT_DIR / "nih_ap_pa_confounding_analysis.json"
csv_path = OUTPUT_DIR / "nih_ap_pa_confounding_summary.csv"

json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

summary_rows = []
for split_name, result in results["splits"].items():
    disease = result["binary_disease_prevalence"]
    age = result["age"]
    sex = result["sex"]

    summary_rows.append({
        "split": split_name,
        "AP_n": result["sample_counts"]["ap"],
        "PA_n": result["sample_counts"]["pa"],
        "AP_positive_rate": disease["ap_rate"],
        "PA_positive_rate": disease["pa_rate"],
        "disease_p_value": disease["p_value"],
        "AP_age_mean": age["ap_mean"],
        "PA_age_mean": age["pa_mean"],
        "AP_age_median": age["ap_median"],
        "PA_age_median": age["pa_median"],
        "age_SMD": age["standardized_mean_difference"],
        "age_p_value": age["mann_whitney_p_value"],
        "AP_male_rate": sex["categories"].get("M", {}).get("ap_rate"),
        "PA_male_rate": sex["categories"].get("M", {}).get("pa_rate"),
        "sex_p_value": sex["male_female_p_value"],
    })

pd.DataFrame(summary_rows).to_csv(csv_path, index=False)

print("\nCONFUNDING ANALYSIS")
for split_name, result in results["splits"].items():
    print(f"\n--- {split_name.upper()} ---")
    print("Samples:", result["sample_counts"])
    print("Disease prevalence:", json.dumps(
        result["binary_disease_prevalence"], indent=2
    ))
    print("Age:", json.dumps(result["age"], indent=2))
    print("Sex:", json.dumps(result["sex"], indent=2))
    print("AP/PA patient overlap:", result["patient_audit"]["ap_pa_overlap"])

print("\nSaved JSON:", json_path)
print("Saved CSV:", csv_path)
