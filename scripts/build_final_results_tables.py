import json
from pathlib import Path
import pandas as pd

ROOT = Path(r"E:\AI-Research\experiment-results")
DRIFT = ROOT / "drift_experiments"
CONFOUND = ROOT / "confounding_analysis"
OUT = ROOT / "final_results_tables"
OUT.mkdir(parents=True, exist_ok=True)


def markdown_table(df):
    if df.empty:
        return "_No records._"

    headers = [str(c) for c in df.columns]
    rows = [
        [str(v) for v in row]
        for row in df.itertuples(index=False, name=None)
    ]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |"
    ]

    for row in rows:
        lines.append("| " + " | ".join(row) + " |")

    return "\\n".join(lines)


main_rows = []
missing = []

for model in ["swin", "xcit"]:
    model_dir = DRIFT / model

    for split in ["validation", "test"]:
        for space in ["embedding", "output_probability", "attribution"]:
            filename = f"{model}_{split}_{space}_ap_pa.json"

            if split == "validation" and space == "output_probability":
                filename = f"{model}_validation_output_ap_pa.json"

            path = model_dir / filename

            if not path.exists():
                missing.append(str(path))
                continue

            data = json.loads(path.read_text(encoding="utf-8"))

            mmd = data["mmd"]
            c2st = data["c2st"]

            # Representation experiments and attribution experiments
            # store their cohort audit information differently.
            if "audit" in data:
                ap_n = data["audit"]["ap_count"]
                pa_n = data["audit"]["pa_count"]
                dimensions = data["audit"]["feature_shape"][1]
                overlap = data["audit"]["patient_overlap"]
            else:
                ap_n = data.get("ap_samples")
                pa_n = data.get("pa_samples")
                dimensions = data.get("feature_dimensions")
                overlap = data.get("patient_overlap")

            main_rows.append({
                "model": model,
                "split": split,
                "feature_space": space,
                "ap_samples": ap_n,
                "pa_samples": pa_n,
                "feature_dimensions": dimensions,
                "patient_overlap": overlap,
                "mmd_squared": mmd.get("mmd_squared"),
                "mmd_raw_p": mmd.get("p_value"),
                "mmd_permutations": mmd.get("permutations"),
                "c2st_auc_mean": c2st.get("mean_roc_auc"),
                "c2st_auc_std": c2st.get("std_roc_auc"),
                "c2st_accuracy_mean": c2st.get("mean_accuracy"),
                "c2st_accuracy_std": c2st.get("std_accuracy"),
                "c2st_repeats": c2st.get("repeats")
                    if isinstance(c2st.get("repeats"), int)
                    else len(c2st.get("repeats", []))
            })

main_df = pd.DataFrame(main_rows)

if not main_df.empty:
    main_df = main_df.sort_values(
        ["model", "split", "feature_space"]
    )
    main_df.to_csv(
        OUT / "table_1_main_drift_results.csv", index=False
    )

# Disease-stratified Holm-corrected sensitivity analysis
holm_path = CONFOUND / "disease_stratified_holm_results.json"
if holm_path.exists():
    holm_data = json.loads(holm_path.read_text(encoding="utf-8"))
    holm_df = pd.DataFrame(holm_data)
    holm_df.to_csv(
        OUT / "table_2_disease_stratified_holm.csv", index=False
    )
else:
    holm_df = pd.DataFrame()
    missing.append(str(holm_path))

# Age/sex-only demographic baseline
demo_path = CONFOUND / "age_sex_only_c2st.json"
if demo_path.exists():
    demo_data = json.loads(demo_path.read_text(encoding="utf-8"))
    demo_df = pd.DataFrame(demo_data)
    demo_df.to_csv(
        OUT / "table_3_age_sex_baseline.csv", index=False
    )
else:
    demo_df = pd.DataFrame()
    missing.append(str(demo_path))

# Cohort audit values from the completed analysis
cohort_rows = [
    {
        "split": "validation",
        "view": "AP",
        "n": 290,
        "finding_positive": 97,
        "mean_age": 42.5793,
        "female": 134,
        "male": 156,
        "patient_overlap_between_views": 0
    },
    {
        "split": "validation",
        "view": "PA",
        "n": 290,
        "finding_positive": 74,
        "mean_age": 43.5069,
        "female": 134,
        "male": 156,
        "patient_overlap_between_views": 0
    },
    {
        "split": "test",
        "view": "AP",
        "n": 292,
        "finding_positive": 92,
        "mean_age": 40.1404,
        "female": 135,
        "male": 157,
        "patient_overlap_between_views": 0
    },
    {
        "split": "test",
        "view": "PA",
        "n": 292,
        "finding_positive": 80,
        "mean_age": 40.5274,
        "female": 135,
        "male": 157,
        "patient_overlap_between_views": 0
    }
]

cohort_df = pd.DataFrame(cohort_rows)
cohort_df.to_csv(
    OUT / "table_4_cohort_audit.csv", index=False
)

# Human-readable Markdown summary
lines = [
    "# Consolidated NIH ChestX-ray14 Results",
    "",
    "## Table 1 — Main AP–PA drift results",
    ""
]

if not main_df.empty:
    display_cols = [
        "model", "split", "feature_space",
        "mmd_squared", "mmd_raw_p",
        "c2st_auc_mean", "c2st_auc_std",
        "c2st_accuracy_mean", "c2st_accuracy_std"
    ]
    lines.append(markdown_table(main_df[display_cols]))
else:
    lines.append("No main experiment records were found.")

lines += [
    "",
    "## Table 2 — Disease-stratified Holm results",
    ""
]

if not holm_df.empty:
    cols = [
        "model", "split", "disease_group", "feature_space",
        "raw_p_value", "holm_adjusted_p",
        "c2st_auc", "c2st_auc_std",
        "holm_significant_0_05"
    ]
    lines.append(markdown_table(holm_df[cols]))

lines += [
    "",
    "## Table 3 — Age and sex demographic baseline",
    ""
]

if not demo_df.empty:
    lines.append(markdown_table(demo_df))

lines += [
    "",
    "## Table 4 — Cohort audit",
    "",
    markdown_table(cohort_df),
    "",
    "## Interpretation notes",
    "",
    "- C2ST AUC measures AP–PA separability; it is not predictive disease performance.",
    "- MMD squared values are not directly comparable across feature spaces.",
    "- Holm correction in Table 2 covers the 24 disease-stratified MMD tests.",
    "- C2ST AUCs are descriptive and do not have inferential p-values here.",
    "- AP–PA comparisons represent cross-sectional view-associated shift, not temporal drift.",
    "- NIH report-derived labels are not definitive clinical diagnoses.",
    "- MIMIC-CXR external validation remains pending."
]

md_path = OUT / "consolidated_results.md"
md_path.write_text("\n".join(lines), encoding="utf-8")

print("\nMAIN RESULTS")
if not main_df.empty:
    print(main_df[
        ["model", "split", "feature_space",
         "c2st_auc_mean", "mmd_raw_p"]
    ].to_string(index=False))

print("\nDisease-stratified records:", len(holm_df))
print("Demographic baseline records:", len(demo_df))
print("Cohort audit records:", len(cohort_df))

print("\nMissing files:")
if missing:
    for item in missing:
        print("MISSING:", item)
else:
    print("None")

print("\nSaved results directory:")
print(OUT)
print("\nMarkdown summary:")
print(md_path)
