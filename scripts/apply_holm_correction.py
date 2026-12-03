from pathlib import Path
import json
import pandas as pd

BASE = Path(r"E:\AI-Research\experiment-results\drift_experiments")

FILES = [
    BASE / "swin" / "swin_validation_disease_stratified.json",
    BASE / "swin" / "swin_test_disease_stratified.json",
    BASE / "xcit" / "xcit_validation_disease_stratified.json",
    BASE / "xcit" / "xcit_test_disease_stratified.json",
]

rows = []

for file in FILES:
    if not file.exists():
        raise FileNotFoundError(file)

    result = json.loads(file.read_text(encoding="utf-8"))

    for disease_group, group_data in result["strata"].items():
        for space, metrics in group_data["spaces"].items():
            rows.append({
                "model": result["architecture"],
                "split": result["split"],
                "disease_group": disease_group,
                "feature_space": space,
                "ap_samples": metrics["ap_samples"],
                "pa_samples": metrics["pa_samples"],
                "mmd_squared": metrics["mmd"]["mmd_squared"],
                "raw_p_value": metrics["mmd"]["p_value"],
                "c2st_auc": metrics["c2st"]["mean_roc_auc"],
                "c2st_auc_std": metrics["c2st"]["std_roc_auc"],
            })

df = pd.DataFrame(rows)

# Holm-Bonferroni adjustment across all 24 MMD tests.
p = df["raw_p_value"].to_numpy(dtype=float)
m = len(p)
order = p.argsort()
adjusted_sorted = []

running_max = 0.0
for rank, index in enumerate(order):
    adjusted = min(1.0, (m - rank) * p[index])
    running_max = max(running_max, adjusted)
    adjusted_sorted.append((index, running_max))

holm = [None] * m
for index, adjusted in adjusted_sorted:
    holm[index] = adjusted

df["holm_adjusted_p"] = holm
df["holm_significant_0_05"] = df["holm_adjusted_p"] < 0.05

df = df.sort_values(
    ["model", "split", "disease_group", "feature_space"]
).reset_index(drop=True)

OUTPUT = Path(
    r"E:\AI-Research\experiment-results\confounding_analysis"
)
OUTPUT.mkdir(parents=True, exist_ok=True)

csv_path = OUTPUT / "disease_stratified_holm_results.csv"
json_path = OUTPUT / "disease_stratified_holm_results.json"

df.to_csv(csv_path, index=False)
json_path.write_text(
    json.dumps(df.to_dict(orient="records"), indent=2),
    encoding="utf-8",
)

print(f"Total MMD tests: {m}")
print("\nHolm-corrected results:")
print(df[[
    "model",
    "split",
    "disease_group",
    "feature_space",
    "raw_p_value",
    "holm_adjusted_p",
    "c2st_auc",
    "holm_significant_0_05",
]].to_string(index=False))

print("\nSignificant after Holm correction:")
print(int(df["holm_significant_0_05"].sum()), "of", m)

print("\nSaved:", csv_path)
print("Saved:", json_path)
