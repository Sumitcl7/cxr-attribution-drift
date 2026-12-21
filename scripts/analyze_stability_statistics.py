import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path("experiment-results")
OUT = ROOT / "nih_attribution_stability_matched_100" / "statistical_analysis"
OUT.mkdir(parents=True, exist_ok=True)

paths = {
    "Swin": ROOT / "nih_attribution_stability_swin_matched_100" / "stability_per_image.csv",
    "XCiT": ROOT / "nih_attribution_stability_matched_100" / "stability_per_image.csv",
    "VMamba": ROOT / "nih_attribution_stability_vmamba_100" / "stability_per_image.csv",
}

frames = []
for model, path in paths.items():
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    df["model"] = model
    frames.append(df)

data = pd.concat(frames, ignore_index=True)
models = ["Swin", "XCiT", "VMamba"]
metrics = ["cosine_16_mean", "cosine_224_mean"]
rng = np.random.default_rng(42)
N_BOOT = 10000

# Validate matched cohort and successful evaluations.
for model in models:
    d = data[data.model == model]
    assert len(d) == 100, f"{model}: expected 100 rows, got {len(d)}"
    assert d.image_name.nunique() == 100
    assert (d.n_failed.astype(int) == 0).all()
    assert set(d.view) == {"AP", "PA"}
    assert d.groupby("view").size().to_dict() == {"AP": 50, "PA": 50}

reference = set(data[data.model == "VMamba"].image_name)
for model in ["Swin", "XCiT"]:
    assert set(data[data.model == model].image_name) == reference, \
        f"{model} image IDs do not match VMamba"

wide = {}
for metric in metrics:
    table = data.pivot(index=["image_name", "view"], columns="model", values=metric)
    table = table[models].sort_index()
    wide[metric] = table

def stratified_indices(views):
    chosen = []
    for view in ["AP", "PA"]:
        idx = np.flatnonzero(views == view)
        chosen.extend(rng.choice(idx, size=len(idx), replace=True))
    return np.asarray(chosen)

ci_rows = []
comparison_rows = []

for metric in metrics:
    table = wide[metric]
    values = table.to_numpy()
    views = table.index.get_level_values("view").to_numpy()

    for group in ["All", "AP", "PA"]:
        mask = np.ones(len(table), dtype=bool) if group == "All" else views == group
        sub = table.iloc[np.flatnonzero(mask)]
        sub_values = sub.to_numpy()
        sub_views = sub.index.get_level_values("view").to_numpy()

        # Bootstrap means; All is resampled separately within AP and PA.
        boot_means = {m: [] for m in models}
        boot_diffs = {pair: [] for pair in itertools.combinations(models, 2)}

        for _ in range(N_BOOT):
            if group == "All":
                idx = stratified_indices(sub_views)
            else:
                idx = rng.integers(0, len(sub), size=len(sub))

            sampled = sub_values[idx, :]
            means = sampled.mean(axis=0)

            for j, model in enumerate(models):
                boot_means[model].append(means[j])

            for a, b in itertools.combinations(range(len(models)), 2):
                boot_diffs[(models[a], models[b])].append(
                    (sampled[:, a] - sampled[:, b]).mean()
                )

        for j, model in enumerate(models):
            vals = sub[model].to_numpy(dtype=float)
            lo, hi = np.quantile(boot_means[model], [0.025, 0.975])
            ci_rows.append({
                "metric": metric, "cohort": group, "model": model,
                "n": len(vals), "mean": vals.mean(),
                "ci95_low": lo, "ci95_high": hi
            })

        # Paired Wilcoxon tests and paired bootstrap CIs.
        raw = []
        for a, b in itertools.combinations(models, 2):
            diff = sub[a].to_numpy(dtype=float) - sub[b].to_numpy(dtype=float)
            try:
                p = wilcoxon(diff, alternative="two-sided").pvalue
            except ValueError:
                p = 1.0
            lo, hi = np.quantile(boot_diffs[(a, b)], [0.025, 0.975])
            raw.append((a, b, diff.mean(), lo, hi, p))

        # Holm correction across the three pairwise tests in this cohort/metric.
        ordered = sorted(range(len(raw)), key=lambda i: raw[i][5])
        adjusted = [0.0] * len(raw)
        running = 0.0
        m = len(raw)
        for rank, i in enumerate(ordered):
            value = min(1.0, (m - rank) * raw[i][5])
            running = max(running, value)
            adjusted[i] = running

        for i, (a, b, mean_diff, lo, hi, p) in enumerate(raw):
            comparison_rows.append({
                "metric": metric, "cohort": group,
                "comparison": f"{a} - {b}",
                "mean_paired_difference": mean_diff,
                "difference_ci95_low": lo,
                "difference_ci95_high": hi,
                "wilcoxon_p": p,
                "holm_adjusted_p": adjusted[i]
            })

ci = pd.DataFrame(ci_rows)
comparisons = pd.DataFrame(comparison_rows)

ci.to_csv(OUT / "stability_ci_summary.csv", index=False)
comparisons.to_csv(OUT / "paired_model_comparisons.csv", index=False)

print("\n=== MODEL MEANS AND 95% BOOTSTRAP CIs ===")
print(ci.round(5).to_string(index=False))

print("\n=== PAIRED WILCOXON + HOLM-ADJUSTED P-VALUES ===")
print(comparisons.round(6).to_string(index=False))

print(f"\nSaved results to: {OUT.resolve()}")
print(f"Bootstrap resamples per estimate: {N_BOOT}")
