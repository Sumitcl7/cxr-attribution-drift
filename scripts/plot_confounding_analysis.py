from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT = Path(r"E:\AI-Research\experiment-results\figures")
OUT.mkdir(parents=True, exist_ok=True)

splits = ["Validation", "Test"]

# Disease-positive proportions from the completed cohort audit
ap_positive = [97/290, 92/292]
pa_positive = [74/290, 80/292]

# Mean ages from the completed cohort audit
ap_age = [42.5793, 40.1404]
pa_age = [43.5069, 40.5274]

# Sex counts: F and M
ap_female = [134, 135]
ap_male = [156, 157]
pa_female = [134, 135]
pa_male = [156, 157]

# Age + sex only C2ST AUC
auc_values = {
    "Validation": [0.4689, 0.5184, 0.4721],
    "Test":       [0.4634, 0.5046, 0.4612],
}
auc_groups = ["All", "Finding-positive", "No Finding"]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# Panel A: Disease-positive proportions
ax = axes[0, 0]
x = np.arange(2)
w = 0.34
ax.bar(x - w/2, ap_positive, w, label="AP")
ax.bar(x + w/2, pa_positive, w, label="PA")
ax.set_xticks(x)
ax.set_xticklabels(splits)
ax.set_ylim(0, 0.45)
ax.set_ylabel("Finding-positive proportion")
ax.set_title("A. Binary finding-label prevalence")
ax.legend()
ax.grid(axis="y", alpha=0.25)

# Panel B: Mean age
ax = axes[0, 1]
ax.bar(x - w/2, ap_age, w, label="AP")
ax.bar(x + w/2, pa_age, w, label="PA")
ax.set_xticks(x)
ax.set_xticklabels(splits)
ax.set_ylabel("Mean patient age")
ax.set_title("B. Mean age by view")
ax.legend()
ax.grid(axis="y", alpha=0.25)

# Panel C: Sex composition
ax = axes[1, 0]
ap_total = np.array(ap_female) + np.array(ap_male)
pa_total = np.array(pa_female) + np.array(pa_male)
ax.bar(x - w/2, np.array(ap_female)/ap_total, w, label="AP female")
ax.bar(x - w/2, np.array(ap_male)/ap_total, w,
       bottom=np.array(ap_female)/ap_total, label="AP male")
ax.bar(x + w/2, np.array(pa_female)/pa_total, w, label="PA female")
ax.bar(x + w/2, np.array(pa_male)/pa_total, w,
       bottom=np.array(pa_female)/pa_total, label="PA male")
ax.set_xticks(x)
ax.set_xticklabels(splits)
ax.set_ylim(0, 1)
ax.set_ylabel("Proportion")
ax.set_title("C. Sex composition")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.25)

# Panel D: Demographic-only C2ST
ax = axes[1, 1]
width = 0.24
for i, split in enumerate(splits):
    positions = np.arange(3) + (i - 0.5) * width
    ax.bar(positions, auc_values[split], width, label=split)
    for pos, value in zip(positions, auc_values[split]):
        ax.annotate(
            f"{value:.3f}",
            (pos, value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8
        )

ax.axhline(0.5, linestyle="--", linewidth=1, label="Chance AUC")
ax.set_xticks(np.arange(3))
ax.set_xticklabels(auc_groups, rotation=12)
ax.set_ylim(0.35, 0.65)
ax.set_ylabel("C2ST ROC-AUC")
ax.set_title("D. Age + sex-only discrimination")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.25)

fig.suptitle(
    "NIH ChestX-ray14 Cohort Confounding and Demographic Baseline",
    fontsize=14
)
fig.tight_layout(rect=[0, 0, 1, 0.96])

png = OUT / "figure_3_cohort_confounding_analysis.png"
pdf = OUT / "figure_3_cohort_confounding_analysis.pdf"

fig.savefig(png, dpi=300, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")
plt.close(fig)

print("Figure saved:")
print(png)
print(pdf)
