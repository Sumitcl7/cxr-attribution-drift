from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

OUT_DIR = Path(
    r"E:\AI-Research\experiment-results\figures"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

spaces = ["Embedding", "Output", "Attribution"]

results = {
    "Swin — Validation": [0.9743, 0.5511, 0.6083],
    "Swin — Test":       [0.9826, 0.5723, 0.6503],
    "XCiT — Validation": [0.9815, 0.6260, 0.7181],
    "XCiT — Test":       [0.9715, 0.6739, 0.7396],
}

x = np.arange(len(spaces))
width = 0.19
offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * width

fig, ax = plt.subplots(figsize=(11, 6.5))

for (label, values), offset in zip(results.items(), offsets):
    bars = ax.bar(
        x + offset,
        values,
        width,
        label=label
    )

    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:.3f}",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=0
        )

ax.axhline(
    0.5,
    linestyle="--",
    linewidth=1,
    label="Chance level (AUC = 0.5)"
)

ax.set_title(
    "AP–PA Distribution Shift Detection Across Feature Spaces",
    fontsize=14,
    pad=16
)
ax.set_ylabel("C2ST ROC-AUC")
ax.set_xlabel("Feature space")
ax.set_xticks(x)
ax.set_xticklabels(spaces)
ax.set_ylim(0.45, 1.08)
ax.legend(loc="upper right", fontsize=8, ncol=2)
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

fig.text(
    0.5,
    0.015,
    "Higher AUC indicates stronger AP–PA discrimination. "
    "The y-axis is truncated at 0.45 for readability.",
    ha="center",
    fontsize=9
)

fig.tight_layout(rect=[0, 0.05, 1, 1])

png_path = OUT_DIR / "figure_1_c2st_feature_space_comparison.png"
pdf_path = OUT_DIR / "figure_1_c2st_feature_space_comparison.pdf"

fig.savefig(png_path, dpi=300, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")
plt.close(fig)

print("Figure saved:")
print(png_path)
print(pdf_path)
