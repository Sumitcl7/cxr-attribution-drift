from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT_DIR = Path(r"E:\AI-Research\experiment-results\figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

spaces = ["Embedding", "Output", "Attribution"]

results = {
    ("Swin", "Validation"): {
        "Finding-positive": [0.9457, 0.5094, 0.5474],
        "No Finding":       [0.9687, 0.5549, 0.6112],
    },
    ("Swin", "Test"): {
        "Finding-positive": [0.9856, 0.5747, 0.4981],
        "No Finding":       [0.9763, 0.5440, 0.6575],
    },
    ("XCiT", "Validation"): {
        "Finding-positive": [0.9612, 0.6070, 0.5993],
        "No Finding":       [0.9597, 0.6345, 0.7402],
    },
    ("XCiT", "Test"): {
        "Finding-positive": [0.9679, 0.7021, 0.7107],
        "No Finding":       [0.9643, 0.6499, 0.7098],
    },
}

fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
axes = axes.flatten()

x = np.arange(len(spaces))
width = 0.34

for ax, ((model, split), groups) in zip(axes, results.items()):
    for i, (group, values) in enumerate(groups.items()):
        offset = (i - 0.5) * width
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=group
        )

        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:.3f}",
                (bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8
            )

    ax.axhline(
        0.5,
        linestyle="--",
        linewidth=1,
        label="Chance level"
    )
    ax.set_title(f"{model} — {split}")
    ax.set_xticks(x)
    ax.set_xticklabels(spaces)
    ax.set_ylim(0.45, 1.06)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_ylabel("C2ST ROC-AUC")
    ax.legend(fontsize=8)

fig.suptitle(
    "Disease-Stratified AP–PA Shift Discrimination",
    fontsize=15,
    y=0.99
)

fig.text(
    0.5,
    0.015,
    "C2ST AUC within binary finding-label strata. "
    "Higher AUC indicates stronger AP–PA discrimination; "
    "values are descriptive.",
    ha="center",
    fontsize=9
)

fig.tight_layout(rect=[0, 0.045, 1, 0.96])

png_path = OUT_DIR / "figure_2_disease_stratified_c2st.png"
pdf_path = OUT_DIR / "figure_2_disease_stratified_c2st.pdf"

fig.savefig(png_path, dpi=300, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")
plt.close(fig)

print("Figure saved:")
print(png_path)
print(pdf_path)
