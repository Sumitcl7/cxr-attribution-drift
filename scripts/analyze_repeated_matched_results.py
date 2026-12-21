
from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(
    r"E:\AI-Research\experiment-results\repeated_label_matched_experiment"
)

OUTPUT = ROOT / "research_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

MODELS = ["swin", "xcit"]
FEATURES = ["output", "embedding", "attribution"]


def load_results():
    summaries = []
    replicates = {}

    for model in MODELS:
        for feature in FEATURES:
            folder = ROOT / model / feature

            summary_path = folder / "summary.json"
            metrics_path = folder / "replicate_metrics.csv"

            if not summary_path.exists() or not metrics_path.exists():
                raise FileNotFoundError(
                    f"Missing result files: {folder}"
                )

            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)

            summaries.append(summary)

            df = pd.read_csv(metrics_path)
            df["model"] = model
            df["feature_space"] = feature
            replicates[(model, feature)] = df

            if len(df) != 30:
                raise ValueError(
                    f"Expected 30 replicates for {model}/{feature}, "
                    f"found {len(df)}"
                )

    return pd.DataFrame(summaries), replicates


def create_summary_table(summary):
    columns = [
        "model",
        "feature_space",
        "replicates",
        "detection_count",
        "detection_rate",
        "missed_shift_count",
        "stable_false_alarm_count",
        "stable_false_alarm_rate",
        "median_detection_delay_samples",
        "mean_detection_delay_samples",
        "mean_shift_alarm_windows",
    ]

    table = summary[columns].copy()
    table["detection_rate_pct"] = table["detection_rate"] * 100
    table["stable_false_alarm_rate_pct"] = (
        table["stable_false_alarm_rate"] * 100
    )

    table.to_csv(OUTPUT / "final_results_table.csv", index=False)

    return table


def plot_detection_rates(summary):
    pivot = summary.pivot(
        index="feature_space",
        columns="model",
        values="detection_rate"
    ).reindex(FEATURES)

    ax = pivot.plot(
        kind="bar",
        figsize=(9, 5),
        ylim=(0, 1.08),
        rot=0
    )

    ax.set_ylabel("Detection rate")
    ax.set_xlabel("Feature space")
    ax.set_title("Shift Detection Rate Across 30 Replicates")
    ax.legend(title="Architecture")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(
        OUTPUT / "detection_rate_comparison.png",
        dpi=300
    )
    plt.close()


def plot_false_alarm_rates(summary):
    pivot = summary.pivot(
        index="feature_space",
        columns="model",
        values="stable_false_alarm_rate"
    ).reindex(FEATURES)

    ax = pivot.plot(
        kind="bar",
        figsize=(9, 5),
        ylim=(0, max(0.1, pivot.max().max() * 1.3)),
        rot=0
    )

    ax.set_ylabel("Stable false-alarm sequence rate")
    ax.set_xlabel("Feature space")
    ax.set_title("Stable-Phase False Alarms Across 30 Replicates")
    ax.legend(title="Architecture")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(
        OUTPUT / "false_alarm_comparison.png",
        dpi=300
    )
    plt.close()


def plot_detection_delays(summary):
    detected = summary[
        summary["detection_count"] > 0
    ].copy()

    fig, ax = plt.subplots(figsize=(10, 5))

    labels = [
        f"{row.model.upper()}\n{row.feature_space}"
        for row in detected.itertuples()
    ]

    values = detected["median_detection_delay_samples"].tolist()

    ax.bar(labels, values)
    ax.set_ylabel("Median detection delay (samples)")
    ax.set_title("Median Detection Delay Among Detected Replicates")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(
        OUTPUT / "detection_delay_comparison.png",
        dpi=300
    )
    plt.close()


def plot_replicate_heatmap(replicates):
    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 8),
        sharex=True,
        sharey=True
    )

    for row, model in enumerate(MODELS):
        for col, feature in enumerate(FEATURES):
            df = replicates[(model, feature)].sort_values("replicate")

            values = df["shift_detected"].astype(int).to_numpy()

            axes[row, col].imshow(
                values.reshape(1, -1),
                aspect="auto",
                vmin=0,
                vmax=1,
                interpolation="nearest"
            )

            axes[row, col].set_title(
                f"{model.upper()} — {feature}"
            )
            axes[row, col].set_yticks([])
            axes[row, col].set_xticks(
                [0, 9, 19, 29],
                labels=["1", "10", "20", "30"]
            )
            axes[row, col].set_xlabel("Replicate")

    fig.suptitle(
        "Shift Detection Outcome by Replicate (1 = detected, 0 = missed)"
    )
    plt.tight_layout()
    plt.savefig(
        OUTPUT / "replicate_detection_heatmap.png",
        dpi=300
    )
    plt.close()


def create_report(summary):
    lines = [
        "# Repeated Label-Matched Drift Experiment",
        "",
        "## Experimental design",
        "",
        "- Two architectures: Swin and XCiT.",
        "- Three feature spaces: output, embedding and attribution.",
        "- 30 repeated matched cohort selections per configuration.",
        "- Each cohort contains 200 normal and 74 abnormal samples.",
        "- Reference population: 1,355 PA training samples.",
        "- Calibration: 1,000 conditional permutations per replicate.",
        "- Monitoring window: 32 samples.",
        "",
        "## Results",
        "",
        "| Model | Feature | Detection | Stable false alarms | Median delay |",
        "|---|---|---:|---:|---:|",
    ]

    for row in summary.itertuples():
        lines.append(
            f"| {row.model.upper()} | {row.feature_space} | "
            f"{row.detection_count}/30 ({row.detection_rate:.1%}) | "
            f"{row.stable_false_alarm_count}/30 "
            f"({row.stable_false_alarm_rate:.1%}) | "
            f"{row.median_detection_delay_samples:.0f} |"
        )

    lines += [
        "",
        "## Interpretation",
        "",
        "Embedding-space monitoring achieved 30/30 detections "
        "for both architectures, with a median delay of 32 samples "
        "and no observed stable-phase false-alarm sequences.",
        "",
        "Output-space performance was architecture-dependent. "
        "Attribution-space monitoring had lower detection rates "
        "and longer delays.",
        "",
        "## Limitations",
        "",
        "- Replicates are repeated subsamples from one dataset, "
        "not independent external validations.",
        "- Cohorts may overlap between replicates.",
        "- AP and PA groups contain different patients.",
        "- Binary label matching does not control all clinical "
        "or demographic confounders.",
        "- The experiment evaluates a controlled cross-sectional "
        "projection-associated cohort shift, not temporal clinical drift.",
        "- Zero observed false-alarm sequences does not establish "
        "a zero population false-alarm probability.",
        "- Detection delay is measured in samples; the earliest "
        "possible detection is 32 samples.",
        "",
        "## Figures",
        "",
        "- detection_rate_comparison.png",
        "- false_alarm_comparison.png",
        "- detection_delay_comparison.png",
        "- replicate_detection_heatmap.png",
    ]

    (OUTPUT / "research_results_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


def main():
    print("Loading experiment results...")

    summary, replicates = load_results()

    table = create_summary_table(summary)

    plot_detection_rates(summary)
    plot_false_alarm_rates(summary)
    plot_detection_delays(summary)
    plot_replicate_heatmap(replicates)

    create_report(summary)

    print("\nANALYSIS PACKAGE CREATED")
    print(f"Output: {OUTPUT}")
    print("\nFinal results:")
    print(
        table[
            [
                "model",
                "feature_space",
                "detection_rate_pct",
                "stable_false_alarm_rate_pct",
                "median_detection_delay_samples",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

