from pathlib import Path
import json
import pandas as pd

import scripts.run_repeated_matched_drift_experiment as rep
from scripts.validate_vmamba_integration import load_vmamba

OUTPUT_ROOT = (
    Path(r"E:\AI-Research\experiment-results")
    / "vmamba_repeated_matched_experiment"
)

MODEL = "vmamba"
FEATURE_SPACES = ["output", "embedding"]


def main():
    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing results: {OUTPUT_ROOT}"
        )

    print("=" * 65)
    print("VMAMBA REPEATED MATCHED DRIFT EXPERIMENT")
    print("=" * 65)
    print(f"Replicates: {rep.N_REPLICATES}")
    print(f"Permutation repetitions: {rep.PERMUTATION_REPLICATES}")
    print(f"Feature spaces: {FEATURE_SPACES}")

    spaces, metadata = load_vmamba()

    # Redirect the existing evaluation function to a new folder.
    rep.OUTPUT_ROOT = OUTPUT_ROOT
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)

    all_cohorts = {}
    all_manifests = []

    print("\nSelecting matched cohorts...")

    for replicate in range(rep.N_REPLICATES):
        cohorts = rep.select_replicate_cohorts(
            metadata,
            replicate,
        )

        all_cohorts[replicate] = cohorts

        all_manifests.extend(
            rep.save_cohort_manifest(
                MODEL,
                replicate + 1,
                cohorts,
            )
        )

    print("All 30 matched cohort selections completed.")

    all_summaries = []

    for space_name in FEATURE_SPACES:
        summary = rep.run_feature_space(
            model=MODEL,
            space_name=space_name,
            features=spaces[space_name],
            metadata=metadata,
            all_cohorts=all_cohorts,
        )

        all_summaries.append(summary)

    summary_df = pd.DataFrame(all_summaries)

    summary_df.to_csv(
        OUTPUT_ROOT / "combined_summary.csv",
        index=False,
    )

    pd.DataFrame(all_manifests).to_csv(
        OUTPUT_ROOT / "cohort_manifest.csv",
        index=False,
    )

    experiment_info = {
        "model": MODEL,
        "replicates": rep.N_REPLICATES,
        "permutation_repetitions": rep.PERMUTATION_REPLICATES,
        "base_seed": rep.BASE_SEED,
        "feature_spaces": FEATURE_SPACES,
        "window_size": rep.WINDOW_SIZE,
        "stride": rep.STRIDE,
        "reference": "PA training cohort",
        "calibration": "Matched PA validation cohorts",
        "stable_segment": "Matched PA test cohorts",
        "shift_segment": "Matched AP test cohorts",
        "attribution": "Not evaluated: incomplete VMamba CAM coverage",
    }

    with (OUTPUT_ROOT / "experiment_config.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(experiment_info, f, indent=2)

    print("\n" + "=" * 65)
    print("VMAMBA EXPERIMENT COMPLETED")
    print("=" * 65)

    print(
        summary_df[
            [
                "model",
                "feature_space",
                "detection_rate",
                "stable_false_alarm_rate",
                "median_detection_delay_samples",
                "missed_shift_count",
            ]
        ].to_string(index=False)
    )

    print("\nResults saved to:", OUTPUT_ROOT)


if __name__ == "__main__":
    main()
