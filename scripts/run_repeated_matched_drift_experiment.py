
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import scripts.run_label_matched_drift_experiment as base


# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_ROOT = (
    Path(r"E:\AI-Research\experiment-results")
    / "repeated_label_matched_experiment"
)

N_REPLICATES = 30

# Keep calibration precision consistent with the previous
# label-matched experiment.
PERMUTATION_REPLICATES = 1000

MODELS = ["swin", "xcit"]
FEATURE_SPACES = ["output", "embedding", "attribution"]

BASE_SEED = 42

WINDOW_SIZE = base.WINDOW_SIZE
STRIDE = base.STRIDE

MATCHED_NORMAL = base.MATCHED_NORMAL
MATCHED_ABNORMAL = base.MATCHED_ABNORMAL
MATCHED_TOTAL = base.MATCHED_TOTAL


# ============================================================
# COHORT SELECTION
# ============================================================

def select_replicate_cohorts(metadata, replicate):
    """
    Generate three independent matched cohorts for one replicate.

    Cohort selection is deterministic for each replicate and
    independent of model architecture and feature space.
    """

    seed_base = BASE_SEED + replicate * 1000

    validation_indices, validation_meta = (
        base.select_matched_indices(
            metadata["validation"],
            "PA",
            seed_base + 101,
            f"replicate_{replicate}_validation_pa",
        )
    )

    test_pa_indices, test_pa_meta = (
        base.select_matched_indices(
            metadata["test"],
            "PA",
            seed_base + 202,
            f"replicate_{replicate}_test_pa",
        )
    )

    test_ap_indices, test_ap_meta = (
        base.select_matched_indices(
            metadata["test"],
            "AP",
            seed_base + 303,
            f"replicate_{replicate}_test_ap",
        )
    )

    cohorts = {
        "validation_pa": (
            validation_indices,
            validation_meta,
        ),
        "test_pa": (
            test_pa_indices,
            test_pa_meta,
        ),
        "test_ap": (
            test_ap_indices,
            test_ap_meta,
        ),
    }

    for name, (_, cohort) in cohorts.items():
        if len(cohort) != MATCHED_TOTAL:
            raise ValueError(
                f"{name}: incorrect cohort size"
            )

        counts = cohort["true_label"].value_counts()

        if (
            int(counts.get(0, 0)) != MATCHED_NORMAL
            or int(counts.get(1, 0)) != MATCHED_ABNORMAL
        ):
            raise ValueError(
                f"{name}: label matching failed"
            )

        if cohort["patient_id"].astype(str).duplicated().any():
            raise ValueError(
                f"{name}: duplicate patients"
            )

    return cohorts


# ============================================================
# COHORT PROVENANCE
# ============================================================

def save_cohort_manifest(
    model,
    replicate,
    cohorts,
):
    rows = []

    for cohort_name, (_, cohort) in cohorts.items():
        for row in cohort.itertuples(index=False):
            rows.append({
                "model": model,
                "replicate": replicate,
                "cohort": cohort_name,
                "image_name": row.image_name,
                "patient_id": str(row.patient_id),
                "view": str(row.view).upper(),
                "true_label": int(row.true_label),
            })

    return rows


# ============================================================
# WINDOW EVALUATION
# ============================================================

def evaluate_replicate(
    reference,
    validation,
    test_pa,
    test_ap,
    validation_meta,
    test_pa_meta,
    test_ap_meta,
    gamma,
    seed,
):
    """
    Calibrate on matched PA validation data.

    Evaluate a PA stable segment followed by an AP shift segment.
    Windows never cross the segment boundary.
    """

    k_rr = base.rbf_kernel(
        reference,
        reference,
        gamma,
    )

    k_rr_mean = float(k_rr.mean())

    k_rv = base.rbf_kernel(
        reference,
        validation,
        gamma,
    )

    k_vv = base.rbf_kernel(
        validation,
        validation,
        gamma,
    )

    threshold, calibration_maxima = (
        base.calibrate_threshold(
            k_rr_mean,
            k_rv,
            k_vv,
            len(validation),
            seed,
        )
    )

    # Combine selected test cohorts before computing kernels.
    selected_test = np.concatenate(
        [test_pa, test_ap],
        axis=0,
    )

    k_rt = base.rbf_kernel(
        reference,
        selected_test,
        gamma,
    )

    k_tt = base.rbf_kernel(
        selected_test,
        selected_test,
        gamma,
    )

    # Deterministically randomize order inside each projection.
    rng = np.random.default_rng(seed + 1)

    pa_order = rng.permutation(len(test_pa))
    ap_order = rng.permutation(len(test_ap))

    stream_indices = np.concatenate([
        pa_order,
        MATCHED_TOTAL + ap_order,
    ])

    stream_metadata = pd.concat(
        [
            test_pa_meta.iloc[pa_order],
            test_ap_meta.iloc[ap_order],
        ],
        ignore_index=True,
    )

    pa_starts = base.make_window_starts(MATCHED_TOTAL)

    ap_starts = [
        MATCHED_TOTAL + start
        for start in base.make_window_starts(MATCHED_TOTAL)
    ]

    records = []

    for phase, starts in [
        ("PA_stable", pa_starts),
        ("AP_shift", ap_starts),
    ]:
        for start in starts:
            indices = stream_indices[
                start:start + WINDOW_SIZE
            ]

            statistic = base.mmd_from_kernels(
                k_rr_mean,
                k_rt,
                k_tt,
                indices,
            )

            window_meta = stream_metadata.iloc[
                start:start + WINDOW_SIZE
            ]

            abnormal_count = int(
                (
                    window_meta["true_label"].astype(int) == 1
                ).sum()
            )

            alarm = statistic > threshold

            if phase == "PA_stable":
                delay = None
            else:
                # Detection is available only after the
                # complete window has been observed.
                delay = (
                    start + WINDOW_SIZE - MATCHED_TOTAL
                )

            records.append({
                "phase": phase,
                "window_start": int(start),
                "window_end": int(
                    start + WINDOW_SIZE - 1
                ),
                "samples_since_shift": delay,
                "normal_count": WINDOW_SIZE - abnormal_count,
                "abnormal_count": abnormal_count,
                "abnormal_fraction": (
                    abnormal_count / WINDOW_SIZE
                ),
                "mmd_squared": statistic,
                "threshold": threshold,
                "alarm": bool(alarm),
            })

    windows = pd.DataFrame(records)

    stable = windows[
        windows["phase"] == "PA_stable"
    ]

    shifted = windows[
        windows["phase"] == "AP_shift"
    ]

    detected = shifted[
        shifted["alarm"]
    ]

    detection_delay = (
        int(detected.iloc[0]["samples_since_shift"])
        if len(detected)
        else None
    )

    metrics = {
        "stable_windows": int(len(stable)),
        "shift_windows": int(len(shifted)),

        "stable_false_alarm": bool(
            stable["alarm"].any()
        ),

        "stable_window_alarm_count": int(
            stable["alarm"].sum()
        ),

        "shift_detected": bool(
            len(detected) > 0
        ),

        "shift_window_alarm_count": int(
            shifted["alarm"].sum()
        ),

        "detection_delay_samples": detection_delay,

        "missed_shift": bool(
            len(detected) == 0
        ),

        "stable_mean_abnormal_fraction": float(
            stable["abnormal_fraction"].mean()
        ),

        "shift_mean_abnormal_fraction": float(
            shifted["abnormal_fraction"].mean()
        ),

        "threshold": float(threshold),

        "calibration_maximum_mean": float(
            calibration_maxima.mean()
        ),
    }

    return windows, metrics


# ============================================================
# RUN ONE MODEL / FEATURE SPACE
# ============================================================

def run_feature_space(
    model,
    space_name,
    features,
    metadata,
    all_cohorts,
):
    print(
        f"\n{model.upper()} | {space_name.upper()}"
    )

    train_meta = metadata["train"]

    train_pa_mask = (
        train_meta["view"].str.upper().to_numpy() == "PA"
    )

    # Attribution training features already contain PA only.
    if space_name == "attribution":
        if not (
            train_meta["view"].str.upper() == "PA"
        ).all():
            raise ValueError(
                "Attribution training metadata must be PA-only"
            )

        reference = features["train"]

    else:
        reference = features["train"][train_pa_mask]

    if len(reference) != 1355:
        raise ValueError(
            f"Expected 1355 reference samples, got {len(reference)}"
        )

    # Reference and gamma remain fixed across all replicates.
    gamma = base.estimate_gamma(reference)

    output_dir = OUTPUT_ROOT / model / space_name

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    replicate_rows = []
    all_windows = []

    for replicate in range(N_REPLICATES):
        cohorts = all_cohorts[replicate]

        validation_indices, validation_meta = (
            cohorts["validation_pa"]
        )

        pa_indices, pa_meta = cohorts["test_pa"]
        ap_indices, ap_meta = cohorts["test_ap"]

        validation = features["validation"][
            validation_indices
        ]

        test_pa = features["test"][
            pa_indices
        ]

        test_ap = features["test"][
            ap_indices
        ]

        if (
            len(validation) != MATCHED_TOTAL
            or len(test_pa) != MATCHED_TOTAL
            or len(test_ap) != MATCHED_TOTAL
        ):
            raise ValueError(
                f"Replicate {replicate}: cohort size mismatch"
            )

        windows, metrics = evaluate_replicate(
            reference=reference,
            validation=validation,
            test_pa=test_pa,
            test_ap=test_ap,
            validation_meta=validation_meta,
            test_pa_meta=pa_meta,
            test_ap_meta=ap_meta,
            gamma=gamma,
            seed=BASE_SEED + replicate * 1000 + 500,
        )

        metrics.update({
            "model": model,
            "feature_space": space_name,
            "replicate": replicate + 1,
        })

        replicate_rows.append(metrics)

        windows.insert(
            0,
            "replicate",
            replicate + 1,
        )

        all_windows.append(windows)

        print(
            f"Replicate {replicate + 1:02d}/{N_REPLICATES}: "
            f"detected={metrics['shift_detected']}, "
            f"delay={metrics['detection_delay_samples']}, "
            f"stable_alarm={metrics['stable_false_alarm']}"
        )

    replicate_df = pd.DataFrame(replicate_rows)

    window_df = pd.concat(
        all_windows,
        ignore_index=True,
    )

    replicate_df.to_csv(
        output_dir / "replicate_metrics.csv",
        index=False,
    )

    window_df.to_csv(
        output_dir / "all_window_statistics.csv",
        index=False,
    )

    detected_delays = replicate_df[
        "detection_delay_samples"
    ].dropna()

    summary = {
        "model": model,
        "feature_space": space_name,
        "replicates": N_REPLICATES,

        "reference_samples": len(reference),
        "reference_dimensions": int(reference.shape[1]),

        "matched_cohort_size": MATCHED_TOTAL,
        "normal_per_cohort": MATCHED_NORMAL,
        "abnormal_per_cohort": MATCHED_ABNORMAL,

        "detection_count": int(
            replicate_df["shift_detected"].sum()
        ),

        "detection_rate": float(
            replicate_df["shift_detected"].mean()
        ),

        "missed_shift_count": int(
            replicate_df["missed_shift"].sum()
        ),

        "stable_false_alarm_count": int(
            replicate_df["stable_false_alarm"].sum()
        ),

        "stable_false_alarm_rate": float(
            replicate_df["stable_false_alarm"].mean()
        ),

        "mean_stable_alarm_windows": float(
            replicate_df["stable_window_alarm_count"].mean()
        ),

        "mean_shift_alarm_windows": float(
            replicate_df["shift_window_alarm_count"].mean()
        ),

        "median_detection_delay_samples": (
            float(detected_delays.median())
            if len(detected_delays)
            else None
        ),

        "mean_detection_delay_samples": (
            float(detected_delays.mean())
            if len(detected_delays)
            else None
        ),

        "detection_delay_iqr": (
            [
                float(detected_delays.quantile(0.25)),
                float(detected_delays.quantile(0.75)),
            ]
            if len(detected_delays)
            else None
        ),

        "mean_threshold": float(
            replicate_df["threshold"].mean()
        ),

        "threshold_sd": float(
            replicate_df["threshold"].std(ddof=1)
        ),

        "gamma": float(gamma),

        "calibration_permutations_per_replicate": (
            PERMUTATION_REPLICATES
        ),

        "interpretation": (
            "Repeated label-matched sensitivity experiment "
            "using independently selected validation and test "
            "cohorts. Controlled cross-sectional projection-"
            "associated cohort comparison; not causal or "
            "temporal clinical drift."
        ),
    }

    with (
        output_dir / "summary.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))

    return summary


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_summaries = []
    all_manifests = []

    for model in MODELS:
        spaces, metadata_by_space, _ = (
            base.load_all_spaces(model)
        )

        # Select cohorts once per replicate.
        # The same cohorts are reused across all feature spaces.
        all_cohorts = {}

        for replicate in range(N_REPLICATES):
            cohorts = select_replicate_cohorts(
                metadata_by_space["output"],
                replicate,
            )

            all_cohorts[replicate] = cohorts

            all_manifests.extend(
                save_cohort_manifest(
                    model,
                    replicate + 1,
                    cohorts,
                )
            )

        for space_name in FEATURE_SPACES:
            summary = run_feature_space(
                model=model,
                space_name=space_name,
                features=spaces[space_name],
                metadata=metadata_by_space[space_name],
                all_cohorts=all_cohorts,
            )

            all_summaries.append(summary)

    summary_df = pd.DataFrame(all_summaries)

    summary_df.to_csv(
        OUTPUT_ROOT / "combined_summary.csv",
        index=False,
    )

    manifest_df = pd.DataFrame(all_manifests)

    manifest_df.to_csv(
        OUTPUT_ROOT / "cohort_manifest.csv",
        index=False,
    )

    print("\n========================================")
    print("ALL REPEATED MATCHED EXPERIMENTS FINISHED")
    print("========================================")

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

    print("\nSaved results to:", OUTPUT_ROOT)


if __name__ == "__main__":
    main()
