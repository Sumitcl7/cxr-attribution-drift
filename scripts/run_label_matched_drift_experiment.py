
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.distance import pdist


# ============================================================
# CONFIGURATION
# ============================================================

BASE = Path(r"E:\AI-Research\experiment-results")

REP_ROOT = BASE / "representations"
CAM_ROOT = BASE / "gradcam_training"
VAL_CAM_ROOT = BASE / "gradcam_validation"
TEST_CAM_ROOT = BASE / "gradcam_test_full"

OUTPUT_ROOT = BASE / "label_matched_drift_experiment"

MODELS = ["swin", "xcit"]
FEATURE_SPACES = ["output", "embedding", "attribution"]

SEED = 42

WINDOW_SIZE = 32
STRIDE = 8

PERMUTATION_REPLICATES = 1000
CALIBRATION_QUANTILE = 0.95

# Identical label composition in validation PA,
# test PA, and test AP.
MATCHED_NORMAL = 200
MATCHED_ABNORMAL = 74
MATCHED_TOTAL = MATCHED_NORMAL + MATCHED_ABNORMAL

EXPECTED_COUNTS = {
    "train": 2710,
    "validation": 580,
    "test": 584,
}


# ============================================================
# REPRESENTATION LOADING
# ============================================================

def load_representation(model: str, split: str):
    folder = REP_ROOT / model / split

    npz_path = folder / "representations.npz"
    metadata_path = folder / "metadata.csv"

    if not npz_path.is_file():
        raise FileNotFoundError(npz_path)

    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)

    data = np.load(npz_path)
    metadata = pd.read_csv(metadata_path)

    if len(metadata) != len(data["labels"]):
        raise ValueError(
            f"{model}/{split}: metadata count mismatch"
        )

    if len(metadata) != EXPECTED_COUNTS[split]:
        raise ValueError(
            f"{model}/{split}: expected "
            f"{EXPECTED_COUNTS[split]}, got {len(metadata)}"
        )

    if not np.array_equal(
        metadata["true_label"].to_numpy(),
        data["labels"],
    ):
        raise ValueError(
            f"{model}/{split}: label alignment mismatch"
        )

    required = [
        "image_name",
        "patient_id",
        "view",
        "true_label",
    ]

    for column in required:
        if column not in metadata.columns:
            raise ValueError(
                f"{model}/{split}: missing {column}"
            )

    return {
        "output": data["logits"].reshape(-1, 1).astype(np.float64),
        "embedding": data["embeddings"].astype(np.float64),
        "metadata": metadata,
    }


# ============================================================
# ATTRIBUTION LOADING
# ============================================================

def load_attribution(model: str, split: str):
    roots = {
        "train": CAM_ROOT,
        "validation": VAL_CAM_ROOT,
        "test": TEST_CAM_ROOT,
    }

    if split not in roots:
        raise ValueError(f"Unsupported split: {split}")

    folder = roots[split] / model

    metadata_path = folder / "gradcam_metadata.csv"
    raw_dir = folder / "raw_maps"

    if not metadata_path.is_file() or not raw_dir.is_dir():
        raise FileNotFoundError(folder)

    metadata = pd.read_csv(metadata_path)

    if "raw_map" not in metadata.columns:
        raise ValueError(
            f"{model}/{split}: raw_map column missing"
        )

    features = []

    for relative_path in metadata["raw_map"]:
        path = folder / str(relative_path)

        if not path.is_file():
            raise FileNotFoundError(path)

        cam = np.load(path).astype(np.float32)

        if cam.ndim != 2 or not np.isfinite(cam).all():
            raise ValueError(
                f"Invalid attribution map: {path}"
            )

        resized = Image.fromarray(
            cam,
            mode="F",
        ).resize(
            (16, 16),
            resample=Image.Resampling.BILINEAR,
        )

        features.append(
            np.asarray(
                resized,
                dtype=np.float32,
            ).reshape(-1)
        )

    if not features:
        raise ValueError(
            f"No attribution maps found: {folder}"
        )

    X = np.stack(features).astype(np.float64)

    if len(X) != len(metadata):
        raise ValueError(
            f"{model}/{split}: attribution count mismatch"
        )

    return X, metadata


# ============================================================
# METADATA ALIGNMENT
# ============================================================

def validate_alignment(
    rep_metadata,
    cam_metadata,
    model,
    split,
):
    columns = [
        "image_name",
        "patient_id",
        "view",
        "true_label",
    ]

    left = rep_metadata[columns].reset_index(
        drop=True
    ).copy()

    right = cam_metadata[columns].reset_index(
        drop=True
    ).copy()

    for df in [left, right]:
        df["image_name"] = df["image_name"].astype(str)
        df["patient_id"] = df["patient_id"].astype(str)
        df["view"] = df["view"].astype(str).str.upper()
        df["true_label"] = df["true_label"].astype(int)

    if not left.equals(right):
        raise ValueError(
            f"{model}/{split}: representation and "
            "attribution metadata are not aligned"
        )


# ============================================================
# LABEL-MATCHED COHORT SELECTION
# ============================================================

def select_matched_indices(
    metadata,
    view,
    seed,
    cohort_name,
):
    """
    Select a fixed number of normal and abnormal patients
    without replacement from the requested projection.

    Labels:
        0 = normal
        1 = abnormal
    """

    df = metadata.reset_index(drop=True).copy()

    df["view"] = df["view"].astype(str).str.upper()
    df["true_label"] = df["true_label"].astype(int)

    candidates = np.where(
        df["view"].to_numpy() == view
    )[0]

    selected = []

    rng = np.random.default_rng(seed)

    for label, required_count in [
        (0, MATCHED_NORMAL),
        (1, MATCHED_ABNORMAL),
    ]:
        label_candidates = candidates[
            df.iloc[candidates]["true_label"].to_numpy() == label
        ]

        if len(label_candidates) < required_count:
            raise ValueError(
                f"{cohort_name}: insufficient label-{label} "
                f"samples. Required={required_count}, "
                f"available={len(label_candidates)}"
            )

        chosen = rng.choice(
            label_candidates,
            size=required_count,
            replace=False,
        )

        selected.extend(chosen.tolist())

    selected = np.asarray(selected, dtype=int)

    # Randomize the selected cohort order.
    selected = rng.permutation(selected)

    selected_meta = df.iloc[selected].reset_index(drop=True)

    if selected_meta["image_name"].duplicated().any():
        raise ValueError(
            f"{cohort_name}: duplicate image IDs"
        )

    if selected_meta["patient_id"].duplicated().any():
        raise ValueError(
            f"{cohort_name}: duplicate patients"
        )

    counts = selected_meta["true_label"].value_counts()

    if (
        int(counts.get(0, 0)) != MATCHED_NORMAL
        or int(counts.get(1, 0)) != MATCHED_ABNORMAL
    ):
        raise ValueError(
            f"{cohort_name}: matched label counts incorrect"
        )

    return selected, selected_meta


# ============================================================
# LOAD AND PREPARE MODEL DATA
# ============================================================

def load_all_spaces(model: str):
    print(f"\nLoading {model.upper()} artifacts...")

    train = load_representation(model, "train")
    validation = load_representation(model, "validation")
    test = load_representation(model, "test")

    train_cam, train_cam_meta = load_attribution(
        model, "train"
    )

    val_cam, val_cam_meta = load_attribution(
        model, "validation"
    )

    test_cam, test_cam_meta = load_attribution(
        model, "test"
    )

    # Training CAMs contain PA only.
    train_pa_meta = train["metadata"][
        train["metadata"]["view"].str.upper() == "PA"
    ].reset_index(drop=True)

    validate_alignment(
        train_pa_meta,
        train_cam_meta,
        model,
        "train",
    )

    validate_alignment(
        validation["metadata"],
        val_cam_meta,
        model,
        "validation",
    )

    validate_alignment(
        test["metadata"],
        test_cam_meta,
        model,
        "test",
    )

    spaces = {
        "output": {
            "train": train["output"],
            "validation": validation["output"],
            "test": test["output"],
        },
        "embedding": {
            "train": train["embedding"],
            "validation": validation["embedding"],
            "test": test["embedding"],
        },
        "attribution": {
            "train": train_cam,
            "validation": val_cam,
            "test": test_cam,
        },
    }

    metadata_by_space = {
        "output": {
            "train": train["metadata"],
            "validation": validation["metadata"],
            "test": test["metadata"],
        },
        "embedding": {
            "train": train["metadata"],
            "validation": validation["metadata"],
            "test": test["metadata"],
        },
        "attribution": {
            "train": train_cam_meta,
            "validation": val_cam_meta,
            "test": test_cam_meta,
        },
    }

    # Fixed cohort selection, identical across all feature spaces.
    selected = {}

    selected["validation_pa"] = select_matched_indices(
        validation["metadata"],
        "PA",
        SEED + 1,
        "validation_pa",
    )

    selected["test_pa"] = select_matched_indices(
        test["metadata"],
        "PA",
        SEED + 2,
        "test_pa",
    )

    selected["test_ap"] = select_matched_indices(
        test["metadata"],
        "AP",
        SEED + 3,
        "test_ap",
    )

    # Verify training PA reference.
    train_pa = (
        train["metadata"]["view"].str.upper().to_numpy() == "PA"
    )

    if int(train_pa.sum()) != 1355:
        raise ValueError(
            "Expected 1355 PA training reference samples"
        )

    for cohort_name, (_, cohort_meta) in selected.items():
        if len(cohort_meta) != MATCHED_TOTAL:
            raise ValueError(
                f"{cohort_name}: unexpected cohort size"
            )

    # The selected cohorts must have identical label counts.
    for cohort_name in [
        "validation_pa",
        "test_pa",
        "test_ap",
    ]:
        _, cohort_meta = selected[cohort_name]

        counts = cohort_meta["true_label"].value_counts()

        print(
            f"{cohort_name}: "
            f"normal={counts.get(0, 0)}, "
            f"abnormal={counts.get(1, 0)}"
        )

    print("Training PA reference:", int(train_pa.sum()))
    print("Matched cohort size:", MATCHED_TOTAL)
    print("Attribution alignment: verified")

    return spaces, metadata_by_space, selected


# ============================================================
# RBF KERNEL AND MMD
# ============================================================

def rbf_kernel(x, y, gamma):
    x2 = np.sum(x * x, axis=1)[:, None]
    y2 = np.sum(y * y, axis=1)[None, :]

    distances = np.maximum(
        x2 + y2 - 2.0 * x @ y.T,
        0.0,
    )

    return np.exp(-gamma * distances)


def estimate_gamma(reference):
    distances = pdist(
        reference,
        metric="sqeuclidean",
    )

    positive = distances[distances > 0]

    if not len(positive):
        raise ValueError(
            "Reference features are all identical"
        )

    median_distance = float(np.median(positive))

    return 1.0 / max(median_distance, 1e-12)


def mmd_from_kernels(
    k_rr_mean,
    k_rc,
    k_cc,
    indices,
):
    selected_cross = k_rc[:, indices]

    selected_within = k_cc[
        np.ix_(indices, indices)
    ]

    return float(
        k_rr_mean
        + selected_within.mean()
        - 2.0 * selected_cross.mean()
    )


# ============================================================
# WINDOW GENERATION
# ============================================================

def make_window_starts(segment_length):
    last_start = segment_length - WINDOW_SIZE

    if last_start < 0:
        raise ValueError(
            "Segment shorter than monitoring window"
        )

    starts = list(
        range(0, last_start + 1, STRIDE)
    )

    if starts[-1] != last_start:
        starts.append(last_start)

    return starts


# ============================================================
# CONDITIONAL PERMUTATION CALIBRATION
# ============================================================

def calibrate_threshold(
    k_rr_mean,
    k_reference_validation,
    k_validation_validation,
    validation_count,
    seed,
):
    """
    Conditional permutation calibration using the matched
    PA validation cohort.

    Each permutation uses all selected validation observations
    exactly once, without replacement.

    Threshold is based on the maximum window statistic.
    """

    rng = np.random.default_rng(seed)

    starts = make_window_starts(validation_count)

    sequence_maxima = np.empty(
        PERMUTATION_REPLICATES,
        dtype=np.float64,
    )

    for replicate in range(PERMUTATION_REPLICATES):
        sequence = rng.permutation(validation_count)

        window_statistics = []

        for start in starts:
            indices = sequence[
                start:start + WINDOW_SIZE
            ]

            statistic = mmd_from_kernels(
                k_rr_mean,
                k_reference_validation,
                k_validation_validation,
                indices,
            )

            window_statistics.append(statistic)

        sequence_maxima[replicate] = max(
            window_statistics
        )

    threshold = float(
        np.quantile(
            sequence_maxima,
            CALIBRATION_QUANTILE,
            method="higher",
        )
    )

    return threshold, sequence_maxima


# ============================================================
# SEQUENTIAL EVALUATION
# ============================================================

def evaluate_stream(
    k_rr_mean,
    k_reference_test,
    k_test_test,
    test_pa_features_meta,
    test_ap_features_meta,
    threshold,
    seed,
):
    rng = np.random.default_rng(seed)

    pa_X, pa_meta = test_pa_features_meta
    ap_X, ap_meta = test_ap_features_meta

    if len(pa_X) != MATCHED_TOTAL:
        raise ValueError("Incorrect matched PA cohort size")

    if len(ap_X) != MATCHED_TOTAL:
        raise ValueError("Incorrect matched AP cohort size")

    # Randomize order within each projection group.
    pa_order = rng.permutation(len(pa_X))
    ap_order = rng.permutation(len(ap_X))

    # Concatenate PA stable segment followed by AP shift segment.
    features = np.concatenate(
        [pa_X[pa_order], ap_X[ap_order]],
        axis=0,
    )

    metadata = pd.concat(
        [
            pa_meta.iloc[pa_order],
            ap_meta.iloc[ap_order],
        ],
        ignore_index=True,
    )

    if len(features) != 2 * MATCHED_TOTAL:
        raise ValueError("Unexpected test stream size")

    # Calculate kernels on the selected, label-matched stream.
    k_rt = rbf_kernel(
        reference_features_current,
        features,
        current_gamma,
    )

    k_tt = rbf_kernel(
        features,
        features,
        current_gamma,
    )

    pa_starts = make_window_starts(MATCHED_TOTAL)

    ap_starts = [
        MATCHED_TOTAL + start
        for start in make_window_starts(MATCHED_TOTAL)
    ]

    records = []

    for phase, starts in [
        ("PA_stable", pa_starts),
        ("AP_shift", ap_starts),
    ]:
        for start in starts:
            indices = np.arange(
                start,
                start + WINDOW_SIZE,
            )

            statistic = mmd_from_kernels(
                k_rr_mean,
                k_rt,
                k_tt,
                indices,
            )

            window_meta = metadata.iloc[indices]

            abnormal_count = int(
                (window_meta["true_label"].astype(int) == 1).sum()
            )

            alarm = statistic > threshold

            if phase == "PA_stable":
                delay = None
            else:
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
                "normal_count": int(
                    WINDOW_SIZE - abnormal_count
                ),
                "abnormal_count": abnormal_count,
                "abnormal_fraction": (
                    abnormal_count / WINDOW_SIZE
                ),
                "mmd_squared": statistic,
                "threshold": threshold,
                "alarm": bool(alarm),
            })

    result = pd.DataFrame(records)

    stable = result[
        result["phase"] == "PA_stable"
    ]

    shifted = result[
        result["phase"] == "AP_shift"
    ]

    detected = shifted[
        shifted["alarm"]
    ]

    if len(detected):
        detection_delay = int(
            detected.iloc[0]["samples_since_shift"]
        )
    else:
        detection_delay = None

    metrics = {
        "stable_windows": len(stable),
        "shift_windows": len(shifted),
        "stable_false_alarm": bool(
            stable["alarm"].any()
        ),
        "stable_window_alarm_count": int(
            stable["alarm"].sum()
        ),
        "shift_detected": bool(len(detected)),
        "shift_window_alarm_count": int(
            shifted["alarm"].sum()
        ),
        "detection_delay_samples": detection_delay,
        "missed_shift": bool(len(detected) == 0),
        "stable_mean_abnormal_fraction": float(
            stable["abnormal_fraction"].mean()
        ),
        "shift_mean_abnormal_fraction": float(
            shifted["abnormal_fraction"].mean()
        ),
    }

    return result, metrics


# ============================================================
# RUN ONE FEATURE SPACE
# ============================================================

def run_feature_space(
    model,
    space_name,
    features,
    metadata,
    selected,
):
    global reference_features_current
    global current_gamma

    print(
        f"\n{model.upper()} | {space_name.upper()}"
    )

    train_meta = metadata["train"]

    train_pa = (
        train_meta["view"].str.upper().to_numpy() == "PA"
    )

    if space_name == "attribution":
        if not (
            train_meta["view"].str.upper() == "PA"
        ).all():
            raise ValueError(
                "Training attribution metadata must be PA-only"
            )

        reference = features["train"]

    else:
        reference = features["train"][train_pa]

    if len(reference) != 1355:
        raise ValueError(
            f"Expected 1355 PA reference samples, "
            f"got {len(reference)}"
        )

    # Matched validation PA.
    val_indices, val_meta = selected["validation_pa"]

    calibration = features["validation"][val_indices]

    # Matched test PA and AP.
    pa_indices, pa_meta = selected["test_pa"]
    ap_indices, ap_meta = selected["test_ap"]

    pa_features = features["test"][pa_indices]
    ap_features = features["test"][ap_indices]

    if len(calibration) != MATCHED_TOTAL:
        raise ValueError("Validation cohort size mismatch")

    # Fixed RBF bandwidth from PA training reference only.
    gamma = estimate_gamma(reference)

    k_rr = rbf_kernel(
        reference,
        reference,
        gamma,
    )

    k_rr_mean = float(k_rr.mean())

    k_rv = rbf_kernel(
        reference,
        calibration,
        gamma,
    )

    k_vv = rbf_kernel(
        calibration,
        calibration,
        gamma,
    )

    threshold, calibration_maxima = calibrate_threshold(
        k_rr_mean,
        k_rv,
        k_vv,
        len(calibration),
        SEED,
    )

    # Store current reference and bandwidth for stream evaluation.
    reference_features_current = reference
    current_gamma = gamma

    # Precompute kernels over the selected test cohorts.
    selected_test_features = np.concatenate(
        [pa_features, ap_features],
        axis=0,
    )

    k_rt = rbf_kernel(
        reference,
        selected_test_features,
        gamma,
    )

    k_tt = rbf_kernel(
        selected_test_features,
        selected_test_features,
        gamma,
    )

    # Evaluate the stream using the already-computed kernels.
    # The stream order is generated deterministically here.
    rng = np.random.default_rng(SEED)

    pa_order = rng.permutation(len(pa_features))
    ap_order = rng.permutation(len(ap_features))

    stream_indices = np.concatenate([
        pa_order,
        MATCHED_TOTAL + ap_order,
    ])

    stream_meta = pd.concat(
        [
            pa_meta.iloc[pa_order],
            ap_meta.iloc[ap_order],
        ],
        ignore_index=True,
    )

    starts_by_phase = [
        (
            "PA_stable",
            make_window_starts(MATCHED_TOTAL),
        ),
        (
            "AP_shift",
            [
                MATCHED_TOTAL + start
                for start in make_window_starts(MATCHED_TOTAL)
            ],
        ),
    ]

    records = []

    for phase, starts in starts_by_phase:
        for start in starts:
            indices = stream_indices[
                start:start + WINDOW_SIZE
            ]

            statistic = mmd_from_kernels(
                k_rr_mean,
                k_rt,
                k_tt,
                indices,
            )

            window_meta = stream_meta.iloc[
                start:start + WINDOW_SIZE
            ]

            abnormal_count = int(
                (window_meta["true_label"].astype(int) == 1).sum()
            )

            alarm = statistic > threshold

            if phase == "PA_stable":
                delay = None
            else:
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
                "normal_count": int(
                    WINDOW_SIZE - abnormal_count
                ),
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
        "stable_windows": len(stable),
        "shift_windows": len(shifted),
        "stable_false_alarm": bool(
            stable["alarm"].any()
        ),
        "stable_window_alarm_count": int(
            stable["alarm"].sum()
        ),
        "shift_detected": bool(len(detected)),
        "shift_window_alarm_count": int(
            shifted["alarm"].sum()
        ),
        "detection_delay_samples": detection_delay,
        "missed_shift": bool(len(detected) == 0),
        "stable_mean_abnormal_fraction": float(
            stable["abnormal_fraction"].mean()
        ),
        "shift_mean_abnormal_fraction": float(
            shifted["abnormal_fraction"].mean()
        ),
    }

    output_dir = (
        OUTPUT_ROOT / model / space_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    windows.to_csv(
        output_dir / "test_window_statistics.csv",
        index=False,
    )

    result = {
        "experiment": "label_matched_sequential_projection_shift",
        "architecture": model,
        "feature_space": space_name,

        "cohort_design": {
            "reference": "Full PA training cohort",
            "reference_samples": len(reference),
            "validation": "Matched PA validation cohort",
            "validation_samples": len(calibration),
            "test_PA": "Matched PA stable cohort",
            "test_AP": "Matched AP shifted cohort",
            "normal_per_matched_cohort": MATCHED_NORMAL,
            "abnormal_per_matched_cohort": MATCHED_ABNORMAL,
            "total_per_matched_cohort": MATCHED_TOTAL,
            "sampling": "Without replacement",
            "seed": SEED,
        },

        "calibration": {
            "method": (
                "Conditional permutation of matched PA "
                "validation cohort without replacement"
            ),
            "permutation_replicates": PERMUTATION_REPLICATES,
            "quantile": CALIBRATION_QUANTILE,
            "threshold": threshold,
            "maximum_statistic_mean": float(
                calibration_maxima.mean()
            ),
            "limitation": (
                "Conditional calibration on one observed "
                "validation cohort; not an independent "
                "population false-alarm guarantee"
            ),
        },

        "kernel": {
            "type": "RBF",
            "gamma": gamma,
            "bandwidth_source": "Full PA training reference",
        },

        "test": {
            "window_size": WINDOW_SIZE,
            "stride": STRIDE,
            "stable_samples": MATCHED_TOTAL,
            "shift_samples": MATCHED_TOTAL,
        },

        "metrics": metrics,

        "interpretation": (
            "Label-matched sensitivity analysis of a "
            "cross-sectional projection-associated cohort shift. "
            "Matching binary label proportions does not eliminate "
            "all clinical confounding or establish causality."
        ),
    }

    with (
        output_dir / "results.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("Reference:", reference.shape)
    print("Calibration:", calibration.shape)
    print("Test PA:", pa_features.shape)
    print("Test AP:", ap_features.shape)
    print("Threshold:", threshold)
    print("Metrics:", json.dumps(metrics, indent=2))
    print("Saved:", output_dir)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    for model in MODELS:
        spaces, metadata_by_space, selected = load_all_spaces(
            model
        )

        for space_name in FEATURE_SPACES:
            run_feature_space(
                model,
                space_name,
                spaces[space_name],
                metadata_by_space[space_name],
                selected,
            )

    print(
        "\nAll label-matched sensitivity experiments completed."
    )


if __name__ == "__main__":
    main()
