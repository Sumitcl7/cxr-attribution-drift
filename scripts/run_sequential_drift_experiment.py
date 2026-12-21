
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.distance import pdist


# ============================================================
# PATHS AND EXPERIMENT CONFIGURATION
# ============================================================

BASE = Path(r"E:\AI-Research\experiment-results")

REP_ROOT = BASE / "representations"
CAM_ROOT = BASE / "gradcam_training"
VAL_CAM_ROOT = BASE / "gradcam_validation"
TEST_CAM_ROOT = BASE / "gradcam_test_full"

OUTPUT_ROOT = BASE / "sequential_drift_experiment"

MODELS = ["swin", "xcit"]
FEATURE_SPACES = ["output", "embedding", "attribution"]

WINDOW_SIZE = 32
STRIDE = 8

PERMUTATION_REPLICATES = 1000
CALIBRATION_QUANTILE = 0.95

SEED = 42

EXPECTED_COUNTS = {
    "train": 2710,
    "validation": 580,
    "test": 584,
}

EXPECTED_PA_COUNTS = {
    "train": 1355,
    "validation": 290,
    "test": 292,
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
            f"{EXPECTED_COUNTS[split]} rows, got {len(metadata)}"
        )

    if not np.array_equal(
        metadata["true_label"].to_numpy(),
        data["labels"],
    ):
        raise ValueError(
            f"{model}/{split}: label alignment mismatch"
        )

    required_columns = [
        "image_name",
        "patient_id",
        "view",
        "true_label",
    ]

    missing = [
        column for column in required_columns
        if column not in metadata.columns
    ]

    if missing:
        raise ValueError(
            f"{model}/{split}: missing metadata columns {missing}"
        )

    return {
        "output": data["logits"].reshape(-1, 1).astype(np.float64),
        "embedding": data["embeddings"].astype(np.float64),
        "metadata": metadata,
    }


# ============================================================
# ATTRIBUTION MAP LOADING
# ============================================================

def load_attribution(model: str, split: str):
    if split == "train":
        folder = CAM_ROOT / model
    elif split == "validation":
        folder = VAL_CAM_ROOT / model
    elif split == "test":
        folder = TEST_CAM_ROOT / model
    else:
        raise ValueError(f"Unsupported split: {split}")

    metadata_path = folder / "gradcam_metadata.csv"
    raw_dir = folder / "raw_maps"

    if not metadata_path.is_file() or not raw_dir.is_dir():
        raise FileNotFoundError(
            f"Missing attribution artifacts: {folder}"
        )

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
            f"{model}/{split}: no attribution maps found"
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

    for column in columns:
        if column not in rep_metadata.columns:
            raise ValueError(
                f"{model}/{split}: representation missing {column}"
            )

        if column not in cam_metadata.columns:
            raise ValueError(
                f"{model}/{split}: attribution missing {column}"
            )

    left = (
        rep_metadata[columns]
        .reset_index(drop=True)
        .copy()
    )

    right = (
        cam_metadata[columns]
        .reset_index(drop=True)
        .copy()
    )

    left["patient_id"] = left["patient_id"].astype(str)
    right["patient_id"] = right["patient_id"].astype(str)

    left["image_name"] = left["image_name"].astype(str)
    right["image_name"] = right["image_name"].astype(str)

    left["view"] = left["view"].astype(str).str.upper()
    right["view"] = right["view"].astype(str).str.upper()

    left["true_label"] = left["true_label"].astype(int)
    right["true_label"] = right["true_label"].astype(int)

    if not left.equals(right):
        raise ValueError(
            f"{model}/{split}: representation and attribution "
            "metadata are not row-aligned"
        )


# ============================================================
# LOAD ALL FEATURE SPACES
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

    # Training attribution maps contain PA samples only.
    # Align them against the PA subset of training representations.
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

    representation_metadata = {
        "train": train["metadata"],
        "validation": validation["metadata"],
        "test": test["metadata"],
    }

    attribution_metadata = {
        "train": train_cam_meta,
        "validation": val_cam_meta,
        "test": test_cam_meta,
    }

    metadata_by_space = {
        "output": representation_metadata,
        "embedding": representation_metadata,
        "attribution": attribution_metadata,
    }

    # Verify every feature array against its own metadata.
    for space_name in FEATURE_SPACES:
        for split in ["train", "validation", "test"]:
            X = spaces[space_name][split]
            meta = metadata_by_space[space_name][split]

            if len(X) != len(meta):
                raise ValueError(
                    f"{model}/{split}/{space_name}: "
                    f"feature count {len(X)} != "
                    f"metadata count {len(meta)}"
                )

            if not np.isfinite(X).all():
                raise ValueError(
                    f"{model}/{split}/{space_name}: "
                    "non-finite feature values"
                )

    if len(train_cam_meta) != EXPECTED_PA_COUNTS["train"]:
        raise ValueError(
            f"{model}: expected 1355 training PA maps, "
            f"got {len(train_cam_meta)}"
        )

    print("Training representation rows:", len(train["metadata"]))
    print("Training PA attribution maps:", len(train_cam_meta))
    print("Validation rows:", len(validation["metadata"]))
    print("Test rows:", len(test["metadata"]))
    print("All feature/metadata alignments verified.")

    return spaces, metadata_by_space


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
            "Segment is shorter than the monitoring window"
        )

    starts = list(
        range(0, last_start + 1, STRIDE)
    )

    # Include the final valid window if stride misses it.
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
    Conditional permutation calibration.

    Each replicate randomizes the order of all distinct PA
    validation observations without replacement.

    The threshold is based on the maximum window statistic
    from each randomized sequence.

    This is conditional on the observed validation cohort.
    It is not an independent-cohort false-alarm guarantee.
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
# SEQUENTIAL TEST STREAM EVALUATION
# ============================================================

def evaluate_stream(
    k_rr_mean,
    k_reference_test,
    k_test_test,
    test_metadata,
    threshold,
    seed,
):
    rng = np.random.default_rng(seed)

    pa_indices = np.where(
        test_metadata["view"].str.upper().to_numpy() == "PA"
    )[0]

    ap_indices = np.where(
        test_metadata["view"].str.upper().to_numpy() == "AP"
    )[0]

    if len(pa_indices) != 292 or len(ap_indices) != 292:
        raise ValueError(
            "Expected 292 PA and 292 AP test samples"
        )

    # Randomize within each projection group.
    # Keep PA first, followed by AP.
    pa_order = rng.permutation(pa_indices)
    ap_order = rng.permutation(ap_indices)

    stream = np.concatenate([
        pa_order,
        ap_order,
    ])

    # No window is allowed to cross the PA/AP boundary.
    pa_starts = make_window_starts(292)

    ap_starts = [
        292 + start
        for start in make_window_starts(292)
    ]

    records = []

    for phase, starts in [
        ("PA_stable", pa_starts),
        ("AP_shift", ap_starts),
    ]:
        for start in starts:
            global_indices = stream[
                start:start + WINDOW_SIZE
            ]

            statistic = mmd_from_kernels(
                k_rr_mean,
                k_reference_test,
                k_test_test,
                global_indices,
            )

            alarm = statistic > threshold

            if phase == "PA_stable":
                delay = None
            else:
                # Samples observed after shift onset,
                # when the full window becomes available.
                delay = (
                    start + WINDOW_SIZE - 292
                )

            records.append({
                "phase": phase,
                "window_start": int(start),
                "window_end": int(
                    start + WINDOW_SIZE - 1
                ),
                "samples_since_shift": delay,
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

    false_alarm = bool(
        stable["alarm"].any()
    )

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
        "stable_false_alarm": false_alarm,
        "shift_detected": bool(len(detected)),
        "detection_delay_samples": detection_delay,
        "missed_shift": bool(len(detected) == 0),
        "stable_window_alarm_count": int(
            stable["alarm"].sum()
        ),
        "shift_window_alarm_count": int(
            shifted["alarm"].sum()
        ),
    }

    return result, metrics


# ============================================================
# RUN ONE MODEL / FEATURE SPACE
# ============================================================

def run_feature_space(
    model,
    space_name,
    features,
    metadata,
):
    print(
        f"\n{model.upper()} | {space_name.upper()}"
    )

    train_meta = metadata["train"]
    val_meta = metadata["validation"]
    test_meta = metadata["test"]

    train_pa = (
        train_meta["view"].str.upper().to_numpy() == "PA"
    )

    val_pa = (
        val_meta["view"].str.upper().to_numpy() == "PA"
    )

    # Training attribution features are already PA-only.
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

    calibration = features["validation"][val_pa]

    if len(reference) != 1355:
        raise ValueError(
            f"Expected 1355 PA reference samples, "
            f"got {len(reference)}"
        )

    if len(calibration) != 290:
        raise ValueError(
            f"Expected 290 PA calibration samples, "
            f"got {len(calibration)}"
        )

    # Estimate kernel bandwidth using training PA only.
    gamma = estimate_gamma(reference)

    # Training reference kernel.
    k_rr = rbf_kernel(
        reference,
        reference,
        gamma,
    )

    k_rr_mean = float(k_rr.mean())

    # Validation kernels.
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

    # Test kernels.
    k_rt = rbf_kernel(
        reference,
        features["test"],
        gamma,
    )

    k_tt = rbf_kernel(
        features["test"],
        features["test"],
        gamma,
    )

    windows, metrics = evaluate_stream(
        k_rr_mean,
        k_rt,
        k_tt,
        test_meta,
        threshold,
        SEED,
    )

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
        "experiment": (
            "sequential_projection_associated_shift"
        ),
        "architecture": model,
        "feature_space": space_name,

        "reference": {
            "population": "PA training",
            "samples": len(reference),
            "dimensions": int(reference.shape[1]),
        },

        "calibration": {
            "population": "PA validation",
            "samples": len(calibration),
            "permutation_replicates": (
                PERMUTATION_REPLICATES
            ),
            "quantile": CALIBRATION_QUANTILE,
            "threshold": threshold,
            "calibration_maximum_mean": float(
                calibration_maxima.mean()
            ),
            "method": (
                "Conditional permutation of the observed "
                "PA validation cohort without replacement"
            ),
            "limitation": (
                "Conditional calibration; not an independent "
                "population false-alarm guarantee"
            ),
        },

        "test": {
            "stable_samples": 292,
            "shift_samples": 292,
            "window_size": WINDOW_SIZE,
            "stride": STRIDE,
            "seed": SEED,
        },

        "kernel": {
            "type": "RBF",
            "gamma": gamma,
            "bandwidth_source": (
                "PA training reference only"
            ),
        },

        "metrics": metrics,

        "interpretation": (
            "Controlled cross-sectional projection-associated "
            "cohort shift. Not causal or temporal clinical drift. "
            "Projection is confounded with patient-group membership "
            "in this split."
        ),
    }

    with (
        output_dir / "results.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(
            result,
            f,
            indent=2,
        )

    print("Reference samples:", len(reference))
    print("Calibration samples:", len(calibration))
    print("Threshold:", threshold)

    print(
        "Metrics:",
        json.dumps(metrics, indent=2),
    )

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
        spaces, metadata_by_space = load_all_spaces(
            model
        )

        for space_name in FEATURE_SPACES:
            run_feature_space(
                model,
                space_name,
                spaces[space_name],
                metadata_by_space[space_name],
            )

    print(
        "\nAll sequential experiments completed."
    )


if __name__ == "__main__":
    main()
