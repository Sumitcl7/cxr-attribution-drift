
from __future__ import annotations

import json
import threading
import uuid

from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_DIR = ROOT / "artifacts" / "live_monitoring_calibration"

WINDOW_SIZE = 32
STRIDE = 8
SESSION_SIZE = 290

def window_starts(n):
    starts = list(range(0, n - WINDOW_SIZE + 1, STRIDE))
    final_start = n - WINDOW_SIZE

    if final_start not in starts:
        starts.append(final_start)

    return starts

MODELS = ("Swin", "XCiT", "VMamba")
FEATURE_SPACES = ("output", "embedding")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def validate_features(features, expected_dim=None):
    features = np.asarray(features, dtype=np.float32)

    if features.ndim == 1:
        features = features.reshape(1, -1)

    if features.ndim != 2:
        raise ValueError("Features must be a 2D matrix.")

    if not np.isfinite(features).all():
        raise ValueError("Features contain non-finite values.")

    if expected_dim is not None and features.shape[1] != expected_dim:
        raise ValueError(
            f"Expected {expected_dim} features, "
            f"received {features.shape[1]}."
        )

    return features


def squared_distances(x, y):
    x_norm = np.sum(x * x, axis=1, keepdims=True)
    y_norm = np.sum(y * y, axis=1, keepdims=True).T

    distances = x_norm + y_norm - 2.0 * (x @ y.T)

    return np.maximum(distances, 0.0)


class Calibration:

    def __init__(self, model, feature_space):

        folder = (
            CALIBRATION_DIR
            / f"{model.lower()}_{feature_space}"
        )

        metadata_path = folder / "calibration.json"
        baseline_path = folder / "baseline.npz"

        if not metadata_path.exists() or not baseline_path.exists():
            raise FileNotFoundError(
                f"Calibration files missing: {folder}"
            )

        with open(metadata_path, encoding="utf-8") as f:
            metadata = json.load(f)

        with np.load(baseline_path, allow_pickle=False) as data:
            reference = data["reference_features"].astype(np.float32)

        reference = validate_features(reference)

        if metadata["model"] != model:
            raise ValueError("Calibration model mismatch.")

        if metadata["feature_space"] != feature_space:
            raise ValueError("Calibration feature-space mismatch.")

        if metadata["reference_view"] != "PA":
            raise ValueError("Expected a PA reference distribution.")

        if metadata["reference_samples"] != len(reference):
            raise ValueError("Reference sample count mismatch.")

        if metadata["window_size"] != WINDOW_SIZE:
            raise ValueError("Window size mismatch.")

        if metadata["stride"] != STRIDE:
            raise ValueError("Stride mismatch.")

        if metadata["operational_session_size"] != SESSION_SIZE:
            raise ValueError("Session size mismatch.")

        gamma = float(metadata["gamma"])
        threshold = float(metadata["threshold"])

        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("Invalid RBF gamma.")

        if not np.isfinite(threshold):
            raise ValueError("Invalid calibration threshold.")

        self.model = model
        self.feature_space = feature_space
        self.reference = reference
        self.gamma = gamma
        self.threshold = threshold

        # Exact biased reference self-kernel term.
        self.reference_term = self._kernel(
            reference, reference
        ).mean()

        self.metadata = metadata

    def _kernel(self, x, y):
        return np.exp(
            -self.gamma * squared_distances(x, y)
        )

    def score(self, window):

        window = validate_features(
            window,
            expected_dim=self.reference.shape[1],
        )

        if len(window) != WINDOW_SIZE:
            raise ValueError(
                f"Expected a {WINDOW_SIZE}-sample window."
            )

        reference_window = self._kernel(
            self.reference, window
        ).mean()

        window_window = self._kernel(
            window, window
        ).mean()

        return float(
            self.reference_term
            + window_window
            - 2.0 * reference_window
        )


class MonitoringEngine:

    def __init__(self):

        self.lock = threading.RLock()

        self.calibrations = {}

        for model in MODELS:
            for feature_space in FEATURE_SPACES:

                key = (model, feature_space)

                self.calibrations[key] = Calibration(
                    model,
                    feature_space,
                )

        self.sessions = {}

    def start_session(self):

        with self.lock:

            session_id = str(uuid.uuid4())

            self.sessions[session_id] = {
                "id": session_id,
                "status": "active",
                "created_at": timestamp(),
                "ended_at": None,
                "observations": 0,
                "window_count": 0,
                "window_starts": window_starts(SESSION_SIZE),
                "next_window_index": 0,
                "buffers": {
                    model: {
                        feature: deque()
                        for feature in FEATURE_SPACES
                    }
                    for model in MODELS
                },
                "scores": [],
                "alerts": [],
            }

            return {
                "session_id": session_id,
                "status": "active",
                "maximum_observations": SESSION_SIZE,
                "window_size": WINDOW_SIZE,
                "stride": STRIDE,
            }

    def end_session(self, session_id):

        with self.lock:

            session = self._get_session(session_id)

            session["status"] = "completed"
            session["ended_at"] = timestamp()

            return self.summary(session_id)

    def _get_session(self, session_id):

        if session_id not in self.sessions:
            raise ValueError("Monitoring session not found.")

        session = self.sessions[session_id]

        if session["status"] != "active":
            raise ValueError("Monitoring session is not active.")

        return session

    def add_observation(self, session_id, model_features):

        with self.lock:

            session = self._get_session(session_id)

            if session["observations"] >= SESSION_SIZE:
                raise ValueError(
                    "Monitoring session reached its 290-observation limit."
                )

            missing_models = set(MODELS) - set(model_features)

            if missing_models:
                raise ValueError(
                    f"Missing model features: {sorted(missing_models)}"
                )

            prepared = {}

            # Validate every feature before modifying the session.
            for model in MODELS:

                prepared[model] = {}

                for feature in FEATURE_SPACES:

                    if feature not in model_features[model]:
                        raise ValueError(
                            f"Missing {model} {feature} features."
                        )

                    calibration = self.calibrations[(model, feature)]

                    values = validate_features(
                        model_features[model][feature],
                        calibration.reference.shape[1],
                    )

                    if len(values) != 1:
                        raise ValueError(
                            "Each observation must contain exactly one sample."
                        )

                    prepared[model][feature] = values[0].copy()

            index = session["observations"]

            for model in MODELS:
                for feature in FEATURE_SPACES:
                    session["buffers"][model][feature].append(
                        prepared[model][feature]
                    )

            session["observations"] += 1


            results = []

            # Process every window that has become complete.
            # This includes the final calibration window at start=258.
            while session["next_window_index"] < len(
                session["window_starts"]
            ):

                start = session["window_starts"][
                    session["next_window_index"]
                ]

                end = start + WINDOW_SIZE

                if end > session["observations"]:
                    break

                for model in MODELS:
                    for feature in FEATURE_SPACES:

                        values = list(
                            session["buffers"][model][feature]
                        )

                        window = np.stack(values[start:end])

                        calibration = self.calibrations[
                            (model, feature)
                        ]

                        score = calibration.score(window)

                        alert = score > calibration.threshold

                        result = {
                            "model": model,
                            "feature_space": feature,
                            "window_start": start,
                            "window_end": end,
                            "score": score,
                            "threshold": calibration.threshold,
                            "drift_detected": bool(alert),
                            "timestamp": timestamp(),
                        }

                        session["scores"].append(result)

                        if alert:
                            session["alerts"].append(result)

                        results.append(result)

                session["window_count"] += 1
                session["next_window_index"] += 1

            return {
                "session_id": session_id,
                "observation_index": index,
                "observations": session["observations"],
                "window_results": results,
            }


    def summary(self, session_id):

        with self.lock:

            if session_id not in self.sessions:
                raise ValueError("Monitoring session not found.")

            session = self.sessions[session_id]

            return {
                "session_id": session_id,
                "status": session["status"],
                "observations": session["observations"],
                "windows_evaluated": session["window_count"],
                "score_count": len(session["scores"]),
                "alert_count": len(session["alerts"]),
                "alerts": list(session["alerts"]),
            }


# Load frozen calibration once when the module is initialized.
monitoring_engine = MonitoringEngine()
