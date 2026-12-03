"""Evaluation metrics for real-data representation drift experiments."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _validate_samples(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("Both inputs must be 2D feature matrices.")

    if x.shape[1] != y.shape[1]:
        raise ValueError("Reference and shifted feature dimensions differ.")

    if len(x) < 2 or len(y) < 2:
        raise ValueError("Each group must contain at least two samples.")

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Features contain NaN or infinite values.")

    return x, y


def _rbf_kernel(x, y, gamma):
    x2 = np.sum(x * x, axis=1)[:, None]
    y2 = np.sum(y * y, axis=1)[None, :]
    distances = np.maximum(x2 + y2 - 2.0 * x @ y.T, 0.0)
    return np.exp(-gamma * distances)


def _median_gamma(pooled):
    # Estimate bandwidth once and keep it fixed across permutations.
    distances = np.sum(
        (pooled[:, None, :] - pooled[None, :, :]) ** 2,
        axis=2,
    )
    positive = distances[distances > 0]

    if not positive.size:
        return 1.0

    median_distance = float(np.median(positive))
    return 1.0 / max(median_distance, 1e-12)


def _mmd_with_gamma(x, y, gamma):
    return float(
        _rbf_kernel(x, x, gamma).mean()
        + _rbf_kernel(y, y, gamma).mean()
        - 2.0 * _rbf_kernel(x, y, gamma).mean()
    )


def mmd_permutation_test(
    x,
    y,
    permutations=999,
    seed=42,
):
    """Biased squared RBF-MMD with a fixed bandwidth permutation test."""

    x, y = _validate_samples(x, y)

    if permutations < 1:
        raise ValueError("permutations must be at least 1.")

    pooled = np.vstack([x, y])
    n_x = len(x)

    gamma = _median_gamma(pooled)
    observed = _mmd_with_gamma(x, y, gamma)

    rng = np.random.default_rng(seed)
    exceedances = 0

    for _ in range(permutations):
        order = rng.permutation(len(pooled))
        perm_x = pooled[order[:n_x]]
        perm_y = pooled[order[n_x:]]

        permuted_statistic = _mmd_with_gamma(
            perm_x, perm_y, gamma
        )

        if permuted_statistic >= observed:
            exceedances += 1

    p_value = (exceedances + 1) / (permutations + 1)

    return {
        "mmd_squared": float(observed),
        "p_value": float(p_value),
        "gamma": float(gamma),
        "permutations": int(permutations),
    }


def repeated_c2st(
    x,
    y,
    repeats=10,
    seed=42,
):
    """Repeated held-out logistic C2ST with train-only scaling."""

    x, y = _validate_samples(x, y)

    if repeats < 2:
        raise ValueError("Use at least two repetitions.")

    features = np.vstack([x, y])
    labels = np.concatenate([
        np.zeros(len(x), dtype=int),
        np.ones(len(y), dtype=int),
    ])

    splitter = StratifiedShuffleSplit(
        n_splits=repeats,
        test_size=0.30,
        random_state=seed,
    )

    results = []

    for repeat, (train_idx, test_idx) in enumerate(
        splitter.split(features, labels)
    ):
        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                max_iter=2000,
                class_weight="balanced",
                random_state=seed + repeat,
            ),
        )

        classifier.fit(
            features[train_idx],
            labels[train_idx],
        )

        scores = classifier.predict_proba(
            features[test_idx]
        )[:, 1]

        predictions = (scores >= 0.5).astype(int)

        results.append({
            "repeat": repeat + 1,
            "accuracy": float(
                accuracy_score(labels[test_idx], predictions)
            ),
            "roc_auc": float(
                roc_auc_score(labels[test_idx], scores)
            ),
        })

    accuracies = np.array(
        [result["accuracy"] for result in results]
    )
    aucs = np.array(
        [result["roc_auc"] for result in results]
    )

    return {
        "mean_accuracy": float(accuracies.mean()),
        "std_accuracy": float(accuracies.std(ddof=1)),
        "mean_roc_auc": float(aucs.mean()),
        "std_roc_auc": float(aucs.std(ddof=1)),
        "repeats": results,
    }
