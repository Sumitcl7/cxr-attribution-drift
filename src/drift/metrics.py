"""Statistical drift detection: RBF-MMD and classifier two-sample test."""

from __future__ import annotations

import numpy as np


def rbf_kernel(x: np.ndarray, y: np.ndarray, gamma: float) -> np.ndarray:
    x2 = np.sum(x * x, axis=1)[:, None]
    y2 = np.sum(y * y, axis=1)[None, :]
    distances = np.maximum(x2 + y2 - 2 * x @ y.T, 0.0)
    return np.exp(-gamma * distances)


def mmd_statistic(x: np.ndarray, y: np.ndarray) -> float:
    """Biased squared MMD using an RBF kernel and median bandwidth."""
    pooled = np.vstack([x, y])
    distances = np.sum(
        (pooled[:, None, :] - pooled[None, :, :]) ** 2, axis=2
    )
    positive = distances[distances > 0]
    median_distance = np.median(positive) if positive.size else 1.0
    gamma = 1.0 / max(median_distance, 1e-12)

    kxx = rbf_kernel(x, x, gamma)
    kyy = rbf_kernel(y, y, gamma)
    kxy = rbf_kernel(x, y, gamma)

    return float(kxx.mean() + kyy.mean() - 2.0 * kxy.mean())


def mmd_permutation_test(
    x: np.ndarray, y: np.ndarray, permutations: int = 99, seed: int = 42
) -> tuple[float, float]:
    """Return observed MMD² and a permutation-test p-value."""
    rng = np.random.default_rng(seed)
    observed = mmd_statistic(x, y)
    pooled = np.vstack([x, y])
    n_x = len(x)
    exceedances = 0

    for _ in range(permutations):
        order = rng.permutation(len(pooled))
        perm_x = pooled[order[:n_x]]
        perm_y = pooled[order[n_x:]]
        if mmd_statistic(perm_x, perm_y) >= observed:
            exceedances += 1

    p_value = (exceedances + 1) / (permutations + 1)
    return observed, float(p_value)


def _standardize(train: np.ndarray, test: np.ndarray):
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return (train - mean) / scale, (test - mean) / scale


def _auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    positives = y_true == 1
    n_pos = int(positives.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    return float(
        (ranks[positives].sum() - n_pos * (n_pos + 1) / 2)
        / (n_pos * n_neg)
    )


def c2st(
    x: np.ndarray, y: np.ndarray, seed: int = 42, epochs: int = 500
) -> tuple[float, float]:
    """Train a logistic classifier and evaluate on a held-out test split."""
    rng = np.random.default_rng(seed)
    features = np.vstack([x, y]).astype(np.float64)
    labels = np.concatenate([np.zeros(len(x)), np.ones(len(y))])

    indices = rng.permutation(len(labels))
    split = int(0.7 * len(indices))
    train_idx, test_idx = indices[:split], indices[split:]

    x_train, x_test = _standardize(
        features[train_idx], features[test_idx]
    )
    y_train = labels[train_idx]
    y_test = labels[test_idx]

    weights = np.zeros(x_train.shape[1], dtype=np.float64)
    bias = 0.0
    learning_rate = 0.08
    l2 = 0.01

    for _ in range(epochs):
        logits = np.clip(x_train @ weights + bias, -30, 30)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        error = probabilities - y_train
        grad_w = (x_train.T @ error) / len(y_train) + l2 * weights
        grad_b = float(error.mean())
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

    test_logits = np.clip(x_test @ weights + bias, -30, 30)
    test_scores = 1.0 / (1.0 + np.exp(-test_logits))
    predictions = (test_scores >= 0.5).astype(int)
    accuracy = float((predictions == y_test).mean())
    auc = _auc_score(y_test.astype(int), test_scores)
    return accuracy, auc
