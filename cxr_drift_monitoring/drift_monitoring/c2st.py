from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

@dataclass
class C2STResult:
    mean_auroc: float
    std_auroc: float
    repeats: int
    scores: list

def c2st(reference, shifted, repeats=10, test_size=0.30, random_state=42):
    """Compare two representations. This AUROC is NOT disease AUROC."""
    a = np.asarray(reference, dtype=np.float32)
    b = np.asarray(shifted, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("Inputs must be 2D arrays with matching feature dimensions")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Inputs must be finite")
    X = np.concatenate([a, b])
    y = np.r_[np.zeros(len(a), dtype=int), np.ones(len(b), dtype=int)]
    cv = StratifiedShuffleSplit(n_splits=repeats, test_size=test_size,
                                random_state=random_state)
    scores = []
    for train, test in cv.split(X, y):
        clf = make_pipeline(StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000))
        clf.fit(X[train], y[train])
        scores.append(float(roc_auc_score(y[test], clf.predict_proba(X[test])[:, 1])))
    return C2STResult(float(np.mean(scores)),
                      float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
                      repeats, scores)
