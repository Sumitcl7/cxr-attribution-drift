from dataclasses import dataclass
import numpy as np
from sklearn.metrics import roc_auc_score

@dataclass
class MonitoringMetrics:
    detection_delay_windows: object
    false_alarm_rate: float
    shift_detection_auroc: object

def evaluate_monitoring(scores, shifted_flags, threshold, shift_onset):
    """Evaluate a 0/1 no-shift/shift stream; delay is measured in windows."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(shifted_flags, dtype=int)
    if s.ndim != 1 or y.ndim != 1 or len(s) != len(y):
        raise ValueError("scores and flags must be equal-length 1D arrays")
    if not 0 <= shift_onset < len(s) or not np.isfinite(s).all():
        raise ValueError("Invalid onset or non-finite scores")
    if np.any(y[:shift_onset] != 0) or np.any(y[shift_onset:] != 1):
        raise ValueError("Flags must be 0 before onset and 1 from onset onward")
    alarms = s > threshold.value
    pre = alarms[:shift_onset]
    far = float(pre.mean()) if len(pre) else 0.0
    post_alarm = np.flatnonzero(alarms[shift_onset:])
    delay = int(post_alarm[0]) if len(post_alarm) else None
    auc = float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else None
    return MonitoringMetrics(delay, far, auc)
