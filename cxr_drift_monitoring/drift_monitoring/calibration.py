from dataclasses import dataclass
import numpy as np

@dataclass
class Threshold:
    value: float
    quantile: float
    calibration_count: int

def calibrate_threshold(calibration_scores, quantile=0.99):
    """Prototype quantile threshold. Calibrate before shifted testing, then freeze."""
    x = np.asarray(calibration_scores, dtype=float)
    if x.ndim != 1 or len(x) < 10 or not np.isfinite(x).all():
        raise ValueError("Need at least 10 finite one-dimensional calibration scores")
    if not 0.5 < quantile < 1.0:
        raise ValueError("quantile must be between 0.5 and 1.0")
    return Threshold(float(np.quantile(x, quantile)), quantile, len(x))
