from dataclasses import dataclass
import numpy as np
from .calibration import Threshold

@dataclass
class DetectionEvent:
    index: int
    score: float
    threshold: float
    alarm: bool

def monitor_scores(scores, threshold: Threshold):
    """Apply an already calibrated, frozen threshold to an ordered score stream."""
    events = []
    for i, value in enumerate(scores):
        score = float(value)
        if not np.isfinite(score):
            raise ValueError(f"Non-finite score at stream index {i}")
        events.append(DetectionEvent(i, score, threshold.value,
                                     score > threshold.value))
    return events
