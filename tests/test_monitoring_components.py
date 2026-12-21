import numpy as np
from drift_monitoring.c2st import c2st
from drift_monitoring.calibration import calibrate_threshold
from drift_monitoring.monitor import monitor_scores
from drift_monitoring.metrics import evaluate_monitoring

def test_c2st_returns_auc_range():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(60, 4))
    b = rng.normal(loc=0.8, size=(60, 4))
    result = c2st(a, b, repeats=3)
    assert 0.0 <= result.mean_auroc <= 1.0

def test_calibration_and_alarm_stream():
    threshold = calibrate_threshold(np.linspace(0.0, 0.2, 30), quantile=0.90)
    events = monitor_scores([0.01, 0.05, 0.5], threshold)
    assert len(events) == 3
    assert events[-1].alarm

def test_monitoring_metrics():
    threshold = calibrate_threshold(np.linspace(0.0, 0.2, 30), quantile=0.90)
    scores = np.array([0.01, 0.02, 0.03, 0.4, 0.5])
    flags = np.array([0, 0, 0, 1, 1])
    result = evaluate_monitoring(scores, flags, threshold, shift_onset=3)
    assert result.detection_delay_windows is not None
    assert 0.0 <= result.false_alarm_rate <= 1.0
