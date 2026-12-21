import numpy as np
from drift_monitoring.c2st import c2st
from drift_monitoring.calibration import calibrate_threshold
from drift_monitoring.monitor import monitor_scores
from drift_monitoring.metrics import evaluate_monitoring

def main():
    rng = np.random.default_rng(7)
    # Synthetic data ONLY: software smoke test, not NIH/MIMIC evidence.
    ref = rng.normal(0, 1, (200, 8))
    shifted = rng.normal(0.5, 1, (200, 8))
    result = c2st(ref, shifted, repeats=5)
    print("Synthetic C2ST AUROC:", round(result.mean_auroc, 4))

    calibration = rng.normal(0.2, 0.03, 100)
    threshold = calibrate_threshold(calibration, quantile=0.95)
    scores = np.r_[rng.normal(0.2, 0.03, 30), rng.normal(0.45, 0.04, 30)]
    flags = np.r_[np.zeros(30, dtype=int), np.ones(30, dtype=int)]
    events = monitor_scores(scores, threshold)
    metrics = evaluate_monitoring(scores, flags, threshold, shift_onset=30)
    print("Synthetic threshold:", round(threshold.value, 4))
    print("Synthetic alarms:", sum(e.alarm for e in events))
    print("Synthetic monitoring metrics:", metrics)
    print("NOTE: synthetic smoke test only; not a project result.")

if __name__ == "__main__":
    main()
