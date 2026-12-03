from src.drift.experiment import run_experiment
from pathlib import Path

if __name__ == "__main__":
    run_experiment(Path("artifacts") / "synthetic_drift_demo")
