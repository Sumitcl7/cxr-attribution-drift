# Implementation status and limitations

This supporting pack is intended to make the prototype easier to develop and audit.

## Prototype components
- C2ST utility, threshold calibration, stream alarm logic and basic monitoring metrics are in the companion prototype scaffold.
- This pack adds a configuration example, a manifest schema, a metadata validator, unit tests and experiment/reproducibility templates.

## Not established by these files
- Successful execution against the user's NIH dataset.
- Correct loading of the user's three checkpoints.
- Valid architecture-specific attribution maps.
- A scientifically valid AP/PA matched cohort.
- A completed sequential shift-monitoring experiment.
- Measured real-data detection delay or false-alarm rate.
- MIMIC-CXR external validation.

## Reporting rule
Only report results generated from the real, documented cohort and saved experiment artifacts. Mark planned or unrun components as pending. Record actual failures with their real logs and timestamps.
