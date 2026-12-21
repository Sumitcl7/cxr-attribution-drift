# Reproducibility checklist

- [ ] Record Python and package versions.
- [ ] Record source-control commit hash.
- [ ] Record checkpoint file hashes.
- [ ] Record dataset version and cohort-generation script.
- [ ] Save patient-level split manifest.
- [ ] Verify patient IDs do not cross splits/streams.
- [ ] Save preprocessing configuration.
- [ ] Save model output and representation extraction metadata.
- [ ] Save attribution method, target layer and sanity-check outputs.
- [ ] Save C2ST/MMD configuration and random seeds.
- [ ] Save calibration scores and frozen threshold.
- [ ] Save ordered stream scores and shift labels.
- [ ] Save monitoring metrics and uncertainty estimates.
- [ ] Keep synthetic smoke tests separate from real dataset experiments.
- [ ] Freeze the NIH methodology before external MIMIC evaluation.
