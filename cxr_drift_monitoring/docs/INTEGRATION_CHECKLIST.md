# Integration checklist

- [ ] Export output scores for each model with patient ID, view position and split.
- [ ] Export embeddings with identical sample ordering and metadata.
- [ ] Export validated attribution maps; record method and target layer.
- [ ] Confirm patient-disjoint reference, calibration and shifted groups.
- [ ] Confirm disease-label matching for controlled AP/PA comparison.
- [ ] Define stream windows and shift onset before analysis.
- [ ] Define drift score for each representation space.
- [ ] Calibrate thresholds using calibration data only.
- [ ] Freeze thresholds before shifted test evaluation.
- [ ] Report detection delay in explicitly defined units.
- [ ] Report false-alarm rate on no-shift windows.
- [ ] Report shift-detection AUROC and uncertainty.
- [ ] Repeat across Swin, XCiT and VMamba.
- [ ] Freeze methodology before MIMIC-CXR external validation.
- [ ] Keep synthetic smoke-test outputs separate from research results.
