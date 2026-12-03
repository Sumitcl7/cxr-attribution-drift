# CXR Drift Lab — Research Dashboard

A static React + Vite dashboard for the NIH ChestX-ray14 cross-architecture explainability-drift research project.

## Included
- Overview of cohort, models, and experiment status
- Swin Tiny and XCiT test classification metrics
- Main C2ST/MMD comparison across embedding, output-probability, and attribution spaces
- Disease-stratified C2ST AUC and Holm-adjusted MMD results (24 tests)
- Age/sex-only C2ST baseline and cohort audit
- Methodology, interpretation notes, and explicit MIMIC-CXR pending status

## Run locally

Requires Node.js 20+.

```powershell
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite (normally http://localhost:5173).

## Build for deployment

```powershell
npm run build
npm run preview
```

The deployable static site is written to `dist/`.

## Add the project's original figures

The dashboard currently draws its main comparison charts directly from the verified experiment metrics. To also display your three exported PNG figures as image panels in a future iteration, copy them into `public/figures/`:

- `figure_1_c2st_feature_space_comparison.png`
- `figure_2_disease_stratified_c2st.png`
- `figure_3_cohort_confounding_analysis.png`

The source PDFs can be retained alongside them for paper submission; the dashboard does not require them.

## Data provenance and caveats

`src/data.js` contains static snapshots of the values supplied from the completed NIH experiment outputs and consolidated results. The app does not execute models, access patient images, call an API, or update automatically when local experiment files change. If results are rerun, update `src/data.js` from the new verified CSV/JSON outputs.

Interpretation boundaries:
- AP–PA comparisons are cross-sectional view-associated shift, not temporal drift.
- C2ST AUC describes AP–PA separability, not disease prediction.
- MMD² values are not directly comparable across feature spaces.
- The Holm correction shown covers the 24 disease-stratified MMD tests.
- NIH report-derived labels are not definitive clinical diagnoses.
- MIMIC-CXR external validation is pending; no cross-dataset generalization claim is made.

## Suggested repository placement

Copy this `frontend/` directory into the root of `cxr-attribution-drift/`.
