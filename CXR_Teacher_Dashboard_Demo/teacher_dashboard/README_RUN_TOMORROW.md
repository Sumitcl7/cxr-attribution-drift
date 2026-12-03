# CXR Attribution Drift Monitor — Teacher Demo

## What this dashboard does
This is a local Streamlit dashboard for presenting the **saved NIH ChestX-ray14 research results**:
- Classification metrics for Swin Tiny, XCiT Small and VMamba V2 Tiny (V3 run)
- AP-versus-PA C2ST and MMD comparisons in output, embedding and Grad-CAM++ attribution spaces
- Disease-stratified test-only Holm correction
- VMamba Grad-CAM++ deletion/insertion perturbation summary
- Cohort counts and limitations

**Important:** It is a results dashboard, not a live inference application. It does not load model checkpoints, accept a new X-ray for prediction, or run new C2ST/MMD experiments. Explain this honestly to your teacher.

## Recommended environment
Use the existing project virtual environment if it is Python 3.11:
`E:\AI-Research\cxr-attribution-drift\.venv`

If that environment is unavailable, create a separate dashboard environment with Python 3.11. Do not change or reinstall the research project's PyTorch packages just to run this dashboard.

## Windows PowerShell — run tomorrow

1. Extract this ZIP to:
   `E:\AI-Research\cxr-attribution-drift\teacher_dashboard`

2. Open PowerShell and run:

```powershell
cd E:\AI-Research\cxr-attribution-drift\teacher_dashboard

# Check the existing project Python
& "E:\AI-Research\cxr-attribution-drift\.venv\Scripts\python.exe" --version

# Install only dashboard dependencies in that environment
& "E:\AI-Research\cxr-attribution-drift\.venv\Scripts\python.exe" -m pip install -r requirements.txt

# Launch the dashboard
& "E:\AI-Research\cxr-attribution-drift\.venv\Scripts\python.exe" -m streamlit run app.py
```

3. Streamlit normally opens a browser tab automatically. If it does not, open:
   `http://localhost:8501`

4. To stop the dashboard, return to PowerShell and press `Ctrl+C`.

## Suggested 8–10 minute demonstration

1. **Overview (1 min):** Explain NIH dataset, AP/PA question and three architectures.
2. **Classification (1 min):** Show AUROC/AUPRC table. Say Swin has the highest saved AUROC/AUPRC in these runs; do not claim a controlled architecture-only win because initialization histories differ.
3. **Distribution separability (2 min):** Select output, embedding and attribution. Highlight consistently high embedding C2ST. Clarify C2ST is AP/PA separability, not disease accuracy.
4. **MMD (1 min):** Explain significance and why raw MMD² is not directly comparable across spaces.
5. **Disease-stratified tests (1 min):** Show test-only 14-test Holm family and explain α=0.05.
6. **Attribution perturbation (1–2 min):** Show deletion/insertion. Lower deletion and higher insertion AUC for saliency ranking than random.
7. **Limitations (1 min):** Explain cross-sectional AP/PA shift, no external validation yet, and missing VMamba validation drift artifacts.

## Troubleshooting

- If `No module named streamlit`: rerun the pip install command using the same Python executable.
- If PowerShell says the venv Python path does not exist: run `py -0p` to list installed Python versions, then create a separate Python 3.11 environment:
  `py -3.11 -m venv .dashboard-venv`
  `.\.dashboard-venv\Scripts\python.exe -m pip install -r requirements.txt`
  `.\.dashboard-venv\Scripts\python.exe -m streamlit run app.py`
- If port 8501 is busy:
  `python -m streamlit run app.py --server.port 8502`
  then open `http://localhost:8502`.
- Keep the laptop connected to power. Close unrelated heavy applications.

## Research integrity notes
- Results are frozen from saved NIH experiment artifacts; the dashboard does not recompute them.
- PadChest and MIMIC-CXR external validation are future work.
- VMamba validation drift artifacts were not present on the current machine.
- VMamba AUROC/AUPRC show a small discrepancy when recomputed from exported probability metadata; report the saved metrics and disclose the discrepancy.
- Resolve VMamba initialization provenance before making claims about a fair architecture comparison.
