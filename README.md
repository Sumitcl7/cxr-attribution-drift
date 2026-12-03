# CXR Attribution Drift

Cross-architecture and cross-dataset explainability-drift detection for chest X-ray monitoring.

Research design is locked in [`PROJECT_MASTER_CONTEXT.md`](PROJECT_MASTER_CONTEXT.md). Do not change methodology without researcher approval.

This repository is at **Phase 0 (environment)**. There is no training, NIH audit, or drift detection yet.

## Development vs training machines

| Role | Use |
| --- | --- |
| Development (this repo on a laptop GPU) | Environment, metadata, pipelines, unit tests, small smoke tests |
| Training (AMD ROCm workstation) | Full NIH/MIMIC training and large extraction jobs |

The code must stay portable. Never hard-code drive letters, usernames, or CUDA-only assumptions.

## Python environment

Use **Python 3.11** and a **project virtual environment**. Do not install packages globally. On this development machine, the Windows `py` launcher may default to 3.14 and a bare `pip` command may belong to 3.14 — always use the venv interpreter.

Create the venv on the project drive (not `C:` if that disk is nearly full). Direct uv/pip caches and temp files off `C:` as well:

```powershell
$env:UV_CACHE_DIR = "<artifact-root>/uv-cache"
$env:PIP_CACHE_DIR = "<artifact-root>/pip-cache"
$env:TEMP = "<artifact-root>/tmp"
$env:TMP = "<artifact-root>/tmp"

uv venv --python 3.11 .venv
.\.venv\Scripts\Activate.ps1
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install pyyaml
```

If CUDA wheels change, use the current Windows CUDA index from [pytorch.org](https://pytorch.org/get-started/locally/) and record the installed versions.

Activate later with:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Paths

Datasets, checkpoints, and results live **outside** the git repo. Copy [`.env.example`](.env.example) to `.env` (gitignored) or set:

- `CXR_DATA_ROOT`
- `CXR_CHECKPOINT_ROOT`
- `CXR_ARTIFACT_ROOT`
- `CXR_EXPERIMENT_RESULTS_ROOT`
- `CXR_DEVICE` (`cpu`, `cuda`, or `hip`)

See [`configs/paths.example.yaml`](configs/paths.example.yaml). Do not commit a filled `configs/paths.yaml`.

## Verify environment

```powershell
.\.venv\Scripts\python.exe scripts\verify_environment.py
```

## What is not in this repo yet

NIH ChestX-ray14 images, MIMIC-CXR, trained weights, Grad-CAM++, C2ST/MMD, and full experiment orchestration. Those belong to later phases.
