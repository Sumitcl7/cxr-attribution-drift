# PROJECT MASTER CONTEXT
# CXR Attribution Drift Research Project

Version: 1.0
Status: LOCKED RESEARCH DESIGN
Primary Coding Agent: Cursor Agent
Coding/Implementation Model: Grok 4.6
Human Researcher: Sumit Kumar

---

# 0. CRITICAL OPERATING RULE

This document is the SOURCE OF TRUTH for the project.

Cursor Agent / Grok 4.6 is the implementation and engineering assistant.

It must NOT independently change, simplify, reinterpret, or replace the research methodology.

If an implementation decision conflicts with anything marked:

- LOCKED
- MUST
- PRIMARY
- REQUIRED

then STOP and report the conflict to the human researcher.

Do NOT silently modify the research design.

The coding agent may suggest alternatives, but alternatives must be clearly labeled as suggestions and must NOT be implemented without approval.

---

# 1. PROJECT IDENTITY

Working title:

Cross-Architecture and Cross-Dataset Explainability-Drift Detection for Chest X-ray Monitoring: Comparing Output-, Embedding-, and Attribution-Space Shift Signals on NIH ChestX-ray14 and MIMIC-CXR

Short name:

CXR Attribution Drift

Repository:

cxr-attribution-drift

Primary goal:

Investigate whether changes in model attribution maps can provide a useful signal of distribution shift in chest X-ray AI systems.

The project compares three representation spaces:

1. Output space
2. Embedding space
3. Attribution space

The same statistical drift-detection machinery is applied to each representation space.

The central experimental question is:

"Can changes in model attribution maps provide an early and reliable signal of distribution shift, does this signal generalize across different model architectures, and does it remain useful on an independent clinical corpus?"

---

# 2. RESEARCH STORY

Medical imaging models can experience distribution shift after deployment.

Examples:

- different X-ray machines
- different hospitals
- different patient populations
- different acquisition protocols
- different clinical workflows
- changes in disease prevalence
- changes in image characteristics

A model can therefore experience a change in its input distribution even if its architecture and weights remain unchanged.

Traditional monitoring can examine:

- model outputs
- confidence distributions
- internal embeddings

This project asks whether the MODEL'S EXPLANATION / ATTRIBUTION BEHAVIOR can also be monitored.

Core idea:

IMAGE
  ↓
MODEL
  ↓
PREDICTION

and simultaneously:

IMAGE
  ↓
MODEL
  ↓
ATTRIBUTION MAP
  ↓
ATTRIBUTION REPRESENTATION
  ↓
DRIFT DETECTION

The hypothesis is NOT that attribution drift must always outperform output or embedding drift.

A worse result is scientifically valid.

---

# 3. TERMINOLOGY

Use these terms carefully.

Umbrella concept:

Explainability Drift

Precise quantitative signal:

Attribution Drift

Primary attribution method:

Grad-CAM++

Secondary attribution methods, if feasible:

- HiResCAM
- LayerCAM

IMPORTANT:

Grad-CAM++ is gradient-based attribution.

It is NOT transformer attention weights.

Do not describe Grad-CAM++ as "attention visualization."

---

# 4. LOCKED RESEARCH DESIGN

The project has three major factors.

## Factor A — Architecture

Primary classification architectures:

1. Swin Transformer
2. XCiT
3. VMamba

Secondary/reference model:

4. Detectron2 on the annotated NIH bounding-box subset

Detectron2 is NOT an apples-to-apples competitor to the three classification architectures.

It is a secondary/reference experiment.

---

## Factor B — Representation Space

For every applicable classification architecture:

1. Output space
2. Embedding space
3. Attribution space

The same drift detector should be applied to all three.

Conceptually:

                  SAME DRIFT DETECTOR
                         |
        ---------------------------------------
        |                  |                  |
   OUTPUT SPACE       EMBEDDING SPACE   ATTRIBUTION SPACE
        |                  |                  |
      C2ST               C2ST               C2ST
      MMD                MMD                MMD

The purpose is to isolate:

"Does the representation space itself affect the ability to detect shift?"

Important phrase:

"SAME DETECTOR. DIFFERENT REPRESENTATION SPACE."

---

# 5. DATASETS

## PRIMARY DATASET

NIH ChestX-ray14

Approximate scale:

- ~112,120 frontal chest X-rays
- ~30,805 patients
- 14 disease labels

Important metadata:

View Position includes:

- PA
- AP

NIH also contains an annotated bounding-box subset covering eight diseases.

NIH is the PRIMARY controlled experimental corpus.

---

## EXTERNAL VALIDATION DATASET

MIMIC-CXR / MIMIC-CXR-JPG

Approximate scale:

- ~377,110 images
- ~227k studies/reports depending on version/resource

MIMIC is used as an INDEPENDENT EXTERNAL VALIDATION CORPUS.

Do NOT casually mix NIH and MIMIC during methodological development.

The methodology and threshold-calibration procedure should be developed/frozen using NIH before external validation.

---

# 6. WHY NIH IS PRIMARY

Do NOT say:

"NIH is better than MIMIC."

Instead say:

"NIH is better suited to the primary controlled experiment, while MIMIC is better suited to independent external validation."

Reasoning:

NIH provides:

- large openly accessible cohort
- patient-level metadata
- disease labels
- AP/PA view information
- bounding-box annotations

This allows:

1. controlled AP/PA shift construction
2. patient-level split design
3. confounding analysis
4. attribution localization validation
5. reproducible methodological development

MIMIC is reserved for external validation so that it remains independent from the main methodological tuning process.

This strengthens the external-validation experiment.

IMPORTANT:

MIMIC being larger does NOT automatically mean it should be primary.

Dataset size is not the only criterion.

---

# 7. PRIMARY SHIFT EXPERIMENT

Primary controlled shift:

NIH AP vs PA View Position.

AP/PA is not assumed to be a pure covariate-only shift.

It can correlate with:

- age
- sex
- disease prevalence
- clinical severity
- patient composition

Therefore two forms of the experiment are required.

## A. CONTROLLED / MATCHED EXPERIMENT

Use matching or stratification to reduce population/label confounding.

Purpose:

Estimate the effect of acquisition/view-position shift more cleanly.

## B. NATURAL / UNMATCHED EXPERIMENT

Use realistic AP/PA distributions without aggressive matching.

Purpose:

Represent a more realistic deployment scenario containing naturally occurring population differences.

Do not call AP/PA a perfectly isolated causal intervention.

---

# 8. POPULATION SHIFT

Secondary experiment:

Age / sex subgroup holdout.

This is NOT the primary headline experiment.

It exists to examine whether attribution drift also responds to population-related distribution changes.

---

# 9. SYNTHETIC SHIFTS

Optional secondary experiments:

- contrast changes
- noise changes
- other controlled image perturbations

These must remain secondary.

Do not let synthetic shifts replace the primary AP/PA experiment.

---

# 10. DATA LEAKAGE RULES

THIS IS CRITICAL.

Patient-level separation is mandatory.

The same patient MUST NOT appear in:

- reference stream
- calibration stream
- shifted stream
- test stream

unless explicitly justified by a future approved design.

Patient leakage can invalidate the experiment.

Any code that creates reference/shifted groups by individual image rows must be carefully audited.

Group assignment must respect patient identity.

Before proceeding to expensive model training:

RUN A REAL NIH METADATA AUDIT.

Verify:

- patient counts
- image counts
- label distributions
- AP/PA counts
- age distribution
- sex distribution
- patient overlap
- exact matching feasibility
- missing values
- duplicated studies/images
- label-set distribution

Do NOT assume synthetic-data correctness means real-data correctness.

---

# 11. ORDERED MONITORING STREAM

The experiment follows:

REFERENCE PERIOD
        ↓
CALIBRATION PERIOD
        ↓
THRESHOLD FROZEN
        ↓
KNOWN SHIFT ONSET
        ↓
SHIFTED PERIOD
        ↓
DRIFT SCORE
        ↓
THRESHOLD CROSSING
        ↓
ALERT
        ↓
DETECTION DELAY

The threshold must be calibrated using a held-out calibration stream.

The threshold is then FROZEN before evaluating the shifted test period.

Do NOT tune the threshold on the shifted test period.

---

# 12. DETECTION METRICS

PRIMARY METRICS:

1. Detection delay
2. False-alarm rate
3. Shift-detection AUROC

SECONDARY METRICS:

- classification AUROC
- classification F1
- mAP for Detectron2
- parameter count
- FLOPs
- inference time
- attribution localization metrics

Do NOT create a single "best model score."

Do NOT rank architectures as winners unless the research design is later explicitly changed.

The goal is comparative scientific analysis.

---

# 13. DRIFT DETECTION

Candidate statistical detectors:

1. C2ST
2. MMD

C2ST:

Classifier Two-Sample Test.

Concept:

Train a classifier to distinguish:

REFERENCE
vs
SHIFTED

If the classifier can reliably distinguish them, the distributions differ.

MMD:

Maximum Mean Discrepancy.

Concept:

Compare distributions using distances between samples in a kernel-induced space.

Both methods should operate on:

- outputs
- embeddings
- attribution vectors

This creates a controlled comparison.

---

# 14. ATTRIBUTION PIPELINE

For each image:

IMAGE
 ↓
MODEL
 ↓
TARGET PREDICTION
 ↓
TARGET FEATURE LAYER
 ↓
GRADIENTS
 ↓
GRAD-CAM++
 ↓
ATTRIBUTION MAP
 ↓
NORMALIZATION / STANDARDIZATION
 ↓
VECTOR REPRESENTATION
 ↓
C2ST / MMD

The exact attribution target layer must be architecture-specific.

Do NOT assume the same layer name exists across models.

---

# 15. ARCHITECTURE-SPECIFIC ATTRIBUTION

## SWIN

Target:

late-stage spatial feature representation.

Need to validate exact tensor shape and layer.

If output is token-based:

reshape tokens to a spatial grid where mathematically appropriate.

---

## XCIT

XCiT uses patch-token representations.

The target must be mapped back to a valid spatial arrangement before using Grad-CAM++.

Do NOT blindly copy the Swin implementation.

---

## VMAMBA

VMamba uses:

- Visual State-Space blocks
- 2D Selective Scan (SS2D)

The attribution target should use an appropriate late-stage spatial/VSS representation.

Do NOT assume Transformer attention hooks are applicable.

---

# 16. VMAMBA RATIONALE

VMamba is included for architectural diversity.

Swin:

Hierarchical Vision Transformer using shifted-window attention.

XCiT:

Transformer with Cross-Covariance Attention.

VMamba:

Visual State-Space architecture based on selective state-space modeling and 2D Selective Scan.

Therefore:

Swin
→ conventional hierarchical Transformer baseline

XCiT
→ alternative attention formulation

VMamba
→ fundamentally different state-space vision architecture

The purpose is NOT:

"Find which architecture is best."

The purpose is:

"Test whether attribution-drift behavior generalizes across architectures."

If attribution drift behaves similarly:

→ stronger evidence of architectural generality.

If behavior differs:

→ architecture dependence becomes an important result.

---

# 17. MAMBA VS VMAMBA

Original Mamba was designed primarily for sequence modeling.

VMamba adapts the state-space idea specifically to visual data.

Therefore VMamba is the appropriate state-space architecture for this experiment.

Do not replace VMamba with original Mamba without explicit approval.

---

# 18. AMD / ROCm REQUIREMENT

The main development machine is an HP Pavilion with:

- Ryzen 5 5600H
- approximately 8 GB RAM
- GTX 1650

It is primarily a development/testing machine.

The training machine is a separate AMD system with:

- Ryzen 7 7700X
- Radeon RX 9070
- 16 GB VRAM
- ROCm

Therefore:

DO NOT assume CUDA-only execution.

The codebase must remain portable.

VMamba compatibility with AMD/ROCm is a HIGH-PRIORITY technical risk.

If the preferred VMamba implementation does not work correctly under ROCm:

1. identify the exact incompatibility
2. document it
3. investigate a pure-PyTorch/ROCm-compatible implementation
4. verify architectural fidelity
5. run a smoke test
6. report before making methodological changes

DO NOT silently substitute another architecture and call it VMamba.

---

# 19. TWO-MACHINE WORKFLOW

## DEVELOPMENT MACHINE

HP Pavilion:

Use for:

- repository development
- metadata analysis
- NIH CSV audit
- data pipeline
- patient-level split verification
- matching diagnostics
- synthetic experiments
- unit tests
- configuration
- documentation
- CPU/small-GPU smoke tests
- experiment orchestration
- result analysis

Avoid:

- full-scale training
- huge attribution extraction
- massive embedding generation
- full MIMIC processing

---

## TRAINING MACHINE

Friend's RX 9070 system:

Use for:

- model training
- full NIH inference
- attribution extraction
- embedding extraction
- large C2ST/MMD experiments
- large-scale experiments
- MIMIC experiments

---

# 20. PORTABILITY RULE

The project MUST run on both machines.

Never hard-code:

- C:\Users\...
- E:\...
- usernames
- absolute dataset paths
- GPU-specific assumptions

Use:

- config files
- environment variables
- command-line arguments
- relative paths

---

# 21. DIRECTORY STRUCTURE

Recommended:

cxr-attribution-drift/
│
├── PROJECT_MASTER_CONTEXT.md
├── README.md
├── requirements.txt
├── pyproject.toml
│
├── configs/
│
├── src/
│   ├── data/
│   ├── models/
│   ├── attribution/
│   ├── drift/
│   ├── evaluation/
│   └── utils/
│
├── scripts/
│
├── experiments/
│
├── tests/
│
├── docs/
│
├── notebooks/
│
└── .gitignore

Large datasets/checkpoints/results should NOT be committed to Git.

---

# 22. DATA DIRECTORY

Data should live OUTSIDE the Git repository when possible.

Example:

E:\AI-Research\
│
├── datasets\
│
├── checkpoints\
│
├── artifacts\
│
├── experiment-results\
│
└── cxr-attribution-drift\

The repository should contain code/configuration/documentation.

---

# 23. CURRENT HARDWARE STORAGE CONSTRAINT

The HP development machine has limited C: drive space.

Do not store large datasets/checkpoints on C:.

Use E: for project workspace where possible.

Before downloading large datasets:

check available disk space.

Never start a large download blindly.

---

# 24. PYTHON ENVIRONMENT

The development machine has multiple Python installations.

Do NOT install project dependencies globally.

Create a project-specific virtual environment.

Verify:

python version
pip version
torch version
torchvision version
timm version
CUDA/ROCm availability where relevant

Do not assume the environment is correct simply because Python runs.

---

# 25. CURRENT DEVELOPMENT STATUS

The project is being restarted from scratch.

Previous prototype implementations should NOT be treated as authoritative.

The current GitHub repository is:

cxr-attribution-drift

The repo should be developed cleanly from the locked design.

Do not copy large amounts of unverified prototype code.

Build incrementally.

---

# 26. DEVELOPMENT PHILOSOPHY

Never implement the entire project in one pass.

Use staged development.

Every expensive operation must have a smoke test.

Preferred pattern:

1. implement
2. unit test
3. synthetic test
4. small real-data test
5. inspect outputs
6. document
7. commit
8. move to next stage

---

# 27. STAGED PIPELINE

## PHASE 0 — ENVIRONMENT

Tasks:

- verify Python
- create virtual environment
- install minimal dependencies
- verify PyTorch
- verify GPU environment
- verify Git
- verify project paths

No model training.

---

## PHASE 1 — NIH METADATA AUDIT

Before expensive model work.

Load:

Data_Entry_2017.csv

Audit:

- rows
- unique patients
- unique images
- labels
- AP/PA
- age
- sex
- missing values
- duplicates
- patient overlap
- disease distributions

Produce:

audit report

Do not train anything yet.

---

## PHASE 2 — SHIFT CONSTRUCTION

Implement:

- patient-level split
- controlled matched AP/PA shift
- natural unmatched AP/PA shift
- secondary population shift
- optional synthetic shifts

Implement validation checks.

Critical assertion:

NO PATIENT OVERLAP.

---

## PHASE 3 — DATA STREAMS

Implement:

reference stream
calibration stream
shifted stream

Add:

known shift onset

Ensure:

reference/calibration/test separation is patient-exclusive.

---

## PHASE 4 — MODEL FEASIBILITY

Test:

- Swin
- XCiT
- VMamba

Only small smoke tests initially.

Verify:

- forward pass
- tensor shapes
- output dimensions
- device compatibility
- checkpoint save/load

Do not start full training until all architectures have been technically validated.

---

## PHASE 5 — TRAINING

Train models using the agreed NIH training protocol.

Keep:

- seeds
- configs
- checkpoints
- logs
- metrics

reproducible.

---

## PHASE 6 — REPRESENTATION EXTRACTION

For each model extract:

1. outputs
2. embeddings
3. attribution maps

Store metadata linking every representation to:

- image ID
- patient ID
- model
- split
- scenario
- prediction
- timestamp/run ID

---

## PHASE 7 — GRAD-CAM++

Implement architecture-specific Grad-CAM++.

Validate:

- tensor shapes
- gradient flow
- spatial dimensions
- attribution map values
- normalization
- reproducibility

Run qualitative visual checks.

---

## PHASE 8 — ATTRIBUTION VALIDATION

Use NIH bounding-box subset.

Metrics may include:

- energy-in-mask
- pointing game
- localization IoU

Important:

This validates attribution localization.

It does NOT prove that attribution drift is a better drift detector.

Keep those claims separate.

---

## PHASE 9 — DRIFT DETECTION

Implement:

C2ST

MMD

Apply to:

- output vectors
- embedding vectors
- attribution vectors

Same statistical framework.

---

## PHASE 10 — THRESHOLD CALIBRATION

Use held-out calibration data.

Possible starting rule:

95th percentile of reference/calibration drift scores.

But the exact rule must be finalized and documented.

Freeze threshold.

Do not tune on shifted test data.

---

## PHASE 11 — TEMPORAL MONITORING

Generate:

drift score over time

Detect:

first valid threshold crossing

Calculate:

detection delay

false-alarm rate

---

## PHASE 12 — NIH EXPERIMENTS

Run complete matrix:

Swin × Output
Swin × Embedding
Swin × Attribution

XCiT × Output
XCiT × Embedding
XCiT × Attribution

VMamba × Output
VMamba × Embedding
VMamba × Attribution

For each:

C2ST
MMD

Primary evaluation:

- detection delay
- false alarms
- detection AUROC

---

# 28. MIMIC EXTERNAL VALIDATION

MIMIC is NOT the place to tune the methodology.

First:

freeze NIH methodology.

Then:

obtain/verify MIMIC access.

Audit:

- exact version
- metadata
- view information
- labels
- patient identifiers
- image availability
- split requirements

Then reproduce the frozen monitoring pipeline.

If the NIH AP/PA experiment is not defensible on the exact MIMIC version:

DO NOT force AP/PA.

Select another defensible external shift condition and document why.

---

# 29. RESEARCH INTEGRITY

The project must not be engineered to produce a desired result.

Allowed outcomes:

Attribution drift may perform:

- better
- similarly
- worse
- differently by architecture
- differently by dataset

All are valid.

Never modify the methodology just because results are disappointing.

---

# 30. NO THIRD-PARTY AI APIs

The project must NOT rely on:

- OpenAI API
- Claude API
- Gemini API
- external LLM APIs
- third-party hosted AI inference APIs

Models must be locally trained/run as required by the project.

Cursor Agent / Grok 4.6 is a DEVELOPMENT TOOL.

It is NOT part of the scientific model pipeline.

Do not include Cursor/Grok as an experimental AI component.

---

# 31. PROFESSOR'S PAPER CONNECTION

Professor's paper:

SU-FTD2:
"Transformer-Driven Brain Tumor Imaging Framework Using Explainable AI for Consumer Applications"

The paper uses explainability for understanding/interpretation of medical imaging predictions.

Our project takes a different direction:

Professor's work:

MODEL
→ EXPLANATION
→ INTERPRETATION

Our work:

MODEL
→ EXPLANATION
→ EXPLANATION CHANGE
→ DISTRIBUTION-SHIFT SIGNAL

Safe explanation:

"Your SU-FTD2 work establishes the importance of XAI for understanding clinically meaningful regions in medical imaging. My project takes this in a monitoring direction: instead of using explanations only for post-hoc interpretation, I investigate whether changes in those explanations can themselves act as a distribution-shift signal."

Do NOT claim the project is a reproduction of SU-FTD2.

Do NOT claim it is directly derived from the professor's paper.

---

# 32. WHY THREE ARCHITECTURES

Use this professor-facing explanation:

"I selected Swin, XCiT and VMamba for architectural diversity rather than because I expect one model to win. Swin gives me a strong hierarchical Transformer baseline, XCiT gives me a different attention formulation, and VMamba gives me a state-space vision architecture that does not rely on conventional self-attention. This is important because my research question is whether attribution drift can act as a distribution-shift signal across architectures. If the signal works only for Swin, that tells me it is architecture-dependent; if it persists across Swin, XCiT and VMamba, that provides stronger evidence of generality."

---

# 33. WHY VMAMBA

Professor-facing explanation:

"I chose VMamba because it represents a fundamentally different architectural family from the Transformer models in my study. VMamba adapts Mamba's selective state-space modeling to vision through Visual State-Space blocks and 2D Selective Scan. Since my research question is whether attribution drift generalizes across architectures, including a state-space vision architecture lets me test whether the monitoring signal is architecture-dependent rather than only comparing different Transformer variants."

---

# 34. IMPORTANT CLAIMS TO AVOID

Never claim without evidence:

- "This is the first study..."
- "Nobody has done this..."
- "VMamba is better..."
- "Attribution drift is superior..."
- "Grad-CAM++ detects distribution shift..."
- "AP/PA is a pure causal shift..."
- "MIMIC is better than NIH..."
- "Our model is clinically ready..."
- "This will work in hospitals..."

Use:

"we investigate"

"we evaluate"

"we compare"

"we test"

"the results indicate"

"within this experimental setting"

---

# 35. LITERATURE EVIDENCE

Important foundational references:

VMamba:
Liu et al., "VMamba: Visual State Space Model", NeurIPS 2024.

Mamba:
Gu & Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces", 2023.

Swin:
Liu et al., "Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows", ICCV 2021.

XCiT:
El-Nouby et al., "XCiT: Cross-Covariance Image Transformers", 2021.

MambaOut:
"Do We Really Need Mamba for Vision?", 2024.

Use primary papers whenever possible.

Do not invent citations.

Do not fabricate results.

---

# 36. CODING AGENT BEHAVIOR

Cursor Agent / Grok 4.6 must:

1. Read PROJECT_MASTER_CONTEXT.md before major implementation.
2. Treat locked decisions as constraints.
3. Explain assumptions.
4. Prefer small incremental changes.
5. Run tests after changes.
6. Report failures honestly.
7. Never fabricate successful execution.
8. Never silently replace architectures.
9. Never silently alter datasets.
10. Never silently change statistical methodology.
11. Never introduce patient leakage.
12. Never hard-code machine-specific paths.
13. Never commit large datasets/checkpoints.
14. Never claim a research result without running the experiment.
15. Stop when a methodology conflict appears.

---

# 37. RESEARCHER VS CODING AGENT RESPONSIBILITIES

Human researcher decides:

- research question
- hypotheses
- dataset roles
- experimental design
- methodology changes
- scientific interpretation
- final claims

Coding agent handles:

- implementation
- testing
- debugging
- environment setup
- data processing
- experiment orchestration
- logging
- reproducibility
- documentation

The coding agent may recommend alternatives.

The human researcher approves methodology changes.

---

# 38. WHEN THE AGENT IS UNCERTAIN

Use this format:

UNCERTAINTY:
<what is unclear>

CURRENT LOCKED DESIGN:
<what the project currently says>

TECHNICAL ISSUE:
<why implementation is difficult>

OPTIONS:
A. ...
B. ...

RECOMMENDATION:
<engineering recommendation>

RESEARCH IMPACT:
<possible effect on experiment>

STATUS:
WAITING FOR HUMAN APPROVAL

Do NOT silently choose an option if it changes the research methodology.

---

# 39. EXPERIMENT REPRODUCIBILITY

Every experiment should record:

- random seed
- dataset version
- dataset split
- model architecture
- model configuration
- checkpoint
- preprocessing
- attribution method
- target layer
- detector
- threshold rule
- calibration set
- evaluation set
- software versions
- hardware
- timestamp/run ID

Results should be reproducible.

---

# 40. GIT WORKFLOW

Use small meaningful commits.

Example:

feat: add NIH metadata audit

fix: enforce patient-level scenario separation

feat: add AP PA matching diagnostics

feat: add Swin smoke test

feat: add Grad-CAM++ extraction

feat: add C2ST detector

Do not make giant commits containing unrelated work.

Before committing:

- run tests
- inspect git diff
- confirm no dataset/checkpoint files are included

---

# 41. FIRST IMPLEMENTATION PRIORITY

DO NOT start by implementing:

- full training
- Grad-CAM++
- MMD
- C2ST
- MIMIC
- full dashboard

First establish the data foundation.

FIRST REAL TASK:

NIH metadata audit.

Required sequence:

1. Environment setup
2. Download/access NIH metadata
3. Load Data_Entry_2017.csv
4. Inspect schema
5. Audit patient/image counts
6. Audit AP/PA
7. Audit labels
8. Audit age/sex
9. Audit missing values
10. Audit duplicates
11. Design patient-level splits
12. Test shift construction
13. Verify NO PATIENT OVERLAP

Only after this is correct should expensive model development begin.

---

# 42. CURRENT PROJECT STATUS

Research design:

LOCKED

GitHub repository:

CREATED

Repository location:

E:\AI-Research\cxr-attribution-drift

Cursor:

INSTALLED

Cursor Agent:

PRIMARY IMPLEMENTATION AGENT

Agent model:

Grok 4.6

NIH dataset:

NOT YET FULLY DOWNLOADED/AUDITED

MIMIC:

ACCESS PROCESS NOT YET STARTED

Full models:

NOT TRAINED

Drift detector:

NOT IMPLEMENTED

Grad-CAM++:

NOT IMPLEMENTED

Full experiment:

NOT STARTED

Therefore:

BUILD FROM THE FOUNDATION.

Do not pretend that later stages already exist.

---

# 43. IMMEDIATE NEXT STEP

The next engineering objective is:

PHASE 0 — ENVIRONMENT VERIFICATION

Then:

PHASE 1 — REAL NIH METADATA AUDIT

The agent should NOT proceed directly to full model training.

---

# 44. FINAL PRINCIPLE

The goal is not to build a complicated-looking AI system.

The goal is to perform a controlled, reproducible scientific experiment.

The core experimental comparison is:

OUTPUT DRIFT
vs
EMBEDDING DRIFT
vs
ATTRIBUTION DRIFT

across:

SWIN
XCIT
VMAMBA

on:

NIH
→
MIMIC EXTERNAL VALIDATION

with:

PATIENT-LEVEL LEAKAGE CONTROL
+
FROZEN THRESHOLDS
+
KNOWN SHIFT ONSET
+
TEMPORAL DETECTION
+
REPRODUCIBLE EXPERIMENTS

The project must remain scientifically defensible even if the hypothesis is not supported.

END OF PROJECT MASTER CONTEXT