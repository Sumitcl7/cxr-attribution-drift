
import os
import sys
import gc
import threading
from pathlib import Path
from types import SimpleNamespace
from io import BytesIO

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from backend.explainability import (
    generate_explanation,
    deletion_test,
    stability_test,
    weight_randomization_test,
)

from backend.feature_extraction import extract_model_features
from backend.monitoring_engine import monitoring_engine


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CHECKPOINTS = {
    "Swin": ROOT / "checkpoints" / "swin_best.pt",
    "XCiT": ROOT / "checkpoints" / "xcit_best.pt",
    "VMamba": Path(
        r"E:\AI-Research\experiment-results\vmamba_external_handoff"
        r"\artifacts\vmamba_nih_v3\best_model.pth"
    ),
}

RESULTS = ROOT / "experiment-results" / "padchest_external_evaluation"
FINAL = RESULTS / "final_validation"

MAX_UPLOAD_SIZE = 20 * 1024 * 1024

MODEL_NAMES = ("Swin", "XCiT", "VMamba")

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="CXR Drift Lab API",
    version="1.1.0",
    description=(
        "Research API for NIH-trained chest X-ray models, "
        "explainability diagnostics, and PadChest evaluation."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# MODEL CACHE AND LOCKS
# ============================================================

# Models remain cached on CPU.
# Only one model is moved to GPU at a time.

MODELS = {}

MODEL_LOCK = threading.Lock()
INFERENCE_LOCK = threading.Lock()


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(name):
    """
    Load a trained model and cache it on CPU.

    Swin and XCiT use the project's research_models builder.
    VMamba uses its compatible external implementation.
    """

    if name in MODELS:
        return MODELS[name]

    if name not in CHECKPOINTS:
        raise ValueError(f"Unknown model: {name}")

    checkpoint_path = CHECKPOINTS[name]

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"{name} checkpoint not found: {checkpoint_path}"
        )

    if name in ("Swin", "XCiT"):

        from src.models.research_models import build_research_model

        architecture = name.lower()

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        model = build_research_model(
            architecture,
            pretrained=False,
        )

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        del checkpoint

    else:

        vmroot = ROOT / "external" / "VMamba" / "classification"

        if not vmroot.exists():
            raise FileNotFoundError(
                f"VMamba source not found: {vmroot}"
            )

        vmroot_str = str(vmroot)

        if vmroot_str not in sys.path:
            sys.path.insert(0, vmroot_str)

        previous_cwd = Path.cwd()

        try:
            os.chdir(vmroot)

            from config import get_config
            from models import build_model

            args = SimpleNamespace(
                cfg="configs/vssm/vmambav2v_tiny_224.yaml",
                opts=["MODEL.NUM_CLASSES", "1"],
                batch_size=1,
                data_path="",
                zip=False,
                cache_mode="no",
                pretrained="",
                resume="",
                accumulation_steps=2,
                use_checkpoint=False,
                disable_amp=False,
                output="artifacts/vmamba_nih_v3",
                tag="nih_vmamba",
                eval=False,
                throughput=False,
                traincost=False,
                enable_amp=False,
                fused_layernorm=False,
                optim=None,
            )

            cfg = get_config(args)
            model = build_model(cfg)

        finally:
            os.chdir(previous_cwd)

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        model.load_state_dict(
            checkpoint["model"],
            strict=True,
        )

        del checkpoint

    model.eval()

    MODELS[name] = model

    return model


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(content):
    """
    Convert uploaded image into the model input tensor.
    """

    try:
        image = Image.open(
            BytesIO(content)
        ).convert("L")

        tensor = TRANSFORM(image).unsqueeze(0)

        return image, tensor

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read image: {exc}",
        )


def validate_upload(file):
    """
    Validate uploaded image MIME type.
    """

    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/webp",
        "image/bmp",
    }

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Upload a JPEG, PNG, WEBP or BMP chest X-ray.",
        )


async def read_upload(file):
    """
    Read upload and enforce maximum file size.
    """

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image must be smaller than 20 MB.",
        )

    return content


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/api/health")
def health():

    return {
        "status": "ok",
        "device": DEVICE,
        "cuda_available": torch.cuda.is_available(),
        "models": list(CHECKPOINTS.keys()),
        "checkpoints_exist": {
            name: path.exists()
            for name, path in CHECKPOINTS.items()
        },
        "vmamba_source_exists": (
            ROOT / "external" / "VMamba" / "classification"
        ).exists(),
    }

# ============================================================
# MONITORING SESSION MANAGEMENT
# ============================================================

@app.post("/api/monitoring/start")
def start_monitoring():

    try:
        return monitoring_engine.start_session()

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not start monitoring session: {exc}",
        )


@app.post("/api/monitoring/{session_id}/end")
def end_monitoring(session_id: str):

    try:
        return monitoring_engine.end_session(session_id)

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not end monitoring session: {exc}",
        )
# ============================================================
# LIVE INFERENCE
# ============================================================


@app.post("/api/infer")
async def infer(
    file: UploadFile = File(...),
    monitoring_session_id: str | None = None,
):

    validate_upload(file)

    content = await read_upload(file)

    _, tensor = preprocess_image(content)

    predictions = {}

    # Retain extracted features for the monitoring integration.
    # These are not exposed as raw arrays in the API response.
    feature_batches = {}

    # Prevent simultaneous requests from competing for GPU memory.
    with INFERENCE_LOCK:

        for name in MODEL_NAMES:

            model = None
            input_tensor = None
            features = None

            try:

                with MODEL_LOCK:
                    model = load_model(name)

                model = model.to(DEVICE).eval()

                input_tensor = tensor.to(DEVICE)

                # One forward pass extracts logits, probabilities
                # and the research-aligned embedding.
                features = extract_model_features(
                    model,
                    name,
                    input_tensor,
                )

                score = float(
                    features["probabilities"][0, 0]
                )

                feature_batches[name] = features

                predictions[name] = {
                    "score": round(score, 6),
                    "percentage": round(score * 100, 2),
                    "predicted_class": (
                        "Positive class"
                        if score >= 0.5
                        else "Negative class"
                    ),
                    "threshold": 0.5,
                    "status": "success",
                }

            except Exception as exc:

                predictions[name] = {
                    "status": "error",
                    "message": str(exc),
                }

            finally:

                if model is not None:
                    model.to("cpu")

                del input_tensor
                del features

                gc.collect()

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                        # --------------------------------------------------------
    # OPTIONAL MONITORING
    # Only record an observation when a session ID is supplied.
    # --------------------------------------------------------

    monitoring_result = None

    if monitoring_session_id:

        successful_models = [
            name
            for name in MODEL_NAMES
            if (
                name in feature_batches
                and predictions.get(name, {}).get("status") == "success"
            )
        ]

        if len(successful_models) != len(MODEL_NAMES):

            monitoring_result = {
                "status": "not_recorded",
                "reason": (
                    "All three models must complete inference "
                    "before an observation can be recorded."
                ),
            }

        else:

            monitoring_features = {
                name: {
                    "output": feature_batches[name]["logits"],
                    "embedding": feature_batches[name]["embeddings"],
                }
                for name in MODEL_NAMES
            }

            try:

                monitoring_result = monitoring_engine.add_observation(
                    monitoring_session_id,
                    monitoring_features,
                )

            except ValueError as exc:

                monitoring_result = {
                    "status": "not_recorded",
                    "reason": str(exc),
                }

            except Exception as exc:

                monitoring_result = {
                    "status": "error",
                    "reason": str(exc),
                }

    response = {
        "filename": file.filename,
        "device": DEVICE,
        "image_size": "224x224",
        "predictions": predictions,
        "notice": (
            "Research-model scores only. Not a clinical diagnosis. "
            "The 0.5 threshold is an experimental operating point."
        ),
    }

    if monitoring_session_id:
        response["monitoring"] = monitoring_result

    return response



# ============================================================
# GRAD-CAM++ AND EXPLAINABILITY DIAGNOSTICS
# ============================================================

@app.post("/api/explain")
async def explain(file: UploadFile = File(...)):

    validate_upload(file)

    content = await read_upload(file)

    original, tensor = preprocess_image(content)

    reports = {}

    # Keep all explainability operations sequential.
    # This is important for machines with limited GPU memory.

    with INFERENCE_LOCK:

        for name in MODEL_NAMES:

            model = None

            try:

                with MODEL_LOCK:
                    model = load_model(name)

                model = model.to(DEVICE).eval()

                # ------------------------------------------------
                # 1. Generate attribution map
                # ------------------------------------------------

                explanation = generate_explanation(
                    model,
                    name,
                    tensor,
                    original,
                    DEVICE,
                )

                cam = explanation.pop("cam")

                # ------------------------------------------------
                # 2. Deletion diagnostic
                # ------------------------------------------------

                deletion = deletion_test(
                    model,
                    tensor,
                    cam,
                    DEVICE,
                )

                # ------------------------------------------------
                # 3. Stability diagnostic
                # ------------------------------------------------

                stability = stability_test(
                    model,
                    name,
                    tensor,
                    original,
                    DEVICE,
                )

                                # ------------------------------------------------
                # 4. Weight randomization diagnostic
                # ------------------------------------------------

                if name == "VMamba":
                    randomization = {
                        "status": "skipped",
                        "reason": (
                            "VMamba requires CUDA for this diagnostic. "
                            "Skipped to avoid duplicating the model in GPU memory."
                        ),
                    }
                else:
                    model.to("cpu")

                    gc.collect()

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    randomization = weight_randomization_test(
                        model,
                        name,
                        tensor,
                        original,
                        "cpu",
                    )

                reports[name] = {
                    **explanation,
                    "deletion_test": deletion,
                    "stability_test": stability,
                    "randomization_test": randomization,
                }

                del cam

            except Exception as exc:

                import traceback
                traceback.print_exc()

                reports[name] = {
                    "status": "error",
                    "message": str(exc),
                }

            finally:

                if model is not None:
                    model.to("cpu")

                del model

                gc.collect()

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    return {
        "filename": file.filename,
        "device": DEVICE,
        "method": "Grad-CAM++ (pytorch-grad-cam)",
        "models": reports,
        "notice": (
            "Research explanations and perturbation diagnostics. "
            "These are not validated clinical explanations or diagnoses. "
            "Deletion, stability and randomization results are "
            "diagnostic checks, not proof of explanation faithfulness."
        ),
    }


# ============================================================
# PADCHEST METRICS
# ============================================================

def calculate_metrics(df):

    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
        accuracy_score,
        f1_score,
        confusion_matrix,
    )

    y = df["target"].to_numpy(dtype=int)
    p = df["probability"].to_numpy(dtype=float)

    pred = (p >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    has_both_classes = len(np.unique(y)) == 2

    return {
        "n": int(len(y)),
        "negatives": int((y == 0).sum()),
        "positives": int((y == 1).sum()),

        "auroc": (
            float(roc_auc_score(y, p))
            if has_both_classes
            else None
        ),

        "auprc": (
            float(average_precision_score(y, p))
            if has_both_classes
            else None
        ),

        "accuracy": float(
            accuracy_score(y, pred)
        ),

        "f1": float(
            f1_score(y, pred, zero_division=0)
        ),

        "sensitivity": (
            float(tp / (tp + fn))
            if tp + fn
            else None
        ),

        "specificity": (
            float(tn / (tn + fp))
            if tn + fp
            else None
        ),

        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


# ============================================================
# PADCHEST EXTERNAL EVALUATION
# ============================================================

@app.get("/api/padchest")
def padchest():

    names = {
        "Swin": "swin_predictions.csv",
        "XCiT": "xcit_predictions.csv",
        "VMamba": "vmamba_predictions.csv",
    }

    reports = {}

    reference_ids = None
    reference_targets = None

    for name, filename in names.items():

        path = RESULTS / filename

        if not path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Missing prediction file: {filename}",
            )

        df = pd.read_csv(path)

        required = {
            "ImageID",
            "PatientID",
            "Projection",
            "target",
            "probability",
        }

        if not required.issubset(df.columns):
            raise HTTPException(
                status_code=500,
                detail=f"Unexpected CSV schema in {filename}",
            )

        ids = df["ImageID"].tolist()
        targets = df["target"].tolist()

        if reference_ids is None:

            reference_ids = ids
            reference_targets = targets

        elif (
            ids != reference_ids
            or targets != reference_targets
        ):

            raise HTTPException(
                status_code=500,
                detail=(
                    "Model prediction files do not share "
                    "identical image order and labels."
                ),
            )

        reports[name] = {
            "overall": calculate_metrics(df),

            "PA": calculate_metrics(
                df[df["Projection"] == "PA"]
            ),

            "AP": calculate_metrics(
                df[df["Projection"] == "AP"]
            ),
        }

    first = pd.read_csv(
        RESULTS / names["Swin"]
    )

    return {
        "dataset": "PadChest",

        "cohort": {
            "images": int(len(first)),

            "patients": int(
                first["PatientID"].nunique()
            ),

            "PA_images": int(
                (first["Projection"] == "PA").sum()
            ),

            "AP_images": int(
                (first["Projection"] == "AP").sum()
            ),

            "label_mapping": (
                "normal-only = negative; "
                "other non-unchanged labels = positive; "
                "unchanged-only excluded"
            ),
        },

        "threshold": 0.5,

        "models": reports,

        "limitations": [
            (
                "PadChest labels are a dataset-level proxy, "
                "not clinically equivalent to NIH labels."
            ),
            (
                "AP has only 53 images and 6 negatives; "
                "AP metrics are descriptive and unstable."
            ),
            (
                "Patient bootstrap intervals capture sampling "
                "uncertainty, not label-mapping uncertainty."
            ),
            (
                "These results do not support clinical deployment "
                "or diagnostic claims."
            ),
        ],
    }


# ============================================================
# PADCHEST PLOT SERVING
# ============================================================

@app.get("/api/padchest/plots/{filename}")
def padchest_plot(filename: str):

    allowed = {
        "overall_roc.png",
        "overall_pr.png",
        "pa_roc.png",
        "pa_pr.png",
    }

    if filename not in allowed:
        raise HTTPException(
            status_code=404,
            detail="Plot not found.",
        )

    path = FINAL / filename

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Plot file missing.",
        )

    return FileResponse(
        path,
        media_type="image/png",
    )
