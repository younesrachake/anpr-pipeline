"""FastAPI application for ANPR (Automatic Number Plate Recognition).

This app exposes HTTP endpoints to run end-to-end inference:
- detection of license plates using a YOLOv8 model,
- cropping and preprocessing of each plate region,
- OCR on each plate crop (currently implemented as a stub/TODO),
- simple post-processing of the OCR output,
- JSON response containing detections and recognized texts.

Endpoints
---------
- `GET /` : health/info endpoint.
- `POST /predict` : accepts a single image and returns plate detections.
- `POST /predict_video` : accepts a video file and runs detection frame-by-frame
  (simplified; processes only a limited number of frames for demo purposes).

Notes
-----
- This is a functional minimal version. You must still plug in your final OCR
  model inside `run_ocr_on_crop` and refine `postprocess_plate_text` with
  format rules for your target countries (FR/MA, etc.).
- The YOLO model path (`DEFAULT_YOLO_WEIGHTS`) should be updated to point to
  your trained detection weights.
"""

from __future__ import annotations

import io
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from PIL import Image
from ultralytics import YOLO

from src.infer_ocr import (
    DEFAULT_OCR_DIR,
    get_ocr_status,
    load_ocr_model,
    ocr_model_loaded,
    predict_plate,
)


# -----------------------------
# Configuration
# -----------------------------

# TODO: update this path to your actual trained YOLOv8 weights
DEFAULT_YOLO_WEIGHTS = Path("results/detection/yolov8n_lp/weights/best.pt")

# Default directory where the OCR model (best.pt, charset.json, etc.) is stored
DEFAULT_OCR_MODEL_DIR = DEFAULT_OCR_DIR

# Maximum number of frames to process in /predict_video to avoid long latency
MAX_VIDEO_FRAMES = 100

# Minimum OCR confidence required to expose a `plate_text` in the API response.
# Si `ocr_confidence` < ce seuil, le champ `plate_text` est laissé à `null` dans
# la réponse JSON, tandis que `plate_text_raw` reste renseigné pour analyse.
OCR_CONFIDENCE_THRESHOLD = 0.45

# Regex for basic FR and MA plate formats (simplified)
FR_PLATE_PATTERN = re.compile(r"^[A-Z]{2}-\d{3}-[A-Z]{2}$")
MA_PLATE_PATTERN = re.compile(r"^\d{4,5}-[A-Z]-\d{2}$")

# Allowed character set (after substitutions) for simple validation
PLATE_CHARSET_PATTERN = re.compile(r"^[A-Z0-9-]+$")


# -----------------------------
# FastAPI app initialization
# -----------------------------

app = FastAPI(title="ANPR API", description="License plate detection and OCR", version="0.1.0")

yolo_model: Optional[YOLO] = None


@app.on_event("startup")
def load_models() -> None:
    """Load the YOLO detection model and OCR model at application startup.

    This function initializes a global YOLO model instance and attempts to
    load the OCR model to avoid reloading weights on every request.
    """

    global yolo_model

    # Load detection model
    if not DEFAULT_YOLO_WEIGHTS.is_file():
        print(f"[WARN] YOLO weights not found at: {DEFAULT_YOLO_WEIGHTS}")
        yolo_model = None
    else:
        print(f"[INFO] Loading YOLO model from {DEFAULT_YOLO_WEIGHTS}")
        yolo_model = YOLO(str(DEFAULT_YOLO_WEIGHTS))

    # Try to load OCR model (optional, API will still start if it fails)
    try:
        if DEFAULT_OCR_MODEL_DIR.is_dir():
            print(f"[INFO] Loading OCR model from {DEFAULT_OCR_MODEL_DIR}")
            load_ocr_model(DEFAULT_OCR_MODEL_DIR, device="auto")
        else:
            print(f"[WARN] OCR model directory not found: {DEFAULT_OCR_MODEL_DIR}")
    except Exception as exc:  # pragma: no cover - defensive, logging only
        print(f"[WARN] Failed to load OCR model: {exc}")


# -----------------------------
# Utility functions
# -----------------------------


def ensure_model_loaded() -> YOLO:
    """Return the global YOLO model or raise an HTTP 500 error.

    This is used inside the endpoints to guarantee that detection can run.
    """

    if yolo_model is None:
        raise HTTPException(
            status_code=500,
            detail="YOLO model is not loaded. Check weights path or server logs.",
        )
    return yolo_model


def read_imagefile_as_bgr(data: bytes) -> np.ndarray:
    """Decode raw image bytes into a BGR NumPy array.

    The pipeline uses OpenCV (BGR), but we accept arbitrary image formats.
    """

    image = Image.open(io.BytesIO(data)).convert("RGB")
    img_np = np.array(image)  # RGB
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    return img_bgr


def preprocess_plate_crop(crop: np.ndarray, target_size: int = 64) -> np.ndarray:
    """Legacy preprocessing for a plate crop (kept for reference).

    The current OCR integration uses the same preprocessing pipeline as
    in `src/train_ocr.py` via the `predict_plate` function. This helper
    is kept for backward-compatibility or quick experiments.
    """

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    scale = target_size / float(h)
    new_w = int(w * scale)
    resized = cv2.resize(gray, (new_w, target_size), interpolation=cv2.INTER_AREA)

    normalized = resized.astype(np.float32) / 255.0
    return normalized


def postprocess_plate_text(raw_text: str) -> str:
    """Apply rule-based post-processing to raw OCR text.

    This function implements simple, deterministic logic only (no ML):

    - Normalize case and whitespace.
    - Apply common character corrections: O→0, I→1, B→8.
    - Enforce basic character set (A–Z, 0–9, '-').
    - Accept only if the final string matches a simplified FR or MA plate
      format; otherwise, return an empty string to signal rejection.
    """

    if not raw_text:
        return ""

    # Normalize: strip and uppercase, remove spaces
    text = raw_text.strip().upper().replace(" ", "")

    # Character-level corrections
    substitutions = str.maketrans({
        "O": "0",
        "I": "1",
        "B": "8",
    })
    text = text.translate(substitutions)

    if not text:
        return ""

    # Basic charset validation
    if not PLATE_CHARSET_PATTERN.fullmatch(text):
        return ""

    # Accept only if matches one of the supported formats
    if FR_PLATE_PATTERN.fullmatch(text) or MA_PLATE_PATTERN.fullmatch(text):
        return text

    # Reject invalid formats
    return ""


class BBox(BaseModel):
    """Bounding box in pixel coordinates (image space)."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float


class PlateDetection(BaseModel):
    """Model for a single plate detection in the API response."""

    bbox: BBox
    det_confidence: float
    ocr_confidence: Optional[float] = None
    plate_text_raw: Optional[str] = None
    plate_text: Optional[str] = None


class ImagePredictionResponse(BaseModel):
    """Response model for /predict (single-image inference)."""

    num_detections: int
    detections: List[PlateDetection]


class FrameDetection(BaseModel):
    """Detection result for a single video frame."""

    frame_index: int
    detections: List[PlateDetection]


class VideoPredictionResponse(BaseModel):
    """Response model for /predict_video (frame-by-frame summary)."""

    total_frames_processed: int
    frames: List[FrameDetection]


# -----------------------------
# Detection + OCR pipeline
# -----------------------------


def run_detection_and_ocr_on_image(img_bgr: np.ndarray) -> List[PlateDetection]:
    """Run detection + OCR on a single BGR image.

    Parameters
    ----------
    img_bgr : np.ndarray
        Input image in BGR format.
    """

    model = ensure_model_loaded()

    # Ultralytics YOLO can take numpy arrays directly (BGR or RGB).
    # Here we use BGR; the model can handle it internally.
    results = model(img_bgr, verbose=False)
    result = results[0]

    detections: List[PlateDetection] = []

    if result.boxes is None or len(result.boxes) == 0:
        return detections

    h, w = img_bgr.shape[:2]

    for box in result.boxes:
        xyxy = box.xyxy[0].cpu().numpy().tolist()  # [x1, y1, x2, y2]
        det_conf = float(box.conf[0].cpu().numpy())

        x1, y1, x2, y2 = map(float, xyxy)
        x1_int, y1_int, x2_int, y2_int = map(int, [x1, y1, x2, y2])

        # Clamp to image boundaries
        x1_int = max(0, min(w - 1, x1_int))
        x2_int = max(0, min(w - 1, x2_int))
        y1_int = max(0, min(h - 1, y1_int))
        y2_int = max(0, min(h - 1, y2_int))

        if x2_int <= x1_int or y2_int <= y1_int:
            continue

        crop = img_bgr[y1_int:y2_int, x1_int:x2_int, :]

        raw_text: Optional[str]
        ocr_conf: Optional[float]
        try:
            raw_text_pred, ocr_conf_pred = predict_plate(crop)
            raw_text = raw_text_pred
            ocr_conf = ocr_conf_pred
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[WARN] OCR prediction failed: {exc}")
            raw_text = None
            ocr_conf = None

        processed_text: Optional[str] = None
        if raw_text is not None and ocr_conf is not None:
            if ocr_conf >= OCR_CONFIDENCE_THRESHOLD:
                candidate = postprocess_plate_text(raw_text)
                if candidate:
                    processed_text = candidate

        det = PlateDetection(
            bbox=BBox(x_min=x1, y_min=y1, x_max=x2, y_max=y2),
            det_confidence=det_conf,
            ocr_confidence=ocr_conf,
            plate_text_raw=raw_text,
            plate_text=processed_text,
        )
        detections.append(det)

    return detections


# -----------------------------
# FastAPI endpoints
# -----------------------------


@app.get("/")
def read_root() -> Dict[str, Any]:
    """Health/info endpoint.

    Returns basic information about the service and model readiness.
    """

    status = "ready" if yolo_model is not None else "model_not_loaded"
    return {
        "service": "ANPR API",
        "status": status,
        "model_path": str(DEFAULT_YOLO_WEIGHTS),
    }


@app.get("/ocr_model/status")
def ocr_model_status() -> Dict[str, Any]:
    """Return status information about the loaded OCR model."""

    return get_ocr_status()


@app.post("/predict", response_model=ImagePredictionResponse)
async def predict_image(file: UploadFile = File(...)) -> ImagePredictionResponse:
    """Run detection + OCR on a single uploaded image.

    Parameters
    ----------
    file : UploadFile
        Image file (e.g. JPEG, PNG).
    """

    # Read bytes from the uploaded file
    data = await file.read()

    try:
        img_bgr = read_imagefile_as_bgr(data)
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    detections = run_detection_and_ocr_on_image(img_bgr)
    return ImagePredictionResponse(num_detections=len(detections), detections=detections)


@app.post("/predict_video", response_model=VideoPredictionResponse)
async def predict_video(file: UploadFile = File(...)) -> VideoPredictionResponse:
    """Run detection + OCR on a video, frame-by-frame (simplified demo).

    For efficiency in a demo context, this processes at most
    `MAX_VIDEO_FRAMES` frames from the uploaded video.
    """

    data = await file.read()

    # Write to a temporary file so that OpenCV can read it
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
        tmp.write(data)
        tmp.flush()

        cap = cv2.VideoCapture(tmp.name)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Cannot open video file.")

        frame_results: List[FrameDetection] = []
        total_processed = 0

        frame_index = 0
        while frame_index < MAX_VIDEO_FRAMES:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            detections = run_detection_and_ocr_on_image(frame_bgr)
            frame_results.append(
                FrameDetection(frame_index=frame_index, detections=detections)
            )

            total_processed += 1
            frame_index += 1

        cap.release()

    return VideoPredictionResponse(
        total_frames_processed=total_processed,
        frames=frame_results,
    )


# Optional: allow running with `python app.py` for local testing
if __name__ == "__main__":  # pragma: no cover - manual run helper
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
