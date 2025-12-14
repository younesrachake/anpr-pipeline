"""OCR inference utilities and CLI for ANPR.

This module provides:
- A reusable function `predict_plate(img: np.ndarray) -> (text, confidence)`
  that loads a trained CRNN OCR model and predicts the license plate text
  from an input image (full plate crop or similar).
- A batch CLI interface to run OCR on an image or directory of images and
  export results to `inference_results.csv`.
- Helper functions for FastAPI integration (`load_ocr_model`,
  `ocr_model_loaded`, `get_ocr_status`).

The OCR model and charset/config are expected to be saved in a directory
such as `results/ocr/` by `src/train_ocr.py`:
- `best.pt`         : model weights
- `charset.json`    : charset and blank index
- `train_config.yaml`: training configuration (including img_h)
- `metrics.json`    : training/validation metrics

Example usage (CLI)
-------------------
python src/infer_ocr.py \
    --source data/synth/images \
    --weights results/ocr/best.pt \
    --output-csv inference_results.csv

This will recursively search for images in `--source` and write a CSV with
columns: `image, pred_text, confidence, char_probs` where `char_probs` is
stored as a JSON list of per-timestep probabilities for the predicted path.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

# Import shared OCR components from train_ocr, with a fallback for script usage
try:  # pragma: no cover - import logic
    from src.train_ocr import (
        CONV_DOWNSAMPLE_FACTOR,
        CRNN,
        LabelEncoder,
        TrainConfig,
        get_device,
        load_charset,
        load_metrics,
        load_train_config,
        preprocess_image_from_array,
    )
except ImportError:  # pragma: no cover - allow running as `python src/infer_ocr.py`
    from train_ocr import (  # type: ignore
        CONV_DOWNSAMPLE_FACTOR,
        CRNN,
        LabelEncoder,
        TrainConfig,
        get_device,
        load_charset,
        load_metrics,
        load_train_config,
        preprocess_image_from_array,
    )


DEFAULT_OCR_DIR = Path("results/ocr")


# -----------------------------
# Global OCR model state
# -----------------------------


_OCR_MODEL: Optional[CRNN] = None
_OCR_ENCODER: Optional[LabelEncoder] = None
_OCR_DEVICE: torch.device = torch.device("cpu")
_OCR_CONFIG: Optional[TrainConfig] = None
_OCR_METRICS: Optional[Dict[str, Any]] = None
_OCR_WEIGHTS_PATH: Optional[Path] = None


def ocr_model_loaded() -> bool:
    """Return True if a trained OCR model is currently loaded in memory."""

    return _OCR_MODEL is not None and _OCR_ENCODER is not None and _OCR_CONFIG is not None


def load_ocr_model(model_dir: str | Path = DEFAULT_OCR_DIR, device: str = "auto") -> None:
    """Load the OCR model and associated metadata from a directory.

    Parameters
    ----------
    model_dir : str or Path
        Directory containing `best.pt`, `charset.json`, `train_config.yaml`,
        and optionally `metrics.json`.
    device : str
        Device spec: "auto" (cuda if available else cpu), "cpu", or "cuda".
    """

    global _OCR_MODEL, _OCR_ENCODER, _OCR_DEVICE, _OCR_CONFIG, _OCR_METRICS, _OCR_WEIGHTS_PATH

    model_dir = Path(model_dir)
    weights_path = model_dir / "best.pt"
    if not weights_path.is_file():
        raise FileNotFoundError(f"OCR weights not found at {weights_path}")

    encoder = load_charset(model_dir)
    if encoder is None:
        raise RuntimeError(f"charset.json not found in {model_dir}")

    cfg = load_train_config(model_dir)
    if cfg is None:
        raise RuntimeError(f"train_config.yaml not found in {model_dir}")

    metrics = load_metrics(model_dir)

    dev = get_device(device)

    model = CRNN(img_h=cfg.img_h, num_classes=encoder.num_classes)
    state = torch.load(weights_path, map_location=dev)
    model.load_state_dict(state)
    model.to(dev)
    model.eval()

    _OCR_MODEL = model
    _OCR_ENCODER = encoder
    _OCR_DEVICE = dev
    _OCR_CONFIG = cfg
    _OCR_METRICS = metrics
    _OCR_WEIGHTS_PATH = weights_path


def get_ocr_status() -> Dict[str, Any]:
    """Return status information for the currently configured OCR model."""

    loaded = ocr_model_loaded()

    charset = _OCR_ENCODER.charset if _OCR_ENCODER is not None else None
    model_path = str(_OCR_WEIGHTS_PATH) if _OCR_WEIGHTS_PATH is not None else str(
        DEFAULT_OCR_DIR / "best.pt",
    )

    trained_epochs: Optional[int] = None
    best_cer: Optional[float] = None
    best_wer: Optional[float] = None
    best_exact: Optional[float] = None

    if _OCR_METRICS is not None:
        history = _OCR_METRICS.get("history", {})
        epochs_list = history.get("epoch", [])
        trained_epochs = len(epochs_list)
        best_cer = _OCR_METRICS.get("best_cer")
        best_wer = _OCR_METRICS.get("best_wer")
        best_exact = _OCR_METRICS.get("best_exact_match")

    return {
        "loaded": loaded,
        "model_path": model_path,
        "charset": charset,
        "trained_epochs": trained_epochs,
        "best_cer": best_cer,
        "best_wer": best_wer,
        "best_exact_match": best_exact,
    }


# -----------------------------
# Core prediction helpers
# -----------------------------


def _ensure_ocr_loaded() -> None:
    """Ensure that the global OCR model is loaded, otherwise load default."""

    if ocr_model_loaded():
        return
    # Attempt to load from DEFAULT_OCR_DIR by default
    load_ocr_model(DEFAULT_OCR_DIR, device="auto")


def _predict_internal(gray: np.ndarray) -> Tuple[str, float, List[float]]:
    """Predict text and confidence from a single grayscale image.

    The image is expected to be a grayscale NumPy array (uint8 or float)
    representing the license plate region. It will be resized and
    normalized using the same pipeline as in training.
    """

    if not ocr_model_loaded():
        raise RuntimeError("OCR model is not loaded; call load_ocr_model() first")

    assert _OCR_MODEL is not None
    assert _OCR_ENCODER is not None
    assert _OCR_CONFIG is not None

    img_h = _OCR_CONFIG.img_h

    # If float normalized, convert back to uint8 for preprocessing
    if gray.dtype != np.uint8:
        gray_uint8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
    else:
        gray_uint8 = gray

    norm, new_w = preprocess_image_from_array(gray_uint8, img_h=img_h, augment=False)
    tensor = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0).to(_OCR_DEVICE)  # (1,1,H,W)

    with torch.no_grad():
        logits = _OCR_MODEL(tensor)  # (T, 1, C)
        log_probs = logits.log_softmax(2)
        T, B, C = log_probs.size()
        t_len = max(1, new_w // CONV_DOWNSAMPLE_FACTOR)
        t_len = min(t_len, T)
        lp = log_probs[:t_len, 0, :]  # (t_len, C)
        probs, indices = lp.max(dim=1)

        pred_indices = indices.cpu().numpy().tolist()
        pred_text = _OCR_ENCODER.decode(pred_indices)

        avg_log_prob = float(probs.mean().item())
        confidence = float(math.exp(avg_log_prob))
        char_probs = probs.exp().cpu().numpy().astype(float).tolist()

    return pred_text, confidence, char_probs


def predict_plate(image: np.ndarray) -> Tuple[str, float]:
    """Predict license plate text and confidence from an input image.

    Parameters
    ----------
    image : np.ndarray
        Input image. Can be BGR (H, W, 3), RGB, or grayscale (H, W).

    Returns
    -------
    text : str
        Predicted license plate text.
    confidence : float
        Confidence score derived from the average probability along the
        predicted character path.
    """

    _ensure_ocr_loaded()

    if image.ndim == 3:
        # Assume BGR or RGB; treat as BGR for simplicity
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError("Unsupported image shape for predict_plate")

    text, confidence, _ = _predict_internal(gray)
    return text, confidence


def predict_plate_with_probs(image: np.ndarray) -> Tuple[str, float, List[float]]:
    """Same as `predict_plate`, but also returns per-timestep probabilities."""

    _ensure_ocr_loaded()

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError("Unsupported image shape for predict_plate_with_probs")

    return _predict_internal(gray)


# -----------------------------
# CLI utilities
# -----------------------------


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for OCR inference."""

    parser = argparse.ArgumentParser(
        description="Run OCR inference on images and export a CSV of predictions",
    )

    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to an image file or a directory containing images",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=str(DEFAULT_OCR_DIR / "best.pt"),
        help="Path to OCR weights file (best.pt)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device for inference: 'auto', 'cpu', or 'cuda'",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="inference_results.csv",
        help="Path to output CSV file",
    )

    return parser.parse_args()


def _collect_image_paths(source: Path) -> List[Path]:
    """Collect image files from a path (file or directory)."""

    if source.is_file():
        return [source]

    if not source.is_dir():
        raise FileNotFoundError(f"Source path not found: {source}")

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_paths: List[Path] = []
    for ext in exts:
        image_paths.extend(source.rglob(f"*{ext}"))

    image_paths = sorted(set(image_paths))
    return image_paths


def run_cli_inference() -> None:
    """Run batch OCR inference from the command line."""

    args = parse_args()

    weights_path = Path(args.weights)
    model_dir = weights_path.parent

    print(f"[INFO] Loading OCR model from {model_dir}")
    load_ocr_model(model_dir=model_dir, device=args.device)

    source_path = Path(args.source)
    image_paths = _collect_image_paths(source_path)

    if not image_paths:
        print(f"[WARN] No images found under {source_path}")
        return

    output_csv_path = Path(args.output_csv)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)

    num_processed = 0
    with output_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "pred_text", "confidence", "char_probs"])

        for img_path in image_paths:
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                print(f"[WARN] Failed to read image: {img_path}")
                continue

            text, conf, char_probs = predict_plate_with_probs(img)
            writer.writerow([str(img_path), text, f"{conf:.6f}", json.dumps(char_probs)])
            num_processed += 1

    print(f"[INFO] Processed {num_processed} images. Results saved to {output_csv_path}")


def main() -> None:
    """Entry point for CLI usage."""

    run_cli_inference()


if __name__ == "__main__":
    main()
