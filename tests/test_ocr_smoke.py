"""Simple smoke test for the OCR pipeline.

This script:
- loads the OCR model from `results/ocr/` (best.pt, charset.json,
  train_config.yaml),
- runs prediction on up to 5 images found under `data/synth/images`,
- prints predictions and exits.

It is intended as a quick sanity check that the OCR stack loads and
runs end-to-end without crashing.

Usage
-----
python tests/test_ocr_smoke.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image


project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.infer_ocr import load_ocr_model, predict_plate


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]

    ocr_dir = project_root / "results" / "ocr"
    data_dir = project_root / "data" / "synth" / "images"

    print(f"[INFO] Loading OCR model from {ocr_dir}")
    load_ocr_model(model_dir=ocr_dir, device="auto")

    if not data_dir.is_dir():
        print(f"[WARN] Data directory not found: {data_dir}. Nothing to test.")
        return

    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    images = [p for p in data_dir.rglob("*") if p.suffix.lower() in exts]
    images = sorted(images)[:5]

    if not images:
        print(f"[WARN] No images found under {data_dir}. Nothing to test.")
        return

    print(f"[INFO] Running OCR on {len(images)} images...")

    for img_path in images:
        try:
            pil_img = Image.open(img_path).convert("RGB")
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[WARN] Failed to read image: {img_path} ({exc})")
            continue

        img = np.array(pil_img)  # RGB; predict_plate gère RGB/BGR/gray
        text, conf = predict_plate(img)
        print(f"Image: {img_path} -> text='{text}', conf={conf:.4f}")


if __name__ == "__main__":
    main()
