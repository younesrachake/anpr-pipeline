"""Synthetic license plate image generator for ANPR.

This script generates synthetic license plate images with associated YOLO
bounding-box labels and OCR text annotations. It is intended to bootstrap
or augment the training dataset for license plate detection and OCR.

Features
--------
- Random plate text generation for FR / MA styles (simplified).
- Configurable number of images, output resolution, and plate size.
- Random variations:
  - font (among installed TTF files or a provided font path),
  - brightness / contrast,
  - additive Gaussian noise,
  - mild perspective transform,
  - light occlusion rectangles.
- Exports:
  - images in an output images directory,
  - YOLO labels (single class `license_plate` with normalized bbox),
  - a CSV file with mapping: image_path, plate_text.

Requirements
-----------
- Pillow (PIL)
- OpenCV (cv2)
- numpy

Usage (example)
---------------
python scripts/generate_synthetic_plates.py \
    --output-root data/synth \
    --num-images 500 \
    --img-width 640 --img-height 480 \
    --lang MA

"""

import argparse
import csv
import os
import random
import string
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter


# -----------------------------
# Plate text generation
# -----------------------------


def random_plate_text_fr() -> str:
    """Generate a simple synthetic French-style plate text.

    This is a **simplified** pattern, e.g. `AB-123-CD`.
    Adapt this function later to match the exact format you need.
    """

    letters = string.ascii_uppercase
    digits = string.digits
    return (
        random.choice(letters)
        + random.choice(letters)
        + "-"
        + "".join(random.choice(digits) for _ in range(3))
        + "-"
        + random.choice(letters)
        + random.choice(letters)
    )


def random_plate_text_ma() -> str:
    """Generate a simple synthetic Moroccan-style plate text (simplified).

    Rough pattern example: `12345-A-67`.
    You can extend this later to include Arabic characters if desired.
    """

    digits = string.digits
    left = "".join(random.choice(digits) for _ in range(random.randint(4, 5)))
    mid = random.choice(string.ascii_uppercase)
    right = "".join(random.choice(digits) for _ in range(2))
    return f"{left}-{mid}-{right}"


def random_plate_text(lang: str) -> str:
    """Dispatch plate text generator based on language code.

    Supported language codes (for now): "FR", "MA".
    """

    lang = lang.upper()
    if lang == "FR":
        return random_plate_text_fr()
    if lang == "MA":
        return random_plate_text_ma()
    # Fallback: just alphanumeric
    chars = string.ascii_uppercase + string.digits
    return "".join(random.choice(chars) for _ in range(7))


# -----------------------------
# Image generation utilities
# -----------------------------


def choose_font(font_path: str | None, font_size: int) -> ImageFont.FreeTypeFont:
    """Return a PIL ImageFont.

    If `font_path` is provided and valid, use it. Otherwise, fall back
    to a default PIL font.
    """

    if font_path is not None and Path(font_path).is_file():
        try:
            return ImageFont.truetype(font_path, font_size)
        except Exception:
            pass
    # Fallback to default font (not ideal for production but OK as a starter)
    return ImageFont.load_default()


def add_noise(img: np.ndarray, noise_level: float = 10.0) -> np.ndarray:
    """Add Gaussian noise to an image.

    Parameters
    ----------
    img : np.ndarray
        Input image (uint8).
    noise_level : float
        Standard deviation of the Gaussian noise.
    """

    if noise_level <= 0:
        return img

    noise = np.random.normal(0, noise_level, img.shape).astype(np.float32)
    noisy = img.astype(np.float32) + noise
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    return noisy


def random_perspective_transform(
    img: np.ndarray, max_warp: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply a mild random perspective transform.

    Parameters
    ----------
    img : np.ndarray
        Input image (H, W, 3).
    max_warp : float
        Maximum relative offset of corners as a fraction of width/height.

    Returns
    -------
    warped : np.ndarray
        Warped image.
    M : np.ndarray
        Perspective transform matrix.
    """

    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])

    def jitter_point(x: float, y: float) -> Tuple[float, float]:
        return (
            x + random.uniform(-max_warp, max_warp) * w,
            y + random.uniform(-max_warp, max_warp) * h,
        )

    dst = np.float32([jitter_point(x, y) for (x, y) in src])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return warped, M


def random_occlusion(
    img: np.ndarray,
    max_rect_fraction: float = 0.3,
    max_occlusions: int = 2,
) -> np.ndarray:
    """Add random rectangular occlusions to the image.

    Parameters
    ----------
    img : np.ndarray
        Input image (uint8).
    max_rect_fraction : float
        Maximum fraction of width/height for occlusion rectangle.
    max_occlusions : int
        Maximum number of occlusion rectangles.
    """

    h, w = img.shape[:2]
    num_occ = random.randint(0, max_occlusions)

    for _ in range(num_occ):
        rect_w = int(w * random.uniform(0.05, max_rect_fraction))
        rect_h = int(h * random.uniform(0.05, max_rect_fraction))
        x1 = random.randint(0, w - rect_w)
        y1 = random.randint(0, h - rect_h)
        color = random.randint(0, 255)
        cv2.rectangle(img, (x1, y1), (x1 + rect_w, y1 + rect_h), (color, color, color), -1)

    return img


def create_plate_image(
    plate_text: str,
    img_width: int,
    img_height: int,
    font_path: str | None,
    bg_color: Tuple[int, int, int] = (230, 230, 230),
    plate_color: Tuple[int, int, int] = (250, 250, 250),
    text_color: Tuple[int, int, int] = (0, 0, 0),
) -> tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Create a synthetic image containing a single license plate.

    The function generates a background, draws a plate rectangle with
    text, and returns both the resulting image and the plate bounding box
    in pixel coordinates (x_min, y_min, x_max, y_max).
    """

    # Create background
    img = Image.new("RGB", (img_width, img_height), bg_color)
    draw = ImageDraw.Draw(img)

    # Plate rectangle dimensions (relative to full image)
    plate_w = int(img_width * random.uniform(0.4, 0.7))
    plate_h = int(img_height * random.uniform(0.15, 0.25))

    # Random position (ensure full plate is inside image)
    x_min = random.randint(10, img_width - plate_w - 10)
    y_min = random.randint(10, img_height - plate_h - 10)
    x_max = x_min + plate_w
    y_max = y_min + plate_h

    # Draw plate rectangle
    draw.rectangle([x_min, y_min, x_max, y_max], fill=plate_color)

    # Draw border
    border_color = (0, 0, 0)
    draw.rectangle([x_min, y_min, x_max, y_max], outline=border_color, width=2)

    # Draw text at center of plate
    font_size = int(plate_h * 0.6)
    font = choose_font(font_path, font_size)

    # Pillow >=10 retire textsize de ImageDraw, on utilise textbbox si dispo
    try:
        bbox = draw.textbbox((0, 0), plate_text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
    except AttributeError:  # Fallback pour versions plus anciennes
        # textsize peut encore exister sur certaines versions
        text_w, text_h = draw.textsize(plate_text, font=font)  # type: ignore[attr-defined]

    text_x = x_min + (plate_w - text_w) // 2
    text_y = y_min + (plate_h - text_h) // 2

    draw.text((text_x, text_y), plate_text, font=font, fill=text_color)

    # Convert to numpy
    img_np = np.array(img)

    # Optionally blur slightly for realism
    if random.random() < 0.5:
        img_np = cv2.GaussianBlur(img_np, (3, 3), 0)

    return img_np, (x_min, y_min, x_max, y_max)


def apply_random_augmentations(img: np.ndarray) -> np.ndarray:
    """Apply a sequence of random augmentations to the image.

    Includes brightness/contrast adjustments, noise, perspective
    transform, and light occlusion.
    """

    # Random brightness / contrast using OpenCV
    if random.random() < 0.9:
        alpha = random.uniform(0.7, 1.3)  # contrast
        beta = random.randint(-30, 30)    # brightness
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    # Noise
    if random.random() < 0.7:
        img = add_noise(img, noise_level=random.uniform(5, 20))

    # Perspective
    if random.random() < 0.7:
        img, _ = random_perspective_transform(img, max_warp=0.08)

    # Occlusions
    if random.random() < 0.5:
        img = random_occlusion(img, max_rect_fraction=0.25, max_occlusions=2)

    return img


# -----------------------------
# YOLO label helpers
# -----------------------------


def bbox_to_yolo(
    bbox: Tuple[int, int, int, int], img_width: int, img_height: int
) -> Tuple[float, float, float, float]:
    """Convert bbox in (x_min, y_min, x_max, y_max) to YOLO format.

    Returns (x_center, y_center, width, height) in normalized [0, 1] coords.
    """

    x_min, y_min, x_max, y_max = bbox
    bw = x_max - x_min
    bh = y_max - y_min
    cx = x_min + bw / 2
    cy = y_min + bh / 2

    return (
        cx / img_width,
        cy / img_height,
        bw / img_width,
        bh / img_height,
    )


# -----------------------------
# Main generation loop
# -----------------------------


def generate_dataset(
    output_root: Path,
    num_images: int,
    img_width: int,
    img_height: int,
    lang: str,
    font_path: str | None = None,
    class_id: int = 0,
) -> None:
    """Generate a synthetic dataset of license plates.

    Parameters
    ----------
    output_root : Path
        Root directory where `images/` and `labels/` will be created.
    num_images : int
        Number of images to generate.
    img_width : int
        Width of the output images.
    img_height : int
        Height of the output images.
    lang : str
        Language/style code (e.g. "FR", "MA").
    font_path : str | None
        Optional path to a specific TTF font file.
    class_id : int
        Class id for YOLO labels (default 0 = license_plate).
    """

    images_dir = output_root / "images"
    labels_dir = output_root / "labels"
    meta_path = output_root / "meta.csv"

    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    with meta_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["image", "label_file", "plate_text"])

        for idx in range(num_images):
            plate_text = random_plate_text(lang)
            img, bbox = create_plate_image(
                plate_text=plate_text,
                img_width=img_width,
                img_height=img_height,
                font_path=font_path,
            )

            img = apply_random_augmentations(img)

            # File names
            img_name = f"synth_{idx:06d}.jpg"
            label_name = f"synth_{idx:06d}.txt"
            img_path = images_dir / img_name
            label_path = labels_dir / label_name

            # Save image (BGR for cv2)
            cv2.imwrite(str(img_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

            # Compute YOLO bbox
            x_center, y_center, w, h = bbox_to_yolo(bbox, img_width, img_height)

            with label_path.open("w", encoding="utf-8") as lf:
                lf.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")

            writer.writerow([str(img_path), str(label_path), plate_text])

            if (idx + 1) % 50 == 0 or idx == num_images - 1:
                print(f"[INFO] Generated {idx + 1}/{num_images} images")


# -----------------------------
# CLI
# -----------------------------


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the synthetic generator."""

    parser = argparse.ArgumentParser(
        description="Generate synthetic license plate images with YOLO labels",
    )

    parser.add_argument(
        "--output-root",
        type=str,
        required=True,
        help="Root output directory (will contain images/ and labels/)",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=1000,
        help="Number of images to generate (default: 1000)",
    )
    parser.add_argument(
        "--img-width",
        type=int,
        default=640,
        help="Width of generated images (default: 640)",
    )
    parser.add_argument(
        "--img-height",
        type=int,
        default=480,
        help="Height of generated images (default: 480)",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="MA",
        choices=["FR", "MA"],
        help="Language / format for plate generation (FR or MA)",
    )
    parser.add_argument(
        "--font-path",
        type=str,
        default=None,
        help="Optional path to a .ttf font to use for the plate text",
    )
    parser.add_argument(
        "--class-id",
        type=int,
        default=0,
        help="YOLO class id for license plate (default: 0)",
    )

    return parser.parse_args()


def main() -> None:
    """Entry point for the synthetic plate generator."""

    args = parse_args()
    output_root = Path(args.output_root)

    print("[INFO] Generating synthetic license plate dataset")
    print(f"[INFO] Output root: {output_root}")
    print(f"[INFO] Num images: {args.num_images}")
    print(f"[INFO] Image size: {args.img_width}x{args.img_height}")
    print(f"[INFO] Language: {args.lang}")

    generate_dataset(
        output_root=output_root,
        num_images=args.num_images,
        img_width=args.img_width,
        img_height=args.img_height,
        lang=args.lang,
        font_path=args.font_path,
        class_id=args.class_id,
    )

    print("[INFO] Dataset generation completed.")


if __name__ == "__main__":
    main()
