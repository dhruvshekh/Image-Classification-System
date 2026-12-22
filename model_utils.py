"""
Shared model utilities for the AI-Based Image Classification System.

Centralizes:
- CIFAR-10 class metadata (names, icons, short descriptions, colors)
- Project directory paths
- Safe image loading & validation (JPG, JPEG, PNG; EXIF orientation handling)
- Consistent preprocessing to normalized 32x32 RGB tensors (handles RGB, RGBA, Grayscale)
- Safe model loading with clear error messages
- Structured prediction output (top-1, confidence, top-3, all 10 probabilities)
- Helpers to read real saved metrics, training history, dataset info, and sample images
"""

from __future__ import annotations

import json
import os
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
DATASET_SAMPLES_DIR = DATASET_DIR / "samples"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_INPUTS_DIR = ASSETS_DIR / "sample_inputs"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"

MODEL_PATH = MODELS_DIR / "image_classifier.keras"
HISTORY_PATH = MODELS_DIR / "training_history.json"
METRICS_PATH = MODELS_DIR / "evaluation_metrics.json"
RESULTS_METRICS_PATH = RESULTS_DIR / "evaluation_metrics.json"
DATASET_INFO_PATH = DATASET_DIR / "dataset_info.json"
DATASET_NPZ_PATH = DATASET_DIR / "cifar10_data.npz"
TRAINING_CURVES_PATH = MODELS_DIR / "training_curves.png"
CONFUSION_MATRIX_PATH = MODELS_DIR / "confusion_matrix.png"
PER_CLASS_ACCURACY_PATH = MODELS_DIR / "per_class_accuracy.png"
SAMPLE_GRID_PATH = ASSETS_DIR / "cifar10_samples.png"
ARCHITECTURE_DIAGRAM_PATH = ASSETS_DIR / "cnn_architecture.png"

IMAGE_SIZE: Tuple[int, int] = (32, 32)
NUM_CLASSES: int = 10

CLASS_NAMES: List[str] = [
    "Airplane",
    "Automobile",
    "Bird",
    "Cat",
    "Deer",
    "Dog",
    "Frog",
    "Horse",
    "Ship",
    "Truck",
]

CLASS_ICONS: Dict[str, str] = {
    "Airplane": "✈️",
    "Automobile": "🚗",
    "Bird": "🐦",
    "Cat": "🐱",
    "Deer": "🦌",
    "Dog": "🐶",
    "Frog": "🐸",
    "Horse": "🐴",
    "Ship": "🚢",
    "Truck": "🚚",
}

CLASS_DESCRIPTIONS: Dict[str, str] = {
    "Airplane": "Fixed-wing aircraft such as commercial jets, prop planes, and gliders.",
    "Automobile": "Passenger vehicles including sedans, hatchbacks, coupes, and SUVs.",
    "Bird": "Avian species photographed in flight, perched, or on the ground.",
    "Cat": "Domestic cats and small felines in varied poses and lighting.",
    "Deer": "Wild deer including bucks, does, and fawns in natural habitats.",
    "Dog": "Domestic dogs across many breeds, coats, and camera angles.",
    "Frog": "Amphibians such as tree frogs, bullfrogs, and toads.",
    "Horse": "Horses and ponies standing, grazing, or running.",
    "Ship": "Watercraft including cargo vessels, ferries, sailboats, and cruise ships.",
    "Truck": "Heavy commercial vehicles such as delivery trucks, lorries, and pickups.",
}

CLASS_COLORS: List[str] = [
    "#2563EB",
    "#7C3AED",
    "#0891B2",
    "#DB2777",
    "#059669",
    "#D97706",
    "#16A34A",
    "#9333EA",
    "#0284C7",
    "#475569",
]

SUPPORTED_EXTENSIONS = ("jpg", "jpeg", "png")


def ensure_project_dirs() -> None:
    """Create all required project directories if they do not exist."""
    for directory in (
        DATASET_DIR,
        DATASET_SAMPLES_DIR,
        MODELS_DIR,
        RESULTS_DIR,
        ASSETS_DIR,
        SAMPLE_INPUTS_DIR,
        SCREENSHOTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def load_image_safely(image_source: Any) -> Image.Image:
    """Open and fully decode an image from bytes, path, or file-like object."""
    try:
        if isinstance(image_source, (bytes, bytearray)):
            img = Image.open(BytesIO(image_source))
        else:
            img = Image.open(image_source)
        img.load()
        img = ImageOps.exif_transpose(img)
        return img
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError(
            "Invalid or corrupted image file. Please upload a valid JPG, JPEG, or PNG image."
        ) from exc


def preprocess_image(image: Image.Image) -> Tuple[np.ndarray, Image.Image]:
    """
    Convert any PIL image (RGB, RGBA, LA, P, Grayscale L) into a normalized (1, 32, 32, 3) float32 tensor.
    """
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        rgb_image = background
    else:
        rgb_image = image.convert("RGB")

    resampling = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
    resized_image = rgb_image.resize(IMAGE_SIZE, resample=resampling)

    img_array = np.asarray(resized_image, dtype=np.float32) / 255.0
    batch_tensor = np.expand_dims(img_array, axis=0)
    return batch_tensor, resized_image


def load_trained_model(model_path: Path = MODEL_PATH):
    """Load the saved Keras CNN model safely for inference."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. "
            "Please run 'python train_model.py' first to download CIFAR-10, train the CNN, "
            "and save the model."
        )
    try:
        import tensorflow as tf

        return tf.keras.models.load_model(model_path, compile=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to load trained model from '{model_path}': {exc}") from exc


def predict_image(model: Any, image: Image.Image) -> Dict[str, Any]:
    """Run CNN inference on a single PIL image and return structured probability results."""
    batch_tensor, preview_32 = preprocess_image(image)
    predictions = model.predict(batch_tensor, verbose=0)[0]

    probs = np.asarray(predictions, dtype=np.float64)
    probs = np.clip(probs, 0.0, 1.0)
    total = float(probs.sum())
    if total > 0:
        probs = probs / total

    sorted_indices = np.argsort(probs)[::-1]
    best_idx = int(sorted_indices[0])

    top_3 = [
        {
            "rank": rank + 1,
            "class_name": CLASS_NAMES[int(idx)],
            "class_index": int(idx),
            "icon": CLASS_ICONS[CLASS_NAMES[int(idx)]],
            "probability": float(probs[int(idx)] * 100.0),
        }
        for rank, idx in enumerate(sorted_indices[:3])
    ]
    probabilities = {CLASS_NAMES[i]: float(probs[i] * 100.0) for i in range(NUM_CLASSES)}

    return {
        "predicted_class": CLASS_NAMES[best_idx],
        "predicted_index": best_idx,
        "icon": CLASS_ICONS[CLASS_NAMES[best_idx]],
        "confidence": float(probs[best_idx] * 100.0),
        "top_3": top_3,
        "probabilities": probabilities,
        "raw_probabilities": [float(p) for p in probs],
        "preprocessed_image": preview_32,
    }


def load_json_file(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def get_model_metrics() -> Optional[Dict[str, Any]]:
    return load_json_file(RESULTS_METRICS_PATH) or load_json_file(METRICS_PATH)


def get_training_history() -> Optional[Dict[str, Any]]:
    return load_json_file(HISTORY_PATH)


def get_dataset_info() -> Optional[Dict[str, Any]]:
    return load_json_file(DATASET_INFO_PATH)


def get_sample_input_images() -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    if not SAMPLE_INPUTS_DIR.exists():
        return samples
    for file_path in sorted(SAMPLE_INPUTS_DIR.glob("*.png")):
        label_guess = file_path.stem.replace("_sample", "").replace("_", " ").title()
        matched_class = label_guess if label_guess in CLASS_NAMES else "Sample"
        samples.append(
            {
                "path": file_path,
                "name": file_path.name,
                "label": matched_class,
                "icon": CLASS_ICONS.get(matched_class, "🖼️"),
            }
        )
    return samples


def get_model_file_size_mb() -> Optional[float]:
    if not MODEL_PATH.exists():
        return None
    return round(os.path.getsize(MODEL_PATH) / (1024 * 1024), 2)
