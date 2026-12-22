"""
Training script for the AI-Based Image Classification System (CIFAR-10 CNN).

Builds a strong, CPU-friendly Convolutional Neural Network using TensorFlow/Keras:
- Built-in data augmentation (horizontal flip, translation, rotation)
- 3 convolutional blocks with Conv2D -> BatchNormalization -> MaxPooling2D -> Dropout
- Flatten -> Dense(128) -> BatchNormalization -> Dropout -> Softmax(10)
- Optimizer: Adam, Loss: sparse_categorical_crossentropy, Metric: accuracy
- Callbacks: ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

Also downloads/loads genuine CIFAR-10, saves local copy (`dataset/cifar10_data.npz`),
`dataset/dataset_info.json`, `dataset/dataset_manifest.csv`, sample PNGs,
architecture diagram, training curves, confusion matrix, and per-class accuracy chart.

Usage:
    python train_model.py
    python train_model.py --epochs 15 --batch-size 128
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models, optimizers

from model_utils import (
    ARCHITECTURE_DIAGRAM_PATH,
    CLASS_COLORS,
    CLASS_NAMES,
    CONFUSION_MATRIX_PATH,
    DATASET_DIR,
    DATASET_INFO_PATH,
    DATASET_NPZ_PATH,
    DATASET_SAMPLES_DIR,
    HISTORY_PATH,
    IMAGE_SIZE,
    METRICS_PATH,
    MODEL_PATH,
    NUM_CLASSES,
    PER_CLASS_ACCURACY_PATH,
    SAMPLE_GRID_PATH,
    SAMPLE_INPUTS_DIR,
    TRAINING_CURVES_PATH,
    ensure_project_dirs,
)


def set_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def save_local_dataset_copy(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray
) -> Dict:
    """Save genuine CIFAR-10 locally as compressed NPZ, JSON metadata, CSV manifest, and sample PNGs."""
    print("[2/7] Saving local CIFAR-10 copy, metadata, manifest, and sample PNGs...")
    np.savez_compressed(
        DATASET_NPZ_PATH,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        class_names=np.array(CLASS_NAMES),
    )

    train_counts = {CLASS_NAMES[i]: int(np.sum(y_train == i)) for i in range(NUM_CLASSES)}
    test_counts = {CLASS_NAMES[i]: int(np.sum(y_test == i)) for i in range(NUM_CLASSES)}

    resampling = Image.Resampling.BICUBIC if hasattr(Image, "Resampling") else Image.BICUBIC
    saved_map = {}
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = DATASET_SAMPLES_DIR / class_name.lower()
        class_dir.mkdir(parents=True, exist_ok=True)
        indices = np.where(y_test.flatten() == class_idx)[0][:3]
        for j, img_idx in enumerate(indices):
            img = Image.fromarray(x_test[img_idx])
            rel_path = f"dataset/samples/{class_name.lower()}/{class_name.lower()}_{j + 1}.png"
            img.save(class_dir / f"{class_name.lower()}_{j + 1}.png")
            saved_map[("test", int(img_idx))] = rel_path
            if j == 0:
                upscaled = img.resize((160, 160), resample=resampling)
                upscaled.save(SAMPLE_INPUTS_DIR / f"{class_name.lower()}_sample.png")

    manifest_path = DATASET_DIR / "dataset_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "archive_index", "class_id", "class_name", "source_file"])
        for i, c in enumerate(y_train.flatten()):
            w.writerow(["train", i, int(c), CLASS_NAMES[int(c)], "dataset/cifar10_data.npz"])
        for i, c in enumerate(y_test.flatten()):
            w.writerow(
                [
                    "test",
                    i,
                    int(c),
                    CLASS_NAMES[int(c)],
                    saved_map.get(("test", i), "dataset/cifar10_data.npz"),
                ]
            )

    npz_size_mb = round(os.path.getsize(DATASET_NPZ_PATH) / (1024 * 1024), 2)
    info = {
        "dataset_name": "CIFAR-10",
        "source": "TensorFlow / Keras built-in dataset (https://www.cs.toronto.edu/~kriz/cifar.html)",
        "total_images": int(len(x_train) + len(x_test)),
        "train_images": int(len(x_train)),
        "test_images": int(len(x_test)),
        "image_shape": [IMAGE_SIZE[0], IMAGE_SIZE[1], 3],
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "train_class_distribution": train_counts,
        "test_class_distribution": test_counts,
        "local_archive_file": "dataset/cifar10_data.npz",
        "manifest_file": "dataset/dataset_manifest.csv",
        "local_archive_size_mb": npz_size_mb,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(DATASET_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print(f"      Saved {DATASET_NPZ_PATH.name} ({npz_size_mb} MB), manifest CSV, and 30 sample PNGs.")
    return info


def generate_sample_grid(x_train: np.ndarray, y_train: np.ndarray) -> None:
    fig, axes = plt.subplots(NUM_CLASSES, 6, figsize=(8.5, 11.5))
    fig.patch.set_facecolor("#FFFFFF")
    y_flat = y_train.flatten()
    for row, class_name in enumerate(CLASS_NAMES):
        idxs = np.where(y_flat == row)[0][:6]
        for col, idx in enumerate(idxs):
            ax = axes[row, col]
            ax.imshow(x_train[idx])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#E2E8F0")
                spine.set_linewidth(0.8)
            if col == 0:
                ax.set_ylabel(
                    class_name,
                    rotation=0,
                    labelpad=48,
                    va="center",
                    ha="right",
                    fontsize=10,
                    fontweight="bold",
                    color="#1E293B",
                )
    fig.suptitle(
        "CIFAR-10 Dataset Samples (32×32 RGB, 6 Examples per Class)",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        y=0.992,
    )
    plt.tight_layout(rect=[0.08, 0.0, 1.0, 0.975])
    fig.savefig(SAMPLE_GRID_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)


def generate_architecture_diagram() -> None:
    blocks = [
        ("Input\nImage", "32×32×3\nRGB", "#E0E7FF", "#3730A3"),
        ("Augment\nLayer", "Flip, Rotate\n& Shift", "#EDE9FE", "#5B21B6"),
        ("Conv Block 1", "Conv(32)\nBN + ReLU\nPool + Drop", "#DBEAFE", "#1D4ED8"),
        ("Conv Block 2", "Conv(64)\nBN + ReLU\nPool + Drop", "#CFFAFE", "#0E7490"),
        ("Conv Block 3", "Conv(128)\nBN + ReLU\nPool + Drop", "#D1FAE5", "#047857"),
        ("Flatten &\nDense", "Dense(128)\nBN + ReLU\nDropout 0.45", "#FEF3C7", "#B45309"),
        ("Softmax\nOutput", "10 Classes\nProbabilities", "#FCE7F3", "#BE185D"),
    ]
    fig, ax = plt.subplots(figsize=(12.5, 3.3))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, len(blocks) * 1.8)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    for i, (title, detail, bg, fg) in enumerate(blocks):
        x, y, w, h = i * 1.8 + 0.15, 0.65, 1.4, 1.8
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=1.8,
            edgecolor=fg,
            facecolor=bg,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=fg)
        ax.text(x + w / 2, y + h * 0.30, detail, ha="center", va="center", fontsize=8, color="#334155", linespacing=1.35)
        if i < len(blocks) - 1:
            ax.annotate(
                "",
                xy=(x + w + 0.25, y + h / 2),
                xytext=(x + w + 0.04, y + h / 2),
                arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=1.8),
            )

    ax.text(
        len(blocks) * 0.9,
        2.85,
        "Convolutional Neural Network (CNN) Architecture for CIFAR-10 Classification",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        len(blocks) * 0.9,
        0.25,
        "Spatial size:  32×32  →  16×16  →  8×8  →  4×4   |   Channels:  3  →  32  →  64  →  128",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#475569",
    )
    plt.tight_layout()
    fig.savefig(ARCHITECTURE_DIAGRAM_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_cnn_model() -> tf.keras.Model:
    """
    Build a fast, accurate 3-block CNN tailored for 32x32 CIFAR-10 images.
    Single-conv-per-block with BatchNorm and Dropout runs ~3x faster on CPU
    while still learning strong hierarchical visual features.
    """
    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomTranslation(0.08, 0.08),
            layers.RandomRotation(0.04),
        ],
        name="data_augmentation",
    )

    model = models.Sequential(
        [
            layers.Input(shape=(32, 32, 3), name="input_image"),
            data_augmentation,
            # Block 1: edges & colors
            layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1"),
            layers.BatchNormalization(name="bn1"),
            layers.MaxPooling2D((2, 2), name="pool1"),
            layers.Dropout(0.20, name="drop1"),
            # Block 2: shapes & textures
            layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2"),
            layers.BatchNormalization(name="bn2"),
            layers.MaxPooling2D((2, 2), name="pool2"),
            layers.Dropout(0.25, name="drop2"),
            # Block 3: high-level object parts
            layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="conv3"),
            layers.BatchNormalization(name="bn3"),
            layers.MaxPooling2D((2, 2), name="pool3"),
            layers.Dropout(0.35, name="drop3"),
            # Classifier head
            layers.Flatten(name="flatten"),
            layers.Dense(128, activation="relu", name="dense1"),
            layers.BatchNormalization(name="bn_dense"),
            layers.Dropout(0.45, name="drop_dense"),
            layers.Dense(NUM_CLASSES, activation="softmax", name="output_probabilities"),
        ],
        name="cifar10_cnn",
    )
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_training_curves(history_dict: Dict[str, List[float]]) -> None:
    epochs = list(range(1, len(history_dict["accuracy"]) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    fig.patch.set_facecolor("#FFFFFF")

    ax1.plot(epochs, [a * 100 for a in history_dict["accuracy"]], color="#2563EB", lw=2.3, marker="o", markersize=4, label="Training Accuracy")
    ax1.plot(epochs, [a * 100 for a in history_dict["val_accuracy"]], color="#059669", lw=2.3, marker="s", markersize=4, label="Validation Accuracy")
    ax1.set_title("Model Accuracy per Epoch", fontsize=12, fontweight="bold", color="#0F172A")
    ax1.set_xlabel("Epoch", fontsize=10, color="#334155")
    ax1.set_ylabel("Accuracy (%)", fontsize=10, color="#334155")
    ax1.grid(True, linestyle="--", alpha=0.4, color="#94A3B8")
    ax1.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
    ax1.set_facecolor("#F8FAFC")

    ax2.plot(epochs, history_dict["loss"], color="#DC2626", lw=2.3, marker="o", markersize=4, label="Training Loss")
    ax2.plot(epochs, history_dict["val_loss"], color="#D97706", lw=2.3, marker="s", markersize=4, label="Validation Loss")
    ax2.set_title("Model Loss per Epoch", fontsize=12, fontweight="bold", color="#0F172A")
    ax2.set_xlabel("Epoch", fontsize=10, color="#334155")
    ax2.set_ylabel("Sparse Categorical Cross-Entropy Loss", fontsize=10, color="#334155")
    ax2.grid(True, linestyle="--", alpha=0.4, color="#94A3B8")
    ax2.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
    ax2.set_facecolor("#F8FAFC")

    fig.suptitle("CNN Training & Validation Curves (CIFAR-10)", fontsize=13.5, fontweight="bold", color="#0F172A", y=1.01)
    plt.tight_layout()
    fig.savefig(TRAINING_CURVES_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 7.8))
    fig.patch.set_facecolor("#FFFFFF")
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Number of Test Images", fontsize=9.5, color="#334155")

    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right", fontsize=9.5, color="#1E293B")
    ax.set_yticklabels(CLASS_NAMES, fontsize=9.5, color="#1E293B")

    thresh = cm.max() / 2.0
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            val = int(cm[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold" if i == j else "normal",
                color="white" if val > thresh else "#1E293B",
            )
    ax.set_title("Confusion Matrix — CIFAR-10 Test Set (10,000 Images)", fontsize=12.5, fontweight="bold", color="#0F172A", pad=14)
    ax.set_ylabel("True Category", fontsize=10.5, fontweight="bold", color="#334155")
    ax.set_xlabel("Predicted Category", fontsize=10.5, fontweight="bold", color="#334155")
    plt.tight_layout()
    fig.savefig(CONFUSION_MATRIX_PATH, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_accuracy(per_class_acc: Dict[str, float], overall_acc: float) -> None:
    names = list(per_class_acc.keys())
    values = [per_class_acc[n] for n in names]
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    bars = ax.barh(names, values, color=CLASS_COLORS, height=0.66, edgecolor="none")
    ax.axvline(overall_acc, color="#DC2626", linestyle="--", linewidth=1.8, label=f"Overall Test Accuracy: {overall_acc:.2f}%")
    for bar, val in zip(bars, values):
        ax.text(min(val + 1.0, 99.0), bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=9, fontweight="bold", color="#1E293B")

    ax.set_xlim(0, 108)
    ax.invert_yaxis()
    ax.set_xlabel("Test Accuracy (%)", fontsize=10, color="#334155")
    ax.set_title("Per-Class Test Accuracy on CIFAR-10", fontsize=12.5, fontweight="bold", color="#0F172A", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.45, color="#94A3B8")
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    plt.tight_layout()
    fig.savefig(PER_CLASS_ACCURACY_PATH, dpi=170, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CIFAR-10 CNN image classifier.")
    parser.add_argument("--epochs", type=int, default=15, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size.")
    parser.add_argument("--validation-split", type=float, default=0.1, help="Fraction for validation split.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seeds(args.seed)
    ensure_project_dirs()

    print("=" * 68)
    print("  AI-BASED IMAGE CLASSIFICATION SYSTEM — CNN TRAINING PIPELINE")
    print("=" * 68)
    print(f"TensorFlow version : {tf.__version__}")
    gpus = tf.config.list_physical_devices("GPU")
    print(f"Hardware device    : {'GPU (' + str(len(gpus)) + ')' if gpus else 'CPU'}")
    print(f"Max epochs         : {args.epochs} | Batch size: {args.batch_size}")
    print("-" * 68)

    if DATASET_NPZ_PATH.exists():
        print(f"[1/7] Loading CIFAR-10 from local archive {DATASET_NPZ_PATH.name}...")
        data = np.load(DATASET_NPZ_PATH)
        x_train_raw = data["x_train"]
        y_train = data["y_train"].flatten()
        x_test_raw = data["x_test"]
        y_test = data["y_test"].flatten()
    else:
        print("[1/7] Downloading genuine CIFAR-10 dataset via Keras...")
        (x_train_raw, y_train), (x_test_raw, y_test) = tf.keras.datasets.cifar10.load_data()
        y_train = y_train.flatten()
        y_test = y_test.flatten()
    print(f"      Loaded {len(x_train_raw):,} train and {len(x_test_raw):,} test images.")

    save_local_dataset_copy(x_train_raw, y_train, x_test_raw, y_test)
    generate_sample_grid(x_train_raw, y_train)
    generate_architecture_diagram()

    print("[3/7] Normalizing images from [0, 255] to [0.0, 1.0]...")
    x_train = x_train_raw.astype("float32") / 255.0
    x_test = x_test_raw.astype("float32") / 255.0

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(x_train))
    x_train = x_train[perm]
    y_train = y_train[perm]

    print("[4/7] Building 3-block CNN model...")
    model = build_cnn_model()
    model.summary()
    total_params = int(model.count_params())

    print(f"[5/7] Training CNN for up to {args.epochs} epochs...")
    cb_list = [
        callbacks.ModelCheckpoint(filepath=str(MODEL_PATH), monitor="val_accuracy", mode="max", save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=5, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1),
    ]

    start_time = time.time()
    history = model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        callbacks=cb_list,
        verbose=2,
    )
    training_seconds = round(time.time() - start_time, 2)

    best_model = tf.keras.models.load_model(MODEL_PATH)

    print("[6/7] Evaluating best saved model on 10,000 test images...")
    test_loss, test_accuracy = best_model.evaluate(x_test, y_test, batch_size=128, verbose=0)
    y_pred_probs = best_model.predict(x_test, batch_size=128, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    cm = confusion_matrix(y_test, y_pred)
    report_dict = classification_report(y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    per_class_acc = {
        CLASS_NAMES[i]: round((int(cm[i, i]) / int(cm[i].sum())) * 100.0, 2) for i in range(NUM_CLASSES)
    }

    print("[7/7] Saving training history, evaluation metrics, and plots...")
    history_clean: Dict[str, List[float]] = {k: [float(v) for v in vs] for k, vs in history.history.items()}
    epochs_ran = len(history_clean["accuracy"])
    best_val_idx = int(np.argmax(history_clean["val_accuracy"]))

    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history_clean, f, indent=2)

    model_size_mb = round(os.path.getsize(MODEL_PATH) / (1024 * 1024), 2)
    metrics_payload = {
        "model_file": "models/image_classifier.keras",
        "model_size_mb": model_size_mb,
        "tensorflow_version": tf.__version__,
        "hardware": "GPU" if gpus else "CPU",
        "total_parameters": total_params,
        "epochs_requested": args.epochs,
        "epochs_completed": epochs_ran,
        "best_epoch": best_val_idx + 1,
        "batch_size": args.batch_size,
        "validation_split": args.validation_split,
        "training_time_seconds": training_seconds,
        "final_train_accuracy": round(history_clean["accuracy"][best_val_idx] * 100.0, 2),
        "final_train_loss": round(history_clean["loss"][best_val_idx], 4),
        "best_val_accuracy": round(history_clean["val_accuracy"][best_val_idx] * 100.0, 2),
        "best_val_loss": round(history_clean["val_loss"][best_val_idx], 4),
        "test_accuracy": round(float(test_accuracy) * 100.0, 2),
        "test_loss": round(float(test_loss), 4),
        "test_samples": int(len(x_test)),
        "per_class_accuracy": per_class_acc,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    plot_training_curves(history_clean)
    plot_confusion_matrix(cm)
    plot_per_class_accuracy(per_class_acc, metrics_payload["test_accuracy"])

    print("=" * 68)
    print("  TRAINING COMPLETE!")
    print(f"  Best Epoch        : {metrics_payload['best_epoch']} / {epochs_ran}")
    print(f"  Best Val Accuracy : {metrics_payload['best_val_accuracy']:.2f}%")
    print(f"  Test Accuracy     : {metrics_payload['test_accuracy']:.2f}%")
    print(f"  Test Loss         : {metrics_payload['test_loss']:.4f}")
    print(f"  Training Time     : {training_seconds:.1f} sec")
    print(f"  Saved Model       : {MODEL_PATH} ({model_size_mb} MB)")
    print("=" * 68)


if __name__ == "__main__":
    main()
