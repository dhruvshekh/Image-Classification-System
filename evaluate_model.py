"""
Standalone model evaluation script for the AI-Based Image Classification System.

Loads the already-trained CNN model (`models/image_classifier.keras`) and evaluates it
on the official untouched 10,000-image CIFAR-10 test set from `dataset/cifar10_data.npz`
(or auto-downloads CIFAR-10 if the local archive is missing).

Saves real evaluation outputs inside `results/`:
- evaluation_metrics.json
- classification_report.csv
- classification_report.txt
- confusion_matrix.png
- per_class_accuracy.png
- training_curves.png (from models/training_history.json)
- training_accuracy_loss.png (4-panel separate Train Acc / Val Acc / Train Loss / Val Loss)

Usage:
    python evaluate_model.py
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf

from model_utils import (
    BASE_DIR,
    CLASS_COLORS,
    CLASS_NAMES,
    CONFUSION_MATRIX_PATH,
    DATASET_NPZ_PATH,
    HISTORY_PATH,
    METRICS_PATH,
    MODEL_PATH,
    NUM_CLASSES,
    PER_CLASS_ACCURACY_PATH,
    TRAINING_CURVES_PATH,
)

RESULTS_DIR = BASE_DIR / "results"


def load_test_data():
    """Load the official 10,000-image CIFAR-10 test split normalized to [0, 1]."""
    if DATASET_NPZ_PATH.exists():
        data = np.load(DATASET_NPZ_PATH)
        x_test = data["x_test"]
        y_test = data["y_test"].flatten()
    else:
        (_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        y_test = y_test.flatten()
    return x_test.astype("float32") / 255.0, y_test


def plot_four_panel_curves(history_dict: dict, out_path: Path) -> None:
    """Save 4 separate subplots: Train Accuracy, Val Accuracy, Train Loss, Val Loss."""
    epochs = list(range(1, len(history_dict["accuracy"]) + 1))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    fig.patch.set_facecolor("#FFFFFF")

    panels = [
        (axes[0, 0], [v * 100 for v in history_dict["accuracy"]], "Training Accuracy (%)", "#2563EB", "Accuracy (%)"),
        (axes[0, 1], [v * 100 for v in history_dict["val_accuracy"]], "Validation Accuracy (%)", "#059669", "Accuracy (%)"),
        (axes[1, 0], history_dict["loss"], "Training Loss", "#DC2626", "Cross-Entropy Loss"),
        (axes[1, 1], history_dict["val_loss"], "Validation Loss", "#D97706", "Cross-Entropy Loss"),
    ]
    for ax, values, title, color, ylabel in panels:
        ax.plot(epochs, values, color=color, lw=2.3, marker="o", markersize=4.5)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0F172A")
        ax.set_xlabel("Epoch", fontsize=9.5, color="#334155")
        ax.set_ylabel(ylabel, fontsize=9.5, color="#334155")
        ax.grid(True, linestyle="--", alpha=0.4, color="#94A3B8")
        ax.set_facecolor("#F8FAFC")

    fig.suptitle(
        "CIFAR-10 CNN — Individual Training & Validation Metrics",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run 'python train_model.py' first."
        )

    print(f"Loading model from: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    print("Loading official 10,000-image CIFAR-10 test set...")
    x_test, y_test = load_test_data()

    print("Evaluating model on test set...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, batch_size=128, verbose=0)
    y_pred_probs = model.predict(x_test, batch_size=128, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    cm = confusion_matrix(y_test, y_pred)
    report_dict = classification_report(
        y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    report_txt = classification_report(
        y_test, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0
    )

    per_class_acc = {
        CLASS_NAMES[i]: round((int(cm[i, i]) / int(cm[i].sum())) * 100.0, 2)
        for i in range(NUM_CLASSES)
    }

    # Save classification report text & CSV
    (RESULTS_DIR / "classification_report.txt").write_text(report_txt, encoding="utf-8")
    df_rows = []
    for cname in CLASS_NAMES:
        r = report_dict[cname]
        df_rows.append(
            {
                "class_name": cname,
                "precision_pct": round(r["precision"] * 100, 2),
                "recall_pct": round(r["recall"] * 100, 2),
                "f1_score_pct": round(r["f1-score"] * 100, 2),
                "accuracy_pct": per_class_acc[cname],
                "support": int(r["support"]),
            }
        )
    pd.DataFrame(df_rows).to_csv(RESULTS_DIR / "classification_report.csv", index=False)

    # Save confusion matrix CSV
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        RESULTS_DIR / "confusion_matrix.csv"
    )

    # Build/merge metrics JSON
    existing = {}
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            existing = json.load(f)

    results_metrics = {
        **existing,
        "model_file": "models/image_classifier.keras",
        "model_size_mb": round(os.path.getsize(MODEL_PATH) / (1024 * 1024), 2),
        "total_parameters": int(model.count_params()),
        "test_samples": int(len(x_test)),
        "test_accuracy": round(float(test_accuracy) * 100.0, 2),
        "test_loss": round(float(test_loss), 4),
        "macro_precision_pct": round(report_dict["macro avg"]["precision"] * 100.0, 2),
        "macro_recall_pct": round(report_dict["macro avg"]["recall"] * 100.0, 2),
        "macro_f1_pct": round(report_dict["macro avg"]["f1-score"] * 100.0, 2),
        "weighted_precision_pct": round(report_dict["weighted avg"]["precision"] * 100.0, 2),
        "weighted_recall_pct": round(report_dict["weighted avg"]["recall"] * 100.0, 2),
        "weighted_f1_pct": round(report_dict["weighted avg"]["f1-score"] * 100.0, 2),
        "per_class_accuracy": per_class_acc,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    with open(RESULTS_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results_metrics, f, indent=2)

    # Copy existing plots into results/ and generate 4-panel curve plot
    for src, dst_name in (
        (TRAINING_CURVES_PATH, "training_curves.png"),
        (CONFUSION_MATRIX_PATH, "confusion_matrix.png"),
        (PER_CLASS_ACCURACY_PATH, "per_class_accuracy.png"),
    ):
        if src.exists():
            shutil.copy2(src, RESULTS_DIR / dst_name)

    if HISTORY_PATH.exists():
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            hist = json.load(f)
        plot_four_panel_curves(hist, RESULTS_DIR / "training_accuracy_loss.png")
        shutil.copy2(HISTORY_PATH, RESULTS_DIR / "training_history.json")

    print("=" * 64)
    print("  EVALUATION COMPLETE (results/ updated)")
    print(f"  Test Accuracy      : {results_metrics['test_accuracy']:.2f}%")
    print(f"  Test Loss          : {results_metrics['test_loss']:.4f}")
    print(f"  Macro Precision    : {results_metrics['macro_precision_pct']:.2f}%")
    print(f"  Macro Recall       : {results_metrics['macro_recall_pct']:.2f}%")
    print(f"  Macro F1-Score     : {results_metrics['macro_f1_pct']:.2f}%")
    print("=" * 64)
    print(report_txt)


if __name__ == "__main__":
    main()
