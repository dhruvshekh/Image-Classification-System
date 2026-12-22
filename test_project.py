"""
Automated test suite for the AI-Based Image Classification System.

Tests:
1. Required project files and folders exist
2. Dataset archive and metadata load cleanly
3. Trained CNN model loads cleanly
4. All 10 CIFAR-10 class labels are valid
5. Image preprocessing handles RGB, RGBA, and Grayscale images
6. Corrupted / invalid images raise ValueError safely
7. Prediction output shape, keys, and probability normalization (sum == 1.0)
8. Prediction runs successfully on built-in sample images
9. Streamlit app starts cleanly and responds HTTP 200 on /_stcore/health

Usage:
    python test_project.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import unittest
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

import model_utils as mu

BASE_DIR = Path(__file__).resolve().parent


class TestImageClassificationProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Ensure writable Keras cache when running in sandboxed environments
        cls.model = mu.load_trained_model(mu.MODEL_PATH)

    def test_01_required_files_exist(self):
        required = [
            "app.py",
            "train_model.py",
            "model_utils.py",
            "evaluate_model.py",
            "generate_report.py",
            "test_project.py",
            "capture_screenshots.py",
            "requirements.txt",
            "README.md",
            "report.md",
            ".gitignore",
            "dataset/cifar10_data.npz",
            "dataset/dataset_info.json",
            "dataset/README.md",
            "models/image_classifier.keras",
            "models/training_history.json",
            "results/evaluation_metrics.json",
            "results/confusion_matrix.png",
            "results/training_curves.png",
            "results/Image_Classification_Project_Report.pdf",
        ]
        missing = [rel for rel in required if not (BASE_DIR / rel).exists()]
        self.assertEqual(missing, [], f"Missing required files: {missing}")

    def test_02_class_labels(self):
        expected = [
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
        self.assertEqual(mu.CLASS_NAMES, expected)
        self.assertEqual(len(mu.CLASS_NAMES), 10)
        self.assertEqual(mu.NUM_CLASSES, 10)

    def test_03_dataset_loading_and_metadata(self):
        self.assertTrue(mu.DATASET_NPZ_PATH.exists())
        data = np.load(mu.DATASET_NPZ_PATH)
        self.assertEqual(data["x_train"].shape, (50000, 32, 32, 3))
        self.assertEqual(data["x_test"].shape, (10000, 32, 32, 3))
        self.assertEqual(len(data["y_train"].flatten()), 50000)
        self.assertEqual(len(data["y_test"].flatten()), 10000)

        with open(mu.DATASET_INFO_PATH, "r", encoding="utf-8") as f:
            info = json.load(f)
        self.assertEqual(info["total_images"], 60000)
        self.assertEqual(info["num_classes"], 10)

    def test_04_model_loaded_and_output_shape(self):
        self.assertIsNotNone(self.model)
        dummy = np.zeros((1, 32, 32, 3), dtype=np.float32)
        out = self.model.predict(dummy, verbose=0)
        self.assertEqual(out.shape, (1, 10))
        self.assertAlmostEqual(float(np.sum(out[0])), 1.0, places=4)

    def test_05_preprocess_rgb_image(self):
        rgb = Image.new("RGB", (128, 96), (30, 120, 210))
        tensor, preview = mu.preprocess_image(rgb)
        self.assertEqual(tensor.shape, (1, 32, 32, 3))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertGreaterEqual(float(tensor.min()), 0.0)
        self.assertLessEqual(float(tensor.max()), 1.0)
        self.assertEqual(preview.size, (32, 32))
        self.assertEqual(preview.mode, "RGB")

    def test_06_preprocess_rgba_image(self):
        rgba = Image.new("RGBA", (64, 64), (255, 0, 0, 128))
        tensor, preview = mu.preprocess_image(rgba)
        self.assertEqual(tensor.shape, (1, 32, 32, 3))
        self.assertEqual(preview.mode, "RGB")
        self.assertTrue(np.isfinite(tensor).all())

    def test_07_preprocess_grayscale_image(self):
        gray = Image.new("L", (80, 80), 180)
        tensor, preview = mu.preprocess_image(gray)
        self.assertEqual(tensor.shape, (1, 32, 32, 3))
        self.assertEqual(preview.mode, "RGB")
        self.assertGreaterEqual(float(tensor.min()), 0.0)
        self.assertLessEqual(float(tensor.max()), 1.0)

    def test_08_corrupted_image_handling(self):
        with self.assertRaises(ValueError):
            mu.load_image_safely(b"this-is-definitely-not-a-valid-image")

    def test_09_prediction_probabilities_and_top3(self):
        samples = mu.get_sample_input_images()
        self.assertGreaterEqual(len(samples), 1)
        img = mu.load_image_safely(samples[0]["path"])
        result = mu.predict_image(self.model, img)

        self.assertIn(result["predicted_class"], mu.CLASS_NAMES)
        self.assertEqual(len(result["probabilities"]), 10)
        self.assertEqual(len(result["raw_probabilities"]), 10)
        self.assertEqual(len(result["top_3"]), 3)
        self.assertAlmostEqual(sum(result["raw_probabilities"]), 1.0, places=4)
        self.assertAlmostEqual(sum(result["probabilities"].values()), 100.0, places=2)
        for p in result["raw_probabilities"]:
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)

        # Ensure top_3 is sorted descending
        top_probs = [item["probability"] for item in result["top_3"]]
        self.assertEqual(top_probs, sorted(top_probs, reverse=True))

    def test_10_streamlit_startup_health(self):
        port = 8519
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(BASE_DIR / "app.py"),
                "--server.port",
                str(port),
                "--server.headless",
                "true",
                "--browser.gatherUsageStats",
                "false",
            ],
            cwd=str(BASE_DIR),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        healthy = False
        try:
            deadline = time.time() + 30.0
            while time.time() < deadline:
                if proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(
                        f"http://localhost:{port}/_stcore/health", timeout=2
                    ) as resp:
                        if resp.status == 200:
                            body = resp.read().decode("utf-8", errors="ignore").strip()
                            healthy = body.lower() == "ok" or resp.status == 200
                            break
                except Exception:
                    time.sleep(0.5)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
        self.assertTrue(healthy, "Streamlit app failed to respond healthy on /_stcore/health")


if __name__ == "__main__":
    unittest.main(verbosity=2)
