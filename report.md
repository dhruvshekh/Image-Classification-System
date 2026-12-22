# IMAGE CLASSIFICATION SYSTEM USING CONVOLUTIONAL NEURAL NETWORK (CNN) AND CIFAR-10

## 1. Cover Page Information
- **Project Title**: Image Classification System Using CNN and CIFAR-10
- **Domain**: Deep Learning (DL) & Computer Vision
- **Technology Stack**: Python 3.14, TensorFlow 2.22.0 / Keras, CIFAR-10, Streamlit 1.68.0, NumPy, Pandas, Matplotlib, Pillow, scikit-learn, ReportLab
- **Submitted By**: [Student Name] | Roll No.: [Your Roll Number]
- **Department / Semester**: [Department Name / Semester & Academic Year]

---

## 2. Abstract
Image classification enables automated recognition of visual objects from digital photographs. This project presents an end-to-end **Image Classification System** built using Python, TensorFlow/Keras, a regularized 3-block Convolutional Neural Network (CNN), the official **CIFAR-10** benchmark (60,000 labeled 32×32 RGB images across 10 categories), and an interactive **Streamlit** web application. Evaluated strictly on the untouched official test set of 10,000 images, the trained model achieved an actual test accuracy of **67.18%**, test loss of **0.9338**, macro precision of **67.20%**, macro recall of **67.18%**, and macro F1-score of **66.04%**. The web interface supports JPG, JPEG, and PNG uploads (handling RGB, RGBA, Grayscale, and corrupted files safely), displays the 32×32 preprocessed model input, highlights the predicted class with its real confidence percentage, shows Top-3 predictions and a 10-class probability chart, and maintains session prediction history.

---

## 3. Introduction
Deep Learning has revolutionized computer vision by allowing neural networks to learn visual features directly from raw pixel data rather than relying on manually engineered rules. Convolutional Neural Networks (CNNs) use spatial filters, non-linear activations, normalization, and pooling layers to detect low-level edges and textures in early layers and high-level object shapes in deeper layers. This project demonstrates a complete CNN pipeline applied to the classic 10-class CIFAR-10 dataset, wrapped in a user-friendly Streamlit dashboard.

---

## 4. Problem Statement
Manual sorting and tagging of digital images is slow, tedious, and error-prone. Furthermore, many academic deep learning demos remain trapped inside command-line scripts without input validation, real evaluation dashboards, or clear communication of confidence and limitations. There is a need for a reliable, reproducible, browser-accessible system that trains a genuine CNN, reports actual metrics transparently, and delivers clear visual predictions.

---

## 5. Project Objectives
1. Download, store locally, normalize, and inspect the official 60,000-image CIFAR-10 dataset.
2. Design and train a regularized 3-block CNN using TensorFlow/Keras with data augmentation, Batch Normalization, MaxPooling, and Dropout.
3. Compile using Adam optimizer and Sparse Categorical Cross-Entropy loss with `EarlyStopping`, `ModelCheckpoint`, and `ReduceLROnPlateau`.
4. Evaluate strictly on the untouched 10,000-image test split (accuracy, loss, precision, recall, F1, confusion matrix).
5. Build a responsive multi-page Streamlit dashboard supporting JPG/JPEG/PNG upload, confidence scores, Top-3 bars, probability chart, and prediction history.
6. Verify code quality, preprocessing edge cases, model predictions, and app startup using `test_project.py`.
7. Document everything with real screenshots, `README.md`, `report.md`, and `results/Image_Classification_Project_Report.pdf`.

---

## 6. Existing System
Traditional approaches rely on manual human labeling or classical ML pipelines using hand-crafted descriptors (HOG, SIFT, color histograms) with SVM/k-NN classifiers. These suffer from heavy feature-engineering effort, poor adaptability to lighting/pose changes, weak scalability, and lack of transparent multi-class confidence displays.

---

## 7. Proposed System
The proposed system decouples offline training (`train_model.py`) and evaluation (`evaluate_model.py`) from online inference (`app.py`). The trained model is saved once at `models/image_classifier.keras` and cached inside Streamlit so predictions execute instantaneously without retraining. Users receive predicted class, actual Softmax confidence percentage, Top-3 progress bars, full 10-class probability chart, and session history with CSV export.

---

## 8. Technologies Used
- **Python 3.14**: Core language
- **TensorFlow 2.22.0 / Keras**: CNN design, training, evaluation, and `.keras` model saving
- **CIFAR-10 Dataset**: 60,000 labeled 32×32×3 RGB images
- **Streamlit 1.68.0**: Multi-page web UI framework
- **NumPy & Pandas**: Numerical arrays, normalization, and tabular views
- **Matplotlib**: Curves, confusion matrix, per-class chart, and app probability bar chart
- **Pillow (PIL)**: Safe decoding, EXIF fix, RGB conversion, and 32×32 resizing
- **scikit-learn**: Confusion matrix and classification report
- **ReportLab**: Automated PDF generation

---

## 9. Dataset Description
CIFAR-10 contains **60,000 RGB images** at **32×32×3** resolution evenly divided across **10 classes**:
- Training split: **50,000 images** (5,000 per class; 10% = 5,000 used for validation during training)
- Test split: **10,000 images** (1,000 per class)
- Classes: Airplane (0), Automobile (1), Bird (2), Cat (3), Deer (4), Dog (5), Frog (6), Horse (7), Ship (8), Truck (9)
- Local storage: `dataset/cifar10_data.npz` (164.99 MB), `dataset/dataset_info.json`, `dataset/dataset_manifest.csv`, and 30 sample PNGs in `dataset/samples/`.

![CIFAR-10 Samples](assets/cifar10_samples.png)

---

## 10. CNN Architecture
Total parameters: **358,218** (**357,514** trainable, **704** non-trainable).

| Stage | Layers | Output Shape | Purpose |
|---|---|---|---|
| Input | `Input(32, 32, 3)` | 32×32×3 | Normalized RGB pixel tensor |
| Augmentation | `RandomFlip`, `RandomTranslation(0.08)`, `RandomRotation(0.04)` | 32×32×3 | Training-only regularization |
| Block 1 | `Conv2D(32, 3×3, ReLU)` + `BN` + `MaxPool(2×2)` + `Dropout(0.20)` | 16×16×32 | Edges, colors, textures |
| Block 2 | `Conv2D(64, 3×3, ReLU)` + `BN` + `MaxPool(2×2)` + `Dropout(0.25)` | 8×8×64 | Shapes & local patterns |
| Block 3 | `Conv2D(128, 3×3, ReLU)` + `BN` + `MaxPool(2×2)` + `Dropout(0.35)` | 4×4×128 | High-level object parts |
| Classifier | `Flatten` → `Dense(128, ReLU)` + `BN` + `Dropout(0.45)` | 128 | Feature combination |
| Output | `Dense(10, Softmax)` | 10 | Class probabilities (sum = 1) |

![CNN Architecture](assets/cnn_architecture.png)

---

## 11. Methodology
1. Load genuine CIFAR-10 and store local archive `dataset/cifar10_data.npz` and metadata.
2. Normalize pixel values from `[0, 255]` to `[0.0, 1.0]` (`float32`).
3. Shuffle deterministically (`seed=42`) and reserve 10% of training data for validation.
4. Compile CNN with `Adam(lr=0.001)` and `sparse_categorical_crossentropy`.
5. Train with `ModelCheckpoint`, `EarlyStopping(patience=5)`, and `ReduceLROnPlateau(factor=0.5, patience=3)` (batch size 128, max 15 epochs).
6. Evaluate best saved checkpoint on the untouched 10,000-image test set (`evaluate_model.py`).
7. Deploy saved model in Streamlit (`app.py`), test automatically (`test_project.py`), and capture real screenshots.

---

## 12. System Implementation
- `model_utils.py`: Shared paths, class metadata, safe image decoder, RGB/RGBA/Grayscale preprocessing to 32×32, model loader, and prediction formatter.
- `train_model.py`: Dataset download/archival, CNN training, history saving, and plot generation.
- `evaluate_model.py`: Standalone evaluation exporting metrics, classification report CSV/TXT, confusion matrix CSV/PNG, and 4-panel curves into `results/`.
- `app.py`: Multi-page Streamlit web dashboard with upload, explicit Predict/Reset buttons, Top-3 bars, 10-class probability chart, session history, dataset explorer, and model performance view.
- `test_project.py`: Automated unittest suite checking files, dataset, model, preprocessing, error handling, probability normalization, and Streamlit startup health.
- `capture_screenshots.py`: Headless Chrome CDP script capturing genuine application screenshots.
- `generate_report.py`: Compiles all real metrics, charts, and screenshots into `results/Image_Classification_Project_Report.pdf`.

---

## 13. Application Screenshots
Genuine screenshots captured from the live running Streamlit application:
- `screenshots/dashboard.png` — Home page and KPI dashboard
- `screenshots/upload.png` — Image upload and preview screen
- `screenshots/prediction.png` — Predicted category, confidence, and Top-3 bars
- `screenshots/probability_chart.png` — 10-class probability distribution chart
- `screenshots/performance.png` — Model performance and evaluation dashboard
- `screenshots/about.png` — About Model & Project page

---

## 14. Training Performance
- **Hardware**: CPU (TensorFlow 2.22.0)
- **Batch Size**: 128 | **Validation Split**: 10%
- **Epochs Run**: 10 (EarlyStopping triggered at Epoch 10; best weights restored from **Epoch 5**)
- **Training Time**: **504.83 seconds** (~8.4 minutes)
- **Best Validation Accuracy**: **67.32%** (val loss `0.9382`)
- **Final Saved Model**: `models/image_classifier.keras` (**4.18 MB**)

| Epoch | Train Accuracy (%) | Val Accuracy (%) | Train Loss | Val Loss |
|---:|---:|---:|---:|---:|
| 1 | 37.53 | 23.32 | 1.8355 | 2.7158 |
| 2 | 49.80 | 52.22 | 1.4046 | 1.3796 |
| 3 | 54.50 | 54.04 | 1.2678 | 1.4483 |
| 4 | 57.76 | 59.38 | 1.1858 | 1.1627 |
| 5 | 59.80 | 67.32 | 1.1315 | 0.9382 |
| 6 | 61.96 | 63.86 | 1.0760 | 1.0840 |
| 7 | 63.26 | 57.64 | 1.0378 | 1.3214 |
| 8 | 64.14 | 64.64 | 1.0158 | 1.0555 |
| 9 | 66.08 | 66.48 | 0.9646 | 1.0352 |
| 10 | 67.27 | 66.88 | 0.9340 | 0.9768 |

![Training Curves](results/training_curves.png)

---

## 15. Evaluation Metrics (Official 10,000-Image Test Set)
- **Test Accuracy**: **67.18%**
- **Test Loss**: **0.9338**
- **Macro Precision**: **67.20%** | **Macro Recall**: **67.18%** | **Macro F1-Score**: **66.04%**

| Category | Precision (%) | Recall (%) | F1-Score (%) | Test Samples |
|---|---:|---:|---:|---:|
| Airplane | 72.09 | 71.80 | 71.94 | 1000 |
| Automobile | 78.36 | 80.40 | 79.37 | 1000 |
| Bird | 71.75 | 38.10 | 49.77 | 1000 |
| Cat | 57.41 | 39.90 | 47.08 | 1000 |
| Deer | 61.52 | 57.40 | 59.39 | 1000 |
| Dog | 64.13 | 52.20 | 57.55 | 1000 |
| Frog | 61.73 | 85.00 | 71.52 | 1000 |
| Horse | 66.08 | 78.30 | 71.67 | 1000 |
| Ship | 74.82 | 84.10 | 79.19 | 1000 |
| Truck | 64.14 | 84.60 | 72.96 | 1000 |

---

## 16. Confusion Matrix
![Confusion Matrix](results/confusion_matrix.png)

The strongest classes are **Frog (85.0%)**, **Truck (84.6%)**, **Ship (84.1%)**, and **Automobile (80.4%)**. Visually similar classes with fine-grained textures such as **Bird (38.1%)** and **Cat (39.9%)** show expected confusion with Frog, Deer, and Dog at 32×32 resolution.

---

## 17. Advantages
- Fully automated, reproducible end-to-end Deep Learning workflow.
- Honest evaluation metrics with zero fabricated values.
- Instant inference inside Streamlit using model caching.
- Safe handling of RGB, RGBA, Grayscale, and corrupted image uploads.

## 18. Limitations
- Low 32×32 input resolution removes fine details from real-world high-resolution photos.
- Fixed 10 classes — unrelated objects still map to the closest CIFAR-10 category.
- Lower accuracy on visually similar animal classes (Bird, Cat, Dog, Deer).
- Session history resets when the browser refreshes.

## 19. Future Scope
- Transfer learning using MobileNetV2, ResNet50, or EfficientNet for high-resolution photos.
- Deeper VGG-style or residual CNN training on GPU for >85% CIFAR-10 accuracy.
- Grad-CAM explainability heatmaps.
- SQLite persistent prediction history and live webcam classification.

## 20. Conclusion
The **Image Classification System** successfully demonstrates a complete, tested, and documented Deep Learning application powered by a genuine TensorFlow/Keras CNN trained on CIFAR-10. It achieved **67.18% test accuracy** (test loss **0.9338**) across 10,000 unseen test images, runs smoothly in Streamlit with transparent confidence and probability visualizations, and clearly documents both its strengths and practical limitations.

## 21. References
1. Krizhevsky, A., & Hinton, G. (2009). *Learning Multiple Layers of Features from Tiny Images*. https://www.cs.toronto.edu/~kriz/cifar.html
2. Abadi, M., et al. (2015). *TensorFlow: Large-Scale Machine Learning on Heterogeneous Systems*. https://www.tensorflow.org/
3. Chollet, F., et al. (2015). *Keras Deep Learning API*. https://keras.io/
4. Streamlit Inc. *Streamlit Documentation*. https://docs.streamlit.io/
5. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, 2825–2830.
6. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
