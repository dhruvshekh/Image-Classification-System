# 🧠 AI-Based Image Classification System (CNN & CIFAR-10)

An end-to-end Deep Learning college project that classifies uploaded images into **10 object categories** using a genuine Convolutional Neural Network (CNN) trained on the official **CIFAR-10 dataset**, deployed through a modern, responsive **Streamlit** web dashboard.

![CNN Architecture](assets/cnn_architecture.png)

---

## ✨ Key Features

- **Genuine Trained CNN Model**: Built from scratch with TensorFlow/Keras (3 convolutional blocks, Batch Normalization, MaxPooling, Dropout, Data Augmentation, Dense(128), Softmax(10)) — saved as `models/image_classifier.keras` (no fake predictions, no retraining on startup).
- **Modern Multi-Page Streamlit Dashboard**:
  - **🏠 Home**: Hero banner, real KPI cards (test accuracy, test loss, dataset count, model size), category overview, and 32×32 limitation notice.
  - **🔍 Classify Image**: Drag-and-drop **JPG, JPEG, PNG** upload (or 1-click CIFAR-10 test samples), preview, explicit **Predict Image** and **Clear / Reset** buttons, exact 32×32 preprocessed input preview, prominent predicted category & confidence badge, **Top-3 progress bars**, and **10-class probability bar chart**.
  - **📊 Model Performance**: Real test accuracy/loss, training & validation curves, confusion matrix, per-class accuracy chart, classification report table, and epoch-by-epoch log.
  - **🕘 Prediction History**: Session-based log with thumbnails, average confidence, clear history button, and CSV export.
  - **🗂️ Dataset Explorer**: CIFAR-10 sample montage and interactive local sample viewer.
  - **⚙️ How CNN Works**: Plain-English pipeline walkthrough and CNN architecture diagram.
  - **ℹ️ About Model & Project**: Objectives, technology stack, honest limitations, and future scope.
- **Robust Input Handling**: Safely processes RGB, RGBA (transparency flattened onto white), Grayscale (`L`), EXIF-rotated photos, corrupted files, and missing model files.
- **Complete Evaluation & Automated Tests**: Standalone `evaluate_model.py`, `test_project.py` (10 automated checks), `capture_screenshots.py`, and `generate_report.py`.

---

## 📊 Actual Model Results (CIFAR-10 Test Set)

All values below come directly from evaluating `models/image_classifier.keras` on the untouched official **10,000-image CIFAR-10 test split** (`results/evaluation_metrics.json`):

| Metric | Actual Value |
|---|---|
| **Test Accuracy** | **67.18%** |
| **Test Loss** | **0.9338** |
| **Best Validation Accuracy** | **67.32%** (Epoch 5 / 10, EarlyStopping) |
| **Macro Precision** | **67.20%** |
| **Macro Recall** | **67.18%** |
| **Macro F1-Score** | **66.04%** |
| **Total Parameters** | **358,218** (357,514 trainable) |
| **Saved Model Size** | **4.18 MB** |
| **Training Time** | **504.8 sec** (CPU, batch size 128) |

| Category | Precision (%) | Recall (%) | F1-Score (%) | Accuracy (%) |
|---|---:|---:|---:|---:|
| Airplane | 72.09 | 71.80 | 71.94 | 71.80 |
| Automobile | 78.36 | 80.40 | 79.37 | 80.40 |
| Bird | 71.75 | 38.10 | 49.77 | 38.10 |
| Cat | 57.41 | 39.90 | 47.08 | 39.90 |
| Deer | 61.52 | 57.40 | 59.39 | 57.40 |
| Dog | 64.13 | 52.20 | 57.55 | 52.20 |
| Frog | 61.73 | 85.00 | 71.52 | 85.00 |
| Horse | 66.08 | 78.30 | 71.67 | 78.30 |
| Ship | 74.82 | 84.10 | 79.19 | 84.10 |
| Truck | 64.14 | 84.60 | 72.96 | 84.60 |

---

## 🛠️ Technologies Used

- **Python 3.14**
- **TensorFlow 2.22.0 / Keras** (Convolutional Neural Network)
- **CIFAR-10 Dataset** (60,000 labeled 32×32 RGB images)
- **Streamlit 1.68.0** (Web dashboard)
- **NumPy, Pandas, Matplotlib, Pillow (PIL), scikit-learn**
- **ReportLab** (PDF report generation)
- **websockets + Chrome DevTools Protocol** (genuine screenshot capture)

---

## 🗂️ Dataset Details

The genuine **CIFAR-10** dataset contains **60,000 color images (32×32×3 RGB)** across 10 balanced classes:
`Airplane`, `Automobile`, `Bird`, `Cat`, `Deer`, `Dog`, `Frog`, `Horse`, `Ship`, `Truck`.

- **Training Set**: 50,000 images (5,000 per class; 10% reserved for validation during training)
- **Test Set**: 10,000 images (1,000 per class)
- **Local Files**:
  - `dataset/cifar10_data.npz` — full compressed dataset archive (164.99 MB, excluded from Git by default; auto-recreated by `train_model.py`)
  - `dataset/dataset_info.json` — machine-readable metadata
  - `dataset/dataset_manifest.csv` — 60,000-row index manifest (metadata only)
  - `dataset/samples/` — 30 real test PNGs (3 per class)

---

## 🏗️ CNN Architecture

1. **Input**: `(32, 32, 3)` normalized RGB image (`[0.0, 1.0]`)
2. **Data Augmentation** *(training only)*: `RandomFlip("horizontal")`, `RandomTranslation(0.08, 0.08)`, `RandomRotation(0.04)`
3. **Block 1**: `Conv2D(32, 3×3, same, ReLU)` → `BatchNormalization` → `MaxPooling2D(2×2)` → `Dropout(0.20)`
4. **Block 2**: `Conv2D(64, 3×3, same, ReLU)` → `BatchNormalization` → `MaxPooling2D(2×2)` → `Dropout(0.25)`
5. **Block 3**: `Conv2D(128, 3×3, same, ReLU)` → `BatchNormalization` → `MaxPooling2D(2×2)` → `Dropout(0.35)`
6. **Classifier Head**: `Flatten` → `Dense(128, ReLU)` → `BatchNormalization` → `Dropout(0.45)` → `Dense(10, Softmax)`

Compiled with `Adam(lr=1e-3)` and `sparse_categorical_crossentropy`, using `ModelCheckpoint`, `EarlyStopping(patience=5)`, and `ReduceLROnPlateau(factor=0.5, patience=3)`.

---

## 📁 Project Structure

```text
Image Classification System/
├── app.py                              # Main Streamlit web application
├── model_utils.py                      # Preprocessing, model loader, prediction helpers
├── train_model.py                      # Downloads CIFAR-10, trains CNN, saves model & plots
├── evaluate_model.py                   # Evaluates saved model & writes outputs to results/
├── generate_report.py                  # Compiles PDF report (results/ & root copy)
├── test_project.py                     # Automated unit & Streamlit health tests
├── capture_screenshots.py              # Captures real screenshots via headless Chrome CDP
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── report.md                           # Full markdown project report
├── FINAL_PROJECT_STATUS.md             # Final verification summary
├── .gitignore                          # Git ignore rules
├── dataset/
│   ├── cifar10_data.npz                # Full local CIFAR-10 archive (git-ignored)
│   ├── dataset_info.json               # Dataset metadata
│   ├── dataset_manifest.csv            # 60,000-row index manifest
│   ├── README.md                       # Dataset documentation
│   └── samples/                        # 30 sample PNG images (3 per class)
├── models/
│   ├── image_classifier.keras          # Trained CNN model (4.18 MB)
│   ├── training_history.json           # Epoch-by-epoch training history
│   ├── evaluation_metrics.json         # Evaluation metrics JSON
│   ├── training_curves.png             # Accuracy & loss curves
│   ├── confusion_matrix.png            # Confusion matrix heatmap
│   └── per_class_accuracy.png          # Per-class test accuracy bar chart
├── results/
│   ├── evaluation_metrics.json         # Full evaluation metrics with macro/weighted averages
│   ├── classification_report.csv/txt   # Per-class precision, recall, F1
│   ├── confusion_matrix.csv/png        # Confusion matrix CSV & PNG
│   ├── training_curves.png             # Combined accuracy & loss curves
│   ├── training_accuracy_loss.png      # 4-panel individual metrics curves
│   ├── per_class_accuracy.png          # Per-class accuracy plot
│   └── Image_Classification_Project_Report.pdf
├── screenshots/                        # Real screenshots from live Streamlit app
└── assets/                             # CNN diagram, CIFAR-10 montage, sample inputs
```

---

## ⚙️ Installation & Execution

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Train the Model
A trained model is already saved at `models/image_classifier.keras`. To retrain from scratch:
```bash
python train_model.py --epochs 15 --batch-size 128
```

### 3. (Optional) Re-run Evaluation
```bash
python evaluate_model.py
```

### 4. Run the Streamlit Web Application
```bash
streamlit run app.py
```
Open the URL printed in your terminal (usually `http://localhost:8501`).

### 5. Run Automated Tests
```bash
python test_project.py
```

### 6. Capture Screenshots & Regenerate PDF Report
```bash
python capture_screenshots.py
python generate_report.py
```

---

## 📸 Screenshots

| Home Dashboard | Image Upload & Preview |
|---|---|
| ![Dashboard](screenshots/dashboard.png) | ![Upload](screenshots/upload.png) |

| Prediction & Top-3 Results | 10-Class Probability Chart |
|---|---|
| ![Prediction](screenshots/prediction.png) | ![Probability Chart](screenshots/probability_chart.png) |

| Model Performance | About Model & Project |
|---|---|
| ![Performance](screenshots/performance.png) | ![About](screenshots/about.png) |

---

## ⚠️ Limitations

- **32×32 Input Size**: Every uploaded image is resized to 32×32 pixels before classification, which discards fine details from modern high-resolution photographs.
- **Fixed 10 Categories**: Objects outside CIFAR-10 (e.g., laptops, fruits, people) are still assigned to the closest of the 10 known classes.
- **Moderate Accuracy on Similar Classes**: Visually similar categories (such as Cat vs. Dog or Bird vs. Frog) have lower recall (38–52%) compared to distinct vehicles (Ship 84.1%, Truck 84.6%, Automobile 80.4%).
- **Never Guaranteed Correct**: Always check the confidence percentage and Top-3 predictions.

---

## 🚀 Future Improvements

- Transfer Learning with **MobileNetV2**, **ResNet50**, or **EfficientNet** for high-resolution photos.
- **Grad-CAM** heatmaps highlighting which pixels influenced each prediction.
- Persistent **SQLite** prediction history and webcam live capture.
- Cloud deployment on **Streamlit Community Cloud** or **Hugging Face Spaces**.

---

## 🐙 Uploading to GitHub (Manual)

```bash
git init
git add .
git commit -m "Initial commit: AI-Based Image Classification System (CNN & CIFAR-10)"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```
*(Note: `dataset/cifar10_data.npz` is excluded in `.gitignore` because it exceeds GitHub's 100 MB file limit. Anyone cloning the repo gets it automatically when running `python train_model.py`.)*
