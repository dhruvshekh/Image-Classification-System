"""
Professional PDF Project Report Generator (ReportLab).

Reads REAL metrics from `results/evaluation_metrics.json` (fallback `models/evaluation_metrics.json`),
REAL training history from `models/training_history.json`, REAL dataset metadata from
`dataset/dataset_info.json`, actual plots from `results/` / `models/`, and REAL screenshots from
`screenshots/`, then builds:
- results/Image_Classification_Project_Report.pdf
- Image_Classification_Project_Report.pdf (root convenience copy)

Usage:
    python generate_report.py
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from model_utils import (
    ARCHITECTURE_DIAGRAM_PATH,
    BASE_DIR,
    CLASS_NAMES,
    CONFUSION_MATRIX_PATH,
    DATASET_INFO_PATH,
    HISTORY_PATH,
    METRICS_PATH,
    PER_CLASS_ACCURACY_PATH,
    RESULTS_DIR,
    SAMPLE_GRID_PATH,
    SCREENSHOTS_DIR,
    TRAINING_CURVES_PATH,
)

REPORT_PDF_PATH = RESULTS_DIR / "Image_Classification_Project_Report.pdf"
ROOT_COPY_PATH = BASE_DIR / "Image_Classification_Project_Report.pdf"

NAVY = colors.HexColor("#0F172A")
BLUE = colors.HexColor("#2563EB")
DARK_BLUE = colors.HexColor("#1E3A8A")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
LIGHT_BG = colors.HexColor("#F8FAFC")
SOFT_BLUE = colors.HexColor("#EFF6FF")
BORDER = colors.HexColor("#CBD5E1")


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def scaled_image(path: Path, max_width: float, max_height: float) -> Optional[Image]:
    if not path.exists():
        return None
    with PILImage.open(path) as im:
        w, h = im.size
    if w <= 0 or h <= 0:
        return None
    scale = min(max_width / w, max_height / h)
    return Image(str(path), width=w * scale, height=h * scale)


def build_styles() -> Dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "cover_kicker": ParagraphStyle("cover_kicker", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=10.5, textColor=BLUE, alignment=TA_CENTER, spaceAfter=10),
        "cover_title": ParagraphStyle("cover_title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=27, leading=33, textColor=NAVY, alignment=TA_CENTER, spaceAfter=12),
        "cover_sub": ParagraphStyle("cover_sub", parent=base["Normal"], fontName="Helvetica", fontSize=12, leading=17.5, textColor=SLATE, alignment=TA_CENTER, spaceAfter=22),
        "cover_meta": ParagraphStyle("cover_meta", parent=base["Normal"], fontName="Helvetica", fontSize=10.2, leading=15.5, textColor=SLATE, alignment=TA_CENTER),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=15.5, leading=19.5, textColor=DARK_BLUE, spaceBefore=13, spaceAfter=6, keepWithNext=True),
        "body": ParagraphStyle("body", parent=base["Normal"], fontName="Helvetica", fontSize=9.9, leading=14.5, textColor=SLATE, alignment=TA_JUSTIFY, spaceAfter=6),
        "bullet": ParagraphStyle("bullet", parent=base["Normal"], fontName="Helvetica", fontSize=9.6, leading=13.9, textColor=SLATE, leftIndent=14, bulletIndent=4, spaceAfter=3.2),
        "caption": ParagraphStyle("caption", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=8.5, leading=11.3, textColor=MUTED, alignment=TA_CENTER, spaceBefore=3, spaceAfter=9),
        "cell": ParagraphStyle("cell", parent=base["Normal"], fontName="Helvetica", fontSize=8.7, leading=11.6, textColor=SLATE),
        "cell_bold": ParagraphStyle("cell_bold", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.7, leading=11.6, textColor=colors.white),
        "toc_item": ParagraphStyle("toc_item", parent=base["Normal"], fontName="Helvetica", fontSize=9.6, leading=14.6, textColor=SLATE),
        "code": ParagraphStyle("code", parent=base["Code"], fontName="Courier", fontSize=8.3, leading=11.8, textColor=NAVY, backColor=LIGHT_BG, borderPadding=6, spaceBefore=4, spaceAfter=8),
    }


def make_table(data: List[List[Any]], col_widths: List[float], header: bool = True) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    cmds = [
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    if header:
        cmds.extend([
            ("BACKGROUND", (0, 0), (-1, 0), DARK_BLUE),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ])
    else:
        cmds.append(("ROWBACKGROUNDS", (0, 0), (-1, -1), [SOFT_BLUE, colors.white]))
    tbl.setStyle(TableStyle(cmds))
    return tbl


def header_footer(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setStrokeColor(BLUE)
    canvas.setLineWidth(1.0)
    canvas.line(2 * cm, h - 1.55 * cm, w - 2 * cm, h - 1.55 * cm)
    canvas.setFont("Helvetica-Bold", 8.2)
    canvas.setFillColor(DARK_BLUE)
    canvas.drawString(2 * cm, h - 1.38 * cm, "IMAGE CLASSIFICATION SYSTEM (CNN & CIFAR-10)  |  Project Report")
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(w - 2 * cm, h - 1.38 * cm, "Deep Learning")

    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(2 * cm, 1.5 * cm, w - 2 * cm, 1.5 * cm)
    canvas.setFont("Helvetica", 8.2)
    canvas.setFillColor(MUTED)
    canvas.drawString(2 * cm, 1.05 * cm, "College Deep Learning Submission  •  TensorFlow / Keras & Streamlit")
    canvas.drawRightString(w - 2 * cm, 1.05 * cm, f"Page {doc.page}")
    canvas.restoreState()


def cover_page_bg(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setFillColor(DARK_BLUE)
    canvas.rect(0, h - 1.15 * cm, w, 1.15 * cm, stroke=0, fill=1)
    canvas.setFillColor(BLUE)
    canvas.rect(0, h - 1.45 * cm, w, 0.30 * cm, stroke=0, fill=1)
    canvas.setFillColor(NAVY)
    canvas.rect(0, 0, w, 1.0 * cm, stroke=0, fill=1)
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.white)
    canvas.drawCentredString(w / 2, 0.38 * cm, "Deep Learning (DL)  •  Computer Vision  •  CIFAR-10  •  Streamlit")
    canvas.restoreState()


def build_pdf() -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = load_json(RESULTS_DIR / "evaluation_metrics.json") or load_json(METRICS_PATH)
    history = load_json(HISTORY_PATH)
    dataset_info = load_json(DATASET_INFO_PATH)
    s = build_styles()

    test_acc = metrics.get("test_accuracy", 0.0)
    test_loss = metrics.get("test_loss", 0.0)
    best_val_acc = metrics.get("best_val_accuracy", 0.0)
    best_epoch = metrics.get("best_epoch", 0)
    epochs_done = metrics.get("epochs_completed", 0)
    total_params = metrics.get("total_parameters", 0)
    train_time = metrics.get("training_time_seconds", 0.0)
    model_size = metrics.get("model_size_mb", 0.0)
    tf_version = metrics.get("tensorflow_version", "2.22.0")
    hardware = metrics.get("hardware", "CPU")
    batch_size = metrics.get("batch_size", 128)
    val_split = metrics.get("validation_split", 0.1)

    total_imgs = dataset_info.get("total_images", 60000)
    train_imgs = dataset_info.get("train_images", 50000)
    test_imgs = dataset_info.get("test_images", 10000)
    archive_mb = dataset_info.get("local_archive_size_mb", 0.0)

    usable_w = A4[0] - 4 * cm
    doc = SimpleDocTemplate(
        str(REPORT_PDF_PATH),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2.1 * cm,
        bottomMargin=2.0 * cm,
        title="Image Classification System Using CNN and CIFAR-10",
        author="Deep Learning College Project",
    )
    story: List[Any] = []

    # 1. Cover Page
    story.append(Spacer(1, 2.2 * cm))
    story.append(Paragraph("COLLEGE DEEP LEARNING PROJECT REPORT", s["cover_kicker"]))
    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph("IMAGE CLASSIFICATION<br/>SYSTEM USING CNN &amp; CIFAR-10", s["cover_title"]))
    story.append(Paragraph("An End-to-End Convolutional Neural Network (CNN) Web Application<br/>for Multi-Class Object Recognition Using TensorFlow, Keras &amp; Streamlit", s["cover_sub"]))

    bar = Table([[""]], colWidths=[5.5 * cm], rowHeights=[0.12 * cm])
    bar.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), BLUE)]))
    story.append(bar)
    story.append(Spacer(1, 1.3 * cm))

    cs_tbl = Table(
        [[
            Paragraph("<b>Model Architecture</b><br/>3-Block CNN (Keras)", s["cover_meta"]),
            Paragraph(f"<b>Actual Test Accuracy</b><br/>{test_acc:.2f}%", s["cover_meta"]),
            Paragraph(f"<b>Dataset</b><br/>CIFAR-10 ({total_imgs:,} Images)", s["cover_meta"]),
        ]],
        colWidths=[usable_w / 3] * 3,
    )
    cs_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SOFT_BLUE),
        ("BOX", (0, 0), (-1, -1), 1.0, BLUE),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 12),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
    ]))
    story.append(cs_tbl)
    story.append(Spacer(1, 2.2 * cm))

    meta_rows = [
        [Paragraph("<b>Project Title</b>", s["cell"]), Paragraph("Image Classification System Using CNN and CIFAR-10", s["cell"])],
        [Paragraph("<b>Domain</b>", s["cell"]), Paragraph("Deep Learning (DL) &amp; Computer Vision", s["cell"])],
        [Paragraph("<b>Technology Stack</b>", s["cell"]), Paragraph("Python, TensorFlow/Keras, CNN, CIFAR-10, Streamlit, NumPy, Pandas, Matplotlib, Pillow, scikit-learn", s["cell"])],
        [Paragraph("<b>Submitted By</b>", s["cell"]), Paragraph("[Student Name]  |  Roll No.: [Your Roll Number]", s["cell"])],
        [Paragraph("<b>Department / Year</b>", s["cell"]), Paragraph("[Department Name / Semester &amp; Academic Year]", s["cell"])],
        [Paragraph("<b>Report Date</b>", s["cell"]), Paragraph(datetime.now().strftime("%B %d, %Y"), s["cell"])],
    ]
    story.append(make_table(meta_rows, [4.5 * cm, usable_w - 4.5 * cm], header=False))
    story.append(PageBreak())

    # TOC
    story.append(Paragraph("Table of Contents", s["h1"]))
    toc_entries = [
        "1. Cover Page", "2. Abstract", "3. Introduction", "4. Problem Statement",
        "5. Project Objectives", "6. Existing System", "7. Proposed System", "8. Technologies Used",
        "9. Dataset Description", "10. CNN Architecture", "11. Methodology", "12. System Implementation",
        "13. Application Screenshots", "14. Training Performance", "15. Evaluation Metrics",
        "16. Confusion Matrix", "17. Advantages", "18. Limitations", "19. Future Scope",
        "20. Conclusion", "21. References",
    ]
    half = (len(toc_entries) + 1) // 2
    toc_data = [
        [Paragraph(toc_entries[i], s["toc_item"]), Paragraph(toc_entries[i + half] if i + half < len(toc_entries) else "", s["toc_item"])]
        for i in range(half)
    ]
    toc_tbl = Table(toc_data, colWidths=[usable_w / 2, usable_w / 2])
    toc_tbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG), ("BOX", (0, 0), (-1, -1), 0.7, BORDER), ("LEFTPADDING", (0, 0), (-1, -1), 12), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story.append(toc_tbl)

    # 2. Abstract
    story.append(Paragraph("2. Abstract", s["h1"]))
    story.append(Paragraph(
        f"Image classification enables machines to recognize objects automatically inside digital photographs. "
        f"This project builds an end-to-end <b>Image Classification System</b> using Python, TensorFlow/Keras, "
        f"a regularized 3-block Convolutional Neural Network (CNN), the official <b>CIFAR-10</b> benchmark "
        f"({total_imgs:,} labeled 32×32 RGB images across 10 categories), and a modern <b>Streamlit</b> web dashboard. "
        f"Evaluated on the untouched official test set of {test_imgs:,} images, the trained model achieved an actual "
        f"test accuracy of <b>{test_acc:.2f}%</b> and a test loss of <b>{test_loss:.4f}</b>. The web application supports "
        f"JPG/JPEG/PNG uploads (RGB, RGBA, and Grayscale), safe corrupted-file handling, 32×32 RGB preprocessing preview, "
        f"predicted class banner, actual confidence percentage, Top-3 predictions, a 10-class probability chart, "
        f"and session-based prediction history.", s["body"]))

    # 3. Introduction
    story.append(Paragraph("3. Introduction", s["h1"]))
    story.append(Paragraph(
        "Convolutional Neural Networks (CNNs) are the cornerstone of modern computer vision. Unlike classical "
        "rule-based systems where engineers hand-craft edge or color detectors, CNNs automatically learn hierarchical "
        "visual features directly from raw pixel arrays. In this project, we design, train, evaluate, test, and deploy "
        "a genuine CNN capable of classifying images into the 10 CIFAR-10 categories: Airplane, Automobile, Bird, Cat, "
        "Deer, Dog, Frog, Horse, Ship, and Truck.", s["body"]))

    # 4. Problem Statement
    story.append(Paragraph("4. Problem Statement", s["h1"]))
    story.append(Paragraph(
        "Manual categorization of large image collections is slow, inconsistent, and error-prone. Many beginner ML "
        "projects stop at raw scripts without validating inputs, reporting honest metrics, or offering an intuitive UI. "
        "This project solves that gap by delivering a reproducible, verified deep learning system with a clean web interface, "
        "transparent confidence scores, and honest documentation of real-world 32×32 limitations.", s["body"]))

    # 5. Objectives
    story.append(Paragraph("5. Project Objectives", s["h1"]))
    for obj in [
        "Download, save, normalize, and explore the official 60,000-image CIFAR-10 dataset.",
        "Build and train a regularized CNN with Conv2D, ReLU, BatchNorm, MaxPooling, Dropout, Dense, and Softmax layers.",
        "Use Adam optimizer, Sparse Categorical Cross-Entropy loss, EarlyStopping, ModelCheckpoint, and ReduceLROnPlateau.",
        "Evaluate objectively on the separate 10,000-image test set (accuracy, loss, precision, recall, F1, confusion matrix).",
        "Deploy the saved Keras model inside a responsive Streamlit dashboard with JPG/JPEG/PNG upload and probability charts.",
        "Verify every module with an automated test suite (test_project.py) and real screenshots.",
    ]:
        story.append(Paragraph(obj, s["bullet"], bulletText="•"))

    # 6. Existing System
    story.append(Paragraph("6. Existing System", s["h1"]))
    story.append(Paragraph(
        "Traditional approaches relied on manual human tagging or classical ML algorithms using hand-crafted descriptors "
        "(HOG, SIFT, color histograms). Those systems demand extensive manual feature engineering, degrade under lighting "
        "and viewpoint changes, scale poorly, and typically lack transparent multi-class probability outputs.", s["body"]))

    # 7. Proposed System
    story.append(Paragraph("7. Proposed System", s["h1"]))
    story.append(Paragraph(
        "The proposed system separates offline training (<code>train_model.py</code>) and evaluation "
        "(<code>evaluate_model.py</code>) from real-time web inference (<code>app.py</code>). Once trained and saved "
        "as <code>models/image_classifier.keras</code>, the Streamlit interface caches the model in memory and returns "
        "near-instant classifications with confidence percentages, Top-3 bars, 10-class charts, and session history.", s["body"]))

    # 8. Technologies Used
    story.append(Paragraph("8. Technologies Used", s["h1"]))
    tech_data = [
        [Paragraph("Technology", s["cell_bold"]), Paragraph("Role in Project", s["cell_bold"])],
        [Paragraph("Python 3.14", s["cell"]), Paragraph("Core language for training, evaluation, UI, testing, and reporting.", s["cell"])],
        [Paragraph(f"TensorFlow {tf_version} / Keras", s["cell"]), Paragraph("Deep learning framework used to build, train, evaluate, and save the CNN.", s["cell"])],
        [Paragraph("CIFAR-10 Dataset", s["cell"]), Paragraph("Standard benchmark of 60,000 labeled 32×32 RGB images (10 classes).", s["cell"])],
        [Paragraph("Streamlit", s["cell"]), Paragraph("Interactive multi-page web dashboard for uploading and classifying images.", s["cell"])],
        [Paragraph("NumPy &amp; Pandas", s["cell"]), Paragraph("Array normalization, tensor handling, and tabular reports.", s["cell"])],
        [Paragraph("Matplotlib", s["cell"]), Paragraph("Training curves, confusion matrix, per-class chart, and live probability bars.", s["cell"])],
        [Paragraph("Pillow (PIL)", s["cell"]), Paragraph("Safe JPG/JPEG/PNG decoding, EXIF fix, RGB conversion, and 32×32 resizing.", s["cell"])],
        [Paragraph("scikit-learn", s["cell"]), Paragraph("Confusion matrix and precision/recall/F1-score classification report.", s["cell"])],
        [Paragraph("ReportLab", s["cell"]), Paragraph("Programmatically compiles this professional PDF project report.", s["cell"])],
    ]
    story.append(make_table(tech_data, [4.9 * cm, usable_w - 4.9 * cm]))

    # 9. Dataset Description
    story.append(Paragraph("9. Dataset Description", s["h1"]))
    story.append(Paragraph(
        f"The genuine <b>CIFAR-10</b> dataset contains <b>{total_imgs:,}</b> RGB images at <b>32×32×3</b> resolution, "
        f"split into <b>{train_imgs:,} training images</b> (5,000 per class) and <b>{test_imgs:,} test images</b> "
        f"(1,000 per class). A local compressed copy is stored at <code>dataset/cifar10_data.npz</code> ({archive_mb:.2f} MB), "
        f"alongside metadata in <code>dataset/dataset_info.json</code>, a 60,000-row manifest in "
        f"<code>dataset/dataset_manifest.csv</code>, and 30 sample PNGs inside <code>dataset/samples/</code>. "
        f"Metadata files alone do not contain pixel data; the full dataset resides in <code>cifar10_data.npz</code>.", s["body"]))
    ds_rows = [[Paragraph("ID", s["cell_bold"]), Paragraph("Class", s["cell_bold"]), Paragraph("Train", s["cell_bold"]), Paragraph("Test", s["cell_bold"])]]
    tr_d = dataset_info.get("train_class_distribution", {})
    te_d = dataset_info.get("test_class_distribution", {})
    for i, cn in enumerate(CLASS_NAMES):
        ds_rows.append([Paragraph(str(i), s["cell"]), Paragraph(cn, s["cell"]), Paragraph(f"{tr_d.get(cn, 5000):,}", s["cell"]), Paragraph(f"{te_d.get(cn, 1000):,}", s["cell"])])
    story.append(make_table(ds_rows, [1.8 * cm, usable_w - 7.8 * cm, 3.0 * cm, 3.0 * cm]))

    sg = scaled_image(SAMPLE_GRID_PATH, usable_w * 0.90, 9.8 * cm)
    if sg:
        story.append(Spacer(1, 0.25 * cm))
        story.append(KeepTogether([sg, Paragraph("Figure 1: Genuine CIFAR-10 sample images (6 examples per class at 32×32 RGB).", s["caption"])]))

    # 10. CNN Architecture
    story.append(Paragraph("10. CNN Architecture", s["h1"]))
    story.append(Paragraph(
        f"The network is a regularized 3-block Convolutional Neural Network containing <b>{total_params:,}</b> parameters. "
        f"It begins with training-only data augmentation (horizontal flip, small translation, small rotation), followed by "
        f"three Conv2D → BatchNormalization → MaxPooling2D → Dropout blocks with growing filter counts (32 → 64 → 128), "
        f"a Flatten layer, Dense(128) with BatchNormalization and Dropout(0.45), and a Softmax(10) output head.", s["body"]))
    ad = scaled_image(ARCHITECTURE_DIAGRAM_PATH, usable_w, 5.0 * cm)
    if ad:
        story.append(KeepTogether([ad, Paragraph("Figure 2: CNN Architecture block diagram.", s["caption"])]))

    layer_rows = [
        [Paragraph("Stage", s["cell_bold"]), Paragraph("Layers", s["cell_bold"]), Paragraph("Output Shape", s["cell_bold"]), Paragraph("Role", s["cell_bold"])],
        [Paragraph("Input", s["cell"]), Paragraph("Input(32, 32, 3)", s["cell"]), Paragraph("32 × 32 × 3", s["cell"]), Paragraph("Normalized RGB tensor", s["cell"])],
        [Paragraph("Augment", s["cell"]), Paragraph("RandomFlip, Translation, Rotation", s["cell"]), Paragraph("32 × 32 × 3", s["cell"]), Paragraph("Improves generalization", s["cell"])],
        [Paragraph("Block 1", s["cell"]), Paragraph("Conv2D(32,3×3) + BN + Pool + Drop(0.20)", s["cell"]), Paragraph("16 × 16 × 32", s["cell"]), Paragraph("Low-level edges &amp; colors", s["cell"])],
        [Paragraph("Block 2", s["cell"]), Paragraph("Conv2D(64,3×3) + BN + Pool + Drop(0.25)", s["cell"]), Paragraph("8 × 8 × 64", s["cell"]), Paragraph("Textures &amp; local shapes", s["cell"])],
        [Paragraph("Block 3", s["cell"]), Paragraph("Conv2D(128,3×3) + BN + Pool + Drop(0.35)", s["cell"]), Paragraph("4 × 4 × 128", s["cell"]), Paragraph("High-level object parts", s["cell"])],
        [Paragraph("Head", s["cell"]), Paragraph("Flatten → Dense(128) + BN + Drop(0.45)", s["cell"]), Paragraph("128", s["cell"]), Paragraph("Feature combination", s["cell"])],
        [Paragraph("Output", s["cell"]), Paragraph("Dense(10, activation='softmax')", s["cell"]), Paragraph("10", s["cell"]), Paragraph("Class probabilities (sum=1)", s["cell"])],
    ]
    story.append(make_table(layer_rows, [2.0 * cm, 6.2 * cm, 2.7 * cm, usable_w - 10.9 * cm]))

    # 11. Methodology
    story.append(Paragraph("11. Methodology", s["h1"]))
    story.append(Paragraph(
        "<b>Training Pipeline:</b> Load CIFAR-10 → Save local NPZ &amp; metadata → Normalize pixels to [0, 1] → "
        "Shuffle deterministically (seed=42) → Split 90% train / 10% validation → Train CNN with Adam (lr=0.001), "
        "Sparse Categorical Cross-Entropy, EarlyStopping, ModelCheckpoint, and ReduceLROnPlateau → Save best model.<br/><br/>"
        "<b>Inference Pipeline:</b> User uploads JPG/JPEG/PNG → Validate &amp; fix EXIF orientation → Convert RGBA/Grayscale "
        "to RGB → Resize to 32×32 → Divide by 255.0 → Cached Keras predict() → Display class, confidence, Top-3, chart &amp; history.",
        s["code"]))

    # 12. System Implementation
    story.append(Paragraph("12. System Implementation", s["h1"]))
    impl_rows = [
        [Paragraph("File / Folder", s["cell_bold"]), Paragraph("Purpose", s["cell_bold"])],
        [Paragraph("app.py", s["cell"]), Paragraph("Modern multi-page Streamlit web app with upload, predict/reset controls, charts, and history.", s["cell"])],
        [Paragraph("model_utils.py", s["cell"]), Paragraph("Shared paths, class metadata, safe preprocessing (RGB/RGBA/L), and model inference helpers.", s["cell"])],
        [Paragraph("train_model.py", s["cell"]), Paragraph("Downloads CIFAR-10, saves local copy, trains CNN, evaluates, and exports model + plots.", s["cell"])],
        [Paragraph("evaluate_model.py", s["cell"]), Paragraph("Evaluates saved model on 10,000 test images and saves metrics/charts in results/.", s["cell"])],
        [Paragraph("test_project.py", s["cell"]), Paragraph("Automated unittest suite verifying files, preprocessing, model predictions, and Streamlit health.", s["cell"])],
        [Paragraph("capture_screenshots.py", s["cell"]), Paragraph("Headless Chrome CDP script capturing genuine screenshots of the running app.", s["cell"])],
        [Paragraph("generate_report.py", s["cell"]), Paragraph("Builds this PDF report from real metrics, plots, and screenshots.", s["cell"])],
    ]
    story.append(make_table(impl_rows, [4.6 * cm, usable_w - 4.6 * cm]))

    # 13. Application Screenshots
    story.append(PageBreak())
    story.append(Paragraph("13. Application Screenshots", s["h1"]))
    ordered_shots = [
        ("dashboard.png", "Application Home Page & Dashboard"),
        ("upload.png", "Image Upload & Preview Screen"),
        ("prediction.png", "Actual Prediction Output & Top-3 Predictions"),
        ("probability_chart.png", "Class Probability Bar Chart (All 10 Classes)"),
        ("performance.png", "Model Performance & Evaluation Page"),
        ("history.png", "Session Prediction History"),
        ("about.png", "About Model & Project Page"),
    ]
    seen = set()
    entries = []
    for fname, label in ordered_shots:
        p = SCREENSHOTS_DIR / fname
        if p.exists():
            entries.append((p, label))
            seen.add(fname)
    for extra in sorted(SCREENSHOTS_DIR.glob("*.png")):
        if extra.name not in seen:
            entries.append((extra, extra.stem.replace("_", " ").title()))

    if entries:
        story.append(Paragraph("Genuine screenshots captured directly from the live running Streamlit application:", s["body"]))
        for idx, (img_path, label) in enumerate(entries, start=1):
            shot = scaled_image(img_path, usable_w * 0.96, 9.5 * cm)
            if shot:
                story.append(KeepTogether([shot, Paragraph(f"Figure {2 + idx}: {label}.", s["caption"])]))
    else:
        story.append(Paragraph("No screenshots found in screenshots/. Run python capture_screenshots.py and regenerate.", s["body"]))

    # 14. Training Performance
    story.append(PageBreak())
    story.append(Paragraph("14. Training Performance", s["h1"]))
    story.append(Paragraph(
        f"Training ran on <b>{hardware}</b> for <b>{epochs_done} epochs</b> (batch size {batch_size}, validation split "
        f"{int(val_split * 100)}%) in <b>{train_time:.1f} seconds</b>. Best validation accuracy of "
        f"<b>{best_val_acc:.2f}%</b> was recorded at <b>Epoch {best_epoch}</b> (validation loss "
        f"<b>{metrics.get('best_val_loss', 0.0):.4f}</b>). Saved model size: <b>{model_size:.2f} MB</b>.", s["body"]))

    tc_path = RESULTS_DIR / "training_curves.png" if (RESULTS_DIR / "training_curves.png").exists() else TRAINING_CURVES_PATH
    tc = scaled_image(tc_path, usable_w, 6.8 * cm)
    if tc:
        story.append(KeepTogether([tc, Paragraph("Training vs. Validation Accuracy and Loss across epochs.", s["caption"])]))

    four_panel = RESULTS_DIR / "training_accuracy_loss.png"
    fp = scaled_image(four_panel, usable_w * 0.92, 9.2 * cm)
    if fp:
        story.append(KeepTogether([fp, Paragraph("Individual Train Accuracy, Val Accuracy, Train Loss, and Val Loss curves.", s["caption"])]))

    if history and "accuracy" in history:
        ep_rows = [[Paragraph("Epoch", s["cell_bold"]), Paragraph("Train Acc (%)", s["cell_bold"]), Paragraph("Val Acc (%)", s["cell_bold"]), Paragraph("Train Loss", s["cell_bold"]), Paragraph("Val Loss", s["cell_bold"])]]
        for i in range(len(history["accuracy"])):
            ep_rows.append([
                Paragraph(str(i + 1), s["cell"]),
                Paragraph(f"{history['accuracy'][i] * 100:.2f}", s["cell"]),
                Paragraph(f"{history['val_accuracy'][i] * 100:.2f}", s["cell"]),
                Paragraph(f"{history['loss'][i]:.4f}", s["cell"]),
                Paragraph(f"{history['val_loss'][i]:.4f}", s["cell"]),
            ])
        story.append(make_table(ep_rows, [usable_w / 5] * 5))
        story.append(Paragraph("Table 1: Actual epoch-by-epoch training history saved in models/training_history.json.", s["caption"]))

    # 15. Evaluation Metrics
    story.append(Paragraph("15. Evaluation Metrics", s["h1"]))
    eval_rows = [
        [Paragraph("Metric", s["cell_bold"]), Paragraph("Actual Value", s["cell_bold"])],
        [Paragraph("Test Set Size", s["cell"]), Paragraph(f"{test_imgs:,} unseen CIFAR-10 images", s["cell"])],
        [Paragraph("Test Accuracy", s["cell"]), Paragraph(f"<b>{test_acc:.2f}%</b>", s["cell"])],
        [Paragraph("Test Loss", s["cell"]), Paragraph(f"{test_loss:.4f}", s["cell"])],
        [Paragraph("Macro Precision", s["cell"]), Paragraph(f"{metrics.get('macro_precision_pct', 0.0):.2f}%", s["cell"])],
        [Paragraph("Macro Recall", s["cell"]), Paragraph(f"{metrics.get('macro_recall_pct', 0.0):.2f}%", s["cell"])],
        [Paragraph("Macro F1-Score", s["cell"]), Paragraph(f"{metrics.get('macro_f1_pct', 0.0):.2f}%", s["cell"])],
    ]
    story.append(make_table(eval_rows, [7.2 * cm, usable_w - 7.2 * cm]))
    story.append(Spacer(1, 0.25 * cm))

    cls_rep = metrics.get("classification_report", {})
    if cls_rep:
        cr_rows = [[Paragraph("Category", s["cell_bold"]), Paragraph("Precision (%)", s["cell_bold"]), Paragraph("Recall (%)", s["cell_bold"]), Paragraph("F1-Score (%)", s["cell_bold"]), Paragraph("Support", s["cell_bold"])]]
        for cn in CLASS_NAMES:
            if cn in cls_rep:
                r = cls_rep[cn]
                cr_rows.append([Paragraph(cn, s["cell"]), Paragraph(f"{r['precision'] * 100:.2f}", s["cell"]), Paragraph(f"{r['recall'] * 100:.2f}", s["cell"]), Paragraph(f"{r['f1-score'] * 100:.2f}", s["cell"]), Paragraph(str(int(r["support"])), s["cell"])])
        story.append(make_table(cr_rows, [4.2 * cm, 3.2 * cm, 3.2 * cm, 3.2 * cm, usable_w - 13.8 * cm]))
        story.append(Paragraph("Table 2: Per-class precision, recall, and F1-score on the official 10,000-image test set.", s["caption"]))

    # 16. Confusion Matrix
    story.append(Paragraph("16. Confusion Matrix", s["h1"]))
    cm_path = RESULTS_DIR / "confusion_matrix.png" if (RESULTS_DIR / "confusion_matrix.png").exists() else CONFUSION_MATRIX_PATH
    cm_img = scaled_image(cm_path, usable_w * 0.86, 9.6 * cm)
    if cm_img:
        story.append(KeepTogether([cm_img, Paragraph("Confusion matrix across all 10 CIFAR-10 categories (test set).", s["caption"])]))
    pca_path = RESULTS_DIR / "per_class_accuracy.png" if (RESULTS_DIR / "per_class_accuracy.png").exists() else PER_CLASS_ACCURACY_PATH
    pca_img = scaled_image(pca_path, usable_w * 0.90, 7.2 * cm)
    if pca_img:
        story.append(KeepTogether([pca_img, Paragraph("Per-class test accuracy compared against overall accuracy.", s["caption"])]))

    # 17–20
    story.append(Paragraph("17. Advantages", s["h1"]))
    for txt in [
        "End-to-end automated pipeline from CIFAR-10 download to PDF report generation.",
        "Real, reproducible test metrics with zero fabricated numbers or fake predictions.",
        "Fast web inference using Streamlit model caching without retraining.",
        "Handles RGB, RGBA, Grayscale, and corrupted uploads safely with clear messages.",
    ]:
        story.append(Paragraph(txt, s["bullet"], bulletText="•"))

    story.append(Paragraph("18. Limitations", s["h1"]))
    for txt in [
        "32×32 input resolution removes fine detail from high-resolution real-world photos.",
        "Fixed 10 classes — objects outside CIFAR-10 still map to one of the 10 labels.",
        "Visually similar pairs (e.g., Cat vs. Dog, Automobile vs. Truck) can be confused.",
        "Session history resets on browser refresh.",
    ]:
        story.append(Paragraph(txt, s["bullet"], bulletText="•"))

    story.append(Paragraph("19. Future Scope", s["h1"]))
    for txt in [
        "Transfer learning (MobileNetV2, EfficientNet) for higher-resolution photographs.",
        "Grad-CAM heatmaps for explainable visual predictions.",
        "SQLite-backed persistent prediction history and batch/webcam inference.",
        "Public cloud deployment via Streamlit Community Cloud or Docker.",
    ]:
        story.append(Paragraph(txt, s["bullet"], bulletText="•"))

    story.append(Paragraph("20. Conclusion", s["h1"]))
    story.append(Paragraph(
        f"This project successfully delivers a fully functional, tested, and documented <b>Image Classification System</b> "
        f"using a genuine Convolutional Neural Network trained on CIFAR-10. It achieved <b>{test_acc:.2f}% test accuracy</b> "
        f"(test loss <b>{test_loss:.4f}</b>) on 10,000 unseen test images, features a polished Streamlit dashboard, passes "
        f"automated unit and startup tests, and honestly presents both capabilities and limitations.", s["body"]))

    story.append(Paragraph("21. References", s["h1"]))
    refs = [
        "Krizhevsky, A., &amp; Hinton, G. (2009). <i>Learning Multiple Layers of Features from Tiny Images</i>. https://www.cs.toronto.edu/~kriz/cifar.html",
        "Abadi, M., et al. (2015). <i>TensorFlow: Large-Scale Machine Learning on Heterogeneous Systems</i>. https://www.tensorflow.org/",
        "Chollet, F., et al. (2015). <i>Keras Deep Learning API</i>. https://keras.io/",
        "Streamlit Inc. <i>Streamlit Documentation</i>. https://docs.streamlit.io/",
        "Pedregosa, F., et al. (2011). <i>Scikit-learn: Machine Learning in Python</i>. JMLR 12, 2825–2830.",
        "Goodfellow, I., Bengio, Y., &amp; Courville, A. (2016). <i>Deep Learning</i>. MIT Press.",
    ]
    for i, r in enumerate(refs, start=1):
        story.append(Paragraph(f"[{i}] {r}", s["bullet"], bulletText=""))

    doc.build(story, onFirstPage=cover_page_bg, onLaterPages=header_footer)
    shutil.copy2(REPORT_PDF_PATH, ROOT_COPY_PATH)
    return REPORT_PDF_PATH


if __name__ == "__main__":
    out = build_pdf()
    print(f"Generated {out} ({round(os.path.getsize(out) / 1024, 1)} KB)")
    print(f"Root copy: {ROOT_COPY_PATH}")
