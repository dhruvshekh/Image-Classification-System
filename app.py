"""
AI-Based Image Classification System — Streamlit Web Application.

Run after training the model once:
    python train_model.py
    streamlit run app.py
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from io import BytesIO
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from model_utils import (
    ARCHITECTURE_DIAGRAM_PATH,
    CLASS_DESCRIPTIONS,
    CLASS_ICONS,
    CLASS_NAMES,
    CONFUSION_MATRIX_PATH,
    DATASET_SAMPLES_DIR,
    IMAGE_SIZE,
    MODEL_PATH,
    NUM_CLASSES,
    PER_CLASS_ACCURACY_PATH,
    RESULTS_DIR,
    SAMPLE_GRID_PATH,
    SUPPORTED_EXTENSIONS,
    TRAINING_CURVES_PATH,
    get_dataset_info,
    get_model_file_size_mb,
    get_model_metrics,
    get_sample_input_images,
    get_training_history,
    load_image_safely,
    load_trained_model,
    predict_image,
)

st.set_page_config(
    page_title="IMAGE CLASSIFICATION SYSTEM",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #F8FAFC; color: #0F172A; }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
        color: #F1F5F9;
    }
    section[data-testid="stSidebar"] * { color: #E2E8F0 !important; }
    section[data-testid="stSidebar"] hr { border-color: rgba(148, 163, 184, 0.25) !important; }
    section[data-testid="stSidebar"] .stRadio > div { gap: 0.35rem; }
    section[data-testid="stSidebar"] .stRadio label {
        padding: 0.45rem 0.7rem; border-radius: 10px; transition: background-color 0.2s ease;
    }
    section[data-testid="stSidebar"] .stRadio label:hover { background-color: rgba(255, 255, 255, 0.08); }

    .hero-card {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 52%, #7C3AED 100%);
        color: #FFFFFF; padding: 2rem 2.2rem; border-radius: 18px;
        box-shadow: 0 12px 30px rgba(37, 99, 235, 0.22); margin-bottom: 1.4rem;
    }
    .hero-badge {
        display: inline-block; background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.32); color: #FFFFFF;
        padding: 0.28rem 0.85rem; border-radius: 999px; font-size: 0.78rem;
        font-weight: 600; letter-spacing: 0.04em; margin-bottom: 0.8rem; text-transform: uppercase;
    }
    .hero-title { font-size: 2.15rem; font-weight: 800; margin: 0 0 0.5rem 0; line-height: 1.18; color: #FFFFFF; }
    .hero-subtitle { font-size: 1.03rem; margin: 0; color: rgba(255, 255, 255, 0.92); max-width: 780px; line-height: 1.55; }

    .kpi-card {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
        padding: 1.15rem 1.25rem; box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04); height: 100%;
    }
    .kpi-label { font-size: 0.8rem; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 0.35rem; }
    .kpi-value { font-size: 1.65rem; font-weight: 800; color: #0F172A; line-height: 1.15; }
    .kpi-sub { font-size: 0.82rem; color: #475569; margin-top: 0.3rem; }

    .ui-card {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
        padding: 1.25rem 1.4rem; box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04); margin-bottom: 1rem;
    }
    .prediction-banner {
        background: linear-gradient(135deg, #EFF6FF 0%, #EEF2FF 100%);
        border: 2px solid #93C5FD; border-radius: 16px;
        padding: 1.35rem 1.5rem; text-align: center; margin-bottom: 1rem;
    }
    .pred-label { font-size: 0.82rem; font-weight: 700; color: #1D4ED8; text-transform: uppercase; letter-spacing: 0.07em; }
    .pred-class { font-size: 2.35rem; font-weight: 800; color: #0F172A; margin: 0.2rem 0; }
    .pred-conf {
        display: inline-block; background: #2563EB; color: #FFFFFF; font-weight: 700;
        font-size: 1rem; padding: 0.3rem 0.95rem; border-radius: 999px; margin-top: 0.25rem;
    }
    .bar-row { margin-bottom: 0.78rem; }
    .bar-header { display: flex; justify-content: space-between; font-size: 0.92rem; font-weight: 600; color: #1E293B; margin-bottom: 0.28rem; }
    .bar-track { background: #E2E8F0; border-radius: 999px; height: 11px; overflow: hidden; }
    .bar-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #2563EB, #7C3AED); }
    .bar-fill-rank2 { background: linear-gradient(90deg, #0891B2, #06B6D4); }
    .bar-fill-rank3 { background: linear-gradient(90deg, #64748B, #94A3B8); }

    .class-chip {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
        padding: 0.75rem 0.9rem; margin-bottom: 0.65rem; box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .class-chip-title { font-weight: 700; font-size: 0.95rem; color: #0F172A; }
    .class-chip-desc { font-size: 0.8rem; color: #64748B; margin-top: 0.22rem; line-height: 1.35; }

    .sidebar-status {
        background: rgba(255, 255, 255, 0.07); border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 12px; padding: 0.85rem 0.95rem; margin-top: 0.6rem; font-size: 0.84rem;
    }
    .disclaimer-box {
        background: #FFFBEB; border-left: 4px solid #F59E0B; border-radius: 10px;
        padding: 0.9rem 1.1rem; color: #78350F; font-size: 0.9rem; line-height: 1.5; margin: 0.8rem 0;
    }
    .section-title { font-size: 1.35rem; font-weight: 800; color: #0F172A; margin: 0.6rem 0 0.8rem 0; }
    .history-meta { font-size: 0.82rem; color: #64748B; }
    div[data-testid="stImage"] img { border-radius: 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained CNN model...")
def get_cached_model():
    return load_trained_model(MODEL_PATH)


def init_session_state() -> None:
    defaults = {
        "prediction_history": [],
        "last_classified_hash": None,
        "selected_sample_bytes": None,
        "selected_sample_name": None,
        "last_prediction_result": None,
        "last_prediction_image_hash": None,
        "uploader_key": 0,
        "nav_page": "🏠 Home",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def create_thumbnail_bytes(pil_image: Image.Image, size: int = 96) -> bytes:
    thumb = pil_image.convert("RGB").copy()
    thumb.thumbnail((size, size))
    buf = BytesIO()
    thumb.save(buf, format="PNG")
    return buf.getvalue()


def add_to_history(filename: str, image: Image.Image, result: Dict[str, Any], image_hash: str) -> None:
    if st.session_state.get("last_classified_hash") == image_hash:
        return
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": filename,
        "predicted_class": result["predicted_class"],
        "icon": result["icon"],
        "confidence": round(result["confidence"], 2),
        "runner_up": result["top_3"][1]["class_name"],
        "runner_up_conf": round(result["top_3"][1]["probability"], 2),
        "third_class": result["top_3"][2]["class_name"],
        "third_conf": round(result["top_3"][2]["probability"], 2),
        "thumbnail": create_thumbnail_bytes(image, size=96),
    }
    st.session_state["prediction_history"].insert(0, entry)
    st.session_state["last_classified_hash"] = image_hash


def render_probability_chart(probabilities: Dict[str, float], predicted_class: str) -> plt.Figure:
    items = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
    labels = [f"{name}" for name, _ in items]
    values = [val for _, val in items]
    bar_colors = ["#2563EB" if name == predicted_class else "#CBD5E1" for name, _ in items]

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    bars = ax.barh(labels, values, color=bar_colors, height=0.66, edgecolor="none")
    for bar, val, (name, _) in zip(bars, values, items):
        ax.text(
            min(val + 1.2, 102.0),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold" if name == predicted_class else "normal",
            color="#0F172A" if name == predicted_class else "#475569",
        )
    ax.set_xlim(0, 114)
    ax.invert_yaxis()
    ax.set_xlabel("Predicted Probability (%)", fontsize=9.8, color="#334155")
    ax.set_title("Class Probability Distribution (All 10 CIFAR-10 Categories)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.45, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    plt.tight_layout()
    return fig


def render_top3_bars(top_3: List[Dict[str, Any]]) -> None:
    fill_classes = ["bar-fill", "bar-fill bar-fill-rank2", "bar-fill bar-fill-rank3"]
    html_parts = []
    for idx, item in enumerate(top_3):
        pct = max(0.0, min(100.0, item["probability"]))
        cls = fill_classes[idx] if idx < len(fill_classes) else "bar-fill bar-fill-rank3"
        html_parts.append(
            f"""
            <div class="bar-row">
                <div class="bar-header">
                    <span>#{item['rank']} &nbsp; {item['icon']} {item['class_name']}</span>
                    <span>{pct:.2f}%</span>
                </div>
                <div class="bar-track"><div class="{cls}" style="width: {pct:.2f}%;"></div></div>
            </div>
            """
        )
    st.markdown("".join(html_parts), unsafe_allow_html=True)


NAV_PAGES = [
    "🏠 Home",
    "🔍 Classify Image",
    "📊 Model Performance",
    "🕘 Prediction History",
    "🗂️ Dataset Explorer",
    "⚙️ How CNN Works",
    "ℹ️ About Model & Project",
]


def render_sidebar(metrics: Optional[Dict[str, Any]], model_ready: bool) -> str:
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.4rem 0 0.8rem 0;">
                <div style="font-size: 1.55rem; font-weight: 800; line-height: 1.15;">🧠 VisionAI</div>
                <div style="font-size: 0.82rem; opacity: 0.78; margin-top: 0.2rem;">CIFAR-10 CNN Image Classifier</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()
        page = st.radio(
            "Navigation",
            options=NAV_PAGES,
            index=NAV_PAGES.index(st.session_state["nav_page"]) if st.session_state["nav_page"] in NAV_PAGES else 0,
            label_visibility="collapsed",
        )
        st.session_state["nav_page"] = page
        st.divider()

        acc_text = f"{metrics['test_accuracy']:.2f}%" if metrics else "Not trained"
        status_dot = "🟢" if model_ready else "🔴"
        status_text = "Ready" if model_ready else "Model Missing"
        hist_count = len(st.session_state["prediction_history"])
        st.markdown(
            f"""
            <div class="sidebar-status">
                <div style="font-weight: 700; margin-bottom: 0.45rem;">System Status</div>
                <div>Model: {status_dot} <b>{status_text}</b></div>
                <div>Test Accuracy: <b>{acc_text}</b></div>
                <div>Classes: <b>{NUM_CLASSES}</b> (CIFAR-10)</div>
                <div>Session Predictions: <b>{hist_count}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div style="margin-top: 1.2rem; font-size: 0.75rem; opacity: 0.65; line-height: 1.4;">Built with Python, TensorFlow/Keras, CNN, CIFAR-10 &amp; Streamlit.</div>',
            unsafe_allow_html=True,
        )
    return page


def page_home(metrics: Optional[Dict[str, Any]], dataset_info: Optional[Dict[str, Any]]) -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">Deep Learning &bull; Computer Vision &bull; CIFAR-10</div>
            <div class="hero-title">IMAGE CLASSIFICATION SYSTEM</div>
            <p class="hero-subtitle">
                Upload any JPG, JPEG, or PNG image and let a real trained Convolutional Neural Network (CNN)
                classify it into one of 10 CIFAR-10 categories — with confidence scores, Top-3 predictions,
                probability charts, and session history.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    test_acc_str = f"{metrics['test_accuracy']:.2f}%" if metrics else "—"
    test_loss_str = f"Test loss: {metrics['test_loss']:.4f}" if metrics else "Train model first"
    total_imgs_str = f"{dataset_info['total_images']:,}" if dataset_info else "60,000"
    model_size = get_model_file_size_mb()
    model_size_str = f"{model_size:.2f} MB" if model_size is not None else "Missing"
    params_str = f"{metrics['total_parameters']:,} params" if metrics else "3-block CNN"

    for col, (lbl, val, sub) in zip(
        (c1, c2, c3, c4),
        [
            ("Actual Test Accuracy", test_acc_str, test_loss_str),
            ("Object Categories", str(NUM_CLASSES), "CIFAR-10 standard classes"),
            ("Dataset Images", total_imgs_str, "50,000 train • 10,000 test"),
            ("Trained Model", model_size_str, params_str),
        ],
    ):
        with col:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">{lbl}</div><div class="kpi-value">{val}</div><div class="kpi-sub">{sub}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    cta1, cta2 = st.columns([2.2, 1.0])
    with cta1:
        st.markdown(
            """
            <div class="disclaimer-box">
                <b>Important Note on Accuracy &amp; Image Size:</b> This CNN is trained on the genuine
                <b>CIFAR-10 dataset</b>, where every image is a small <b>32×32 pixel</b> RGB thumbnail.
                Uploaded photos are automatically resized to 32×32 before prediction. Predictions on
                unrelated or complex real-world photographs may be less accurate and are never guaranteed correct.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cta2:
        st.markdown(
            '<div class="ui-card" style="text-align: center; padding: 1.05rem;"><div style="font-weight: 700; color: #0F172A; margin-bottom: 0.35rem;">Ready to Test?</div><div style="font-size: 0.85rem; color: #64748B;">Jump straight to image classification.</div></div>',
            unsafe_allow_html=True,
        )
        if st.button("🚀 Start Classifying Images", type="primary", width="stretch"):
            st.session_state["nav_page"] = "🔍 Classify Image"
            st.rerun()

    st.markdown('<div class="section-title">Supported CIFAR-10 Categories</div>', unsafe_allow_html=True)
    cols = st.columns(5)
    for idx, class_name in enumerate(CLASS_NAMES):
        with cols[idx % 5]:
            st.markdown(
                f'<div class="class-chip"><div class="class-chip-title">{CLASS_ICONS[class_name]} {idx + 1}. {class_name}</div><div class="class-chip-desc">{CLASS_DESCRIPTIONS[class_name]}</div></div>',
                unsafe_allow_html=True,
            )


def page_classify(metrics: Optional[Dict[str, Any]]) -> None:
    st.markdown("## 🔍 Classify an Image")
    st.write("Upload a **JPG, JPEG, or PNG** image — or choose a built-in CIFAR-10 test sample below — to run real CNN inference.")

    try:
        model = get_cached_model()
    except FileNotFoundError as exc:
        st.error(f"**Model File Missing:** {exc}")
        st.code("python train_model.py", language="bash")
        return
    except RuntimeError as exc:
        st.error(f"**Model Loading Error:** {exc}")
        return

    st.markdown('<div class="section-title">1. Choose an Input Image</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Drag and drop an image here or browse your device (JPG, JPEG, PNG)",
        type=list(SUPPORTED_EXTENSIONS),
        key=f"image_uploader_{st.session_state['uploader_key']}",
        help="Supports RGB, RGBA, and Grayscale images in JPG, JPEG, or PNG format.",
    )

    samples = get_sample_input_images()
    if samples:
        with st.expander("Or try a built-in CIFAR-10 sample test image (1-click demo)", expanded=False):
            st.caption("Real unseen images from the CIFAR-10 test split stored in `assets/sample_inputs/`.")
            sample_cols = st.columns(5)
            for idx, sample in enumerate(samples):
                with sample_cols[idx % 5]:
                    st.image(str(sample["path"]), width="stretch")
                    if st.button(f"{sample['icon']} {sample['label']}", key=f"sample_btn_{sample['name']}", width="stretch"):
                        st.session_state["selected_sample_bytes"] = sample["path"].read_bytes()
                        st.session_state["selected_sample_name"] = sample["name"]
                        st.session_state["last_prediction_result"] = None
                        st.session_state["last_prediction_image_hash"] = None
                        st.rerun()

    image_bytes: Optional[bytes] = None
    image_name: Optional[str] = None
    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        image_name = uploaded_file.name
        st.session_state["selected_sample_bytes"] = None
        st.session_state["selected_sample_name"] = None
    elif st.session_state.get("selected_sample_bytes") is not None:
        image_bytes = st.session_state["selected_sample_bytes"]
        image_name = st.session_state["selected_sample_name"]

    if image_bytes is None:
        st.info("👆 Upload an image above or open the sample gallery to see live AI classification.")
        return

    try:
        pil_image = load_image_safely(image_bytes)
    except ValueError as exc:
        st.error(f"**Invalid Image:** {exc}")
        return

    image_hash = hashlib.md5(image_bytes).hexdigest() + f"_{image_name}"

    st.divider()
    st.markdown('<div class="section-title">2. Image Preview &amp; Classification Controls</div>', unsafe_allow_html=True)

    prev_left, prev_right = st.columns([1.1, 1.2], gap="large")
    with prev_left:
        st.image(pil_image, caption=f"{image_name} ({pil_image.width}×{pil_image.height} px, {pil_image.mode})", width="stretch")
    with prev_right:
        st.markdown(
            f"""
            <div class="ui-card" style="padding: 1.05rem 1.15rem; font-size: 0.9rem; line-height: 1.6;">
                <div style="font-weight: 800; color: #0F172A; margin-bottom: 0.35rem;">Ready to Classify</div>
                <b>File:</b> {image_name}<br>
                <b>Original Size:</b> {pil_image.width} × {pil_image.height} px ({pil_image.mode})<br>
                <b>CNN Input Size:</b> {IMAGE_SIZE[0]} × {IMAGE_SIZE[1]} px RGB (normalized 0.0–1.0)<br>
                <b>Classes Checked:</b> All 10 CIFAR-10 categories
            </div>
            """,
            unsafe_allow_html=True,
        )
        b1, b2 = st.columns(2)
        with b1:
            predict_clicked = st.button("🔮 Predict Image", type="primary", width="stretch")
        with b2:
            if st.button("🔄 Clear / Reset", type="secondary", width="stretch"):
                st.session_state["selected_sample_bytes"] = None
                st.session_state["selected_sample_name"] = None
                st.session_state["last_prediction_result"] = None
                st.session_state["last_prediction_image_hash"] = None
                st.session_state["uploader_key"] += 1
                st.rerun()

        st.markdown(
            """
            <div class="disclaimer-box" style="margin-top: 0.7rem; font-size: 0.84rem;">
                <b>Note:</b> CIFAR-10 images are 32×32 pixels. Predictions on unrelated real-world
                photographs may be less accurate and are never guaranteed correct.
            </div>
            """,
            unsafe_allow_html=True,
        )

    if predict_clicked:
        with st.spinner("Preprocessing to 32×32 RGB and running CNN prediction..."):
            try:
                result = predict_image(model, pil_image)
                st.session_state["last_prediction_result"] = result
                st.session_state["last_prediction_image_hash"] = image_hash
                add_to_history(image_name or "uploaded_image", pil_image, result, image_hash)
            except Exception as exc:
                st.error(f"**Prediction Error:** Could not classify this image. Details: {exc}")
                return

    result = (
        st.session_state.get("last_prediction_result")
        if st.session_state.get("last_prediction_image_hash") == image_hash
        else None
    )
    if result is None:
        st.info("Click **🔮 Predict Image** above to run the trained CNN model on this image.")
        return

    st.divider()
    st.markdown('<div class="section-title">3. Classification Result</div>', unsafe_allow_html=True)

    left_col, right_col = st.columns([0.95, 1.35], gap="large")
    with left_col:
        st.markdown("#### Preprocessed Model Input (32×32 RGB)")
        nearest_enum = Image.Resampling.NEAREST if hasattr(Image, "Resampling") else Image.NEAREST
        vis_32 = result["preprocessed_image"].resize((224, 224), resample=nearest_enum)
        st.image(vis_32, caption="32×32 px (exact CNN input, enlarged for visibility)", width="stretch")
        st.markdown(
            f"""
            <div class="ui-card" style="padding: 0.9rem 1rem; font-size: 0.85rem; line-height: 1.55;">
                <b>Preprocessing Applied:</b><br>
                • Converted to <b>RGB</b> (3 color channels)<br>
                • Resized to <b>{IMAGE_SIZE[0]}×{IMAGE_SIZE[1]} pixels</b><br>
                • Normalized pixels: <b>0–255</b> → <b>0.0–1.0</b><br>
                • Input tensor shape: <b>(1, 32, 32, 3)</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        st.markdown(
            f"""
            <div class="prediction-banner">
                <div class="pred-label">Predicted Category</div>
                <div class="pred-class">{result['icon']} {result['predicted_class']}</div>
                <div class="pred-conf">Confidence: {result['confidence']:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if result["confidence"] < 50.0:
            st.warning("Low confidence (<50%). Do not rely on this prediction alone — the image may be ambiguous at 32×32 or outside the 10 CIFAR-10 classes.")
        elif result["confidence"] < 75.0:
            st.info("Moderate confidence. Review the Top 3 predictions below for close runners-up.")

        st.markdown("#### Top 3 Predictions")
        render_top3_bars(result["top_3"])
        st.markdown(
            f'<div class="ui-card" style="padding: 0.85rem 1rem; font-size: 0.86rem; color: #334155; margin-top: 0.7rem;"><b>About {result["predicted_class"]}:</b> {CLASS_DESCRIPTIONS[result["predicted_class"]]}</div>',
            unsafe_allow_html=True,
        )
        if metrics:
            st.caption(f"Reference: Evaluated test accuracy is **{metrics['test_accuracy']:.2f}%** on 10,000 CIFAR-10 test images.")

    st.markdown('<div class="section-title">4. Probability Distribution Across All 10 Categories</div>', unsafe_allow_html=True)
    fig = render_probability_chart(result["probabilities"], result["predicted_class"])
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    with st.expander("View exact numerical probabilities table"):
        df_probs = pd.DataFrame(
            [
                {"Class": f"{CLASS_ICONS[name]} {name}", "Probability (%)": round(prob, 4)}
                for name, prob in sorted(result["probabilities"].items(), key=lambda x: x[1], reverse=True)
            ]
        )
        st.dataframe(df_probs, width="stretch", hide_index=True)


def page_performance(metrics: Optional[Dict[str, Any]], history: Optional[Dict[str, Any]]) -> None:
    st.markdown("## 📊 Model Performance & Evaluation")
    st.write("All values and plots below come directly from evaluating the trained CNN on the untouched **10,000-image CIFAR-10 test set**.")

    if not metrics:
        st.warning("Evaluation metrics not found. Run `python train_model.py` and `python evaluate_model.py` first.")
        return

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("Test Accuracy", f"{metrics['test_accuracy']:.2f}%", f"{metrics['test_samples']:,} test images"),
        ("Test Loss", f"{metrics['test_loss']:.4f}", "Cross-entropy loss"),
        ("Best Val Accuracy", f"{metrics['best_val_accuracy']:.2f}%", f"Epoch {metrics['best_epoch']} / {metrics['epochs_completed']}"),
        ("Training Time", f"{metrics['training_time_seconds']:.1f}s", f"Device: {metrics['hardware']}"),
    ]
    for col, (lbl, val, sub) in zip((c1, c2, c3, c4), cards):
        with col:
            st.markdown(f'<div class="kpi-card"><div class="kpi-label">{lbl}</div><div class="kpi-value">{val}</div><div class="kpi-sub">{sub}</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">Training &amp; Validation Curves</div>', unsafe_allow_html=True)
    curves_path = RESULTS_DIR / "training_curves.png" if (RESULTS_DIR / "training_curves.png").exists() else TRAINING_CURVES_PATH
    if curves_path.exists():
        st.image(str(curves_path), width="stretch")

    st.markdown('<div class="section-title">Confusion Matrix &amp; Per-Class Accuracy</div>', unsafe_allow_html=True)
    m1, m2 = st.columns([1.05, 1.0])
    cm_path = RESULTS_DIR / "confusion_matrix.png" if (RESULTS_DIR / "confusion_matrix.png").exists() else CONFUSION_MATRIX_PATH
    pca_path = RESULTS_DIR / "per_class_accuracy.png" if (RESULTS_DIR / "per_class_accuracy.png").exists() else PER_CLASS_ACCURACY_PATH
    with m1:
        if cm_path.exists():
            st.image(str(cm_path), width="stretch")
    with m2:
        if pca_path.exists():
            st.image(str(pca_path), width="stretch")

    report = metrics.get("classification_report")
    if report:
        st.markdown('<div class="section-title">Classification Report (Precision, Recall &amp; F1-Score)</div>', unsafe_allow_html=True)
        rows = [
            {
                "Category": f"{CLASS_ICONS[cname]} {cname}",
                "Precision (%)": round(report[cname]["precision"] * 100, 2),
                "Recall (%)": round(report[cname]["recall"] * 100, 2),
                "F1-Score (%)": round(report[cname]["f1-score"] * 100, 2),
                "Test Samples": int(report[cname]["support"]),
            }
            for cname in CLASS_NAMES
            if cname in report
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    if history:
        with st.expander("View epoch-by-epoch training log"):
            n_ep = len(history.get("accuracy", []))
            st.dataframe(
                pd.DataFrame(
                    {
                        "Epoch": list(range(1, n_ep + 1)),
                        "Train Accuracy (%)": [round(x * 100, 2) for x in history.get("accuracy", [])],
                        "Val Accuracy (%)": [round(x * 100, 2) for x in history.get("val_accuracy", [])],
                        "Train Loss": [round(x, 4) for x in history.get("loss", [])],
                        "Val Loss": [round(x, 4) for x in history.get("val_loss", [])],
                    }
                ),
                width="stretch",
                hide_index=True,
            )


def page_history() -> None:
    st.markdown("## 🕘 Prediction History")
    st.write("Review all images classified during your current browser session.")
    history: List[Dict[str, Any]] = st.session_state["prediction_history"]
    if not history:
        st.info("No predictions yet in this session. Go to **Classify Image** to test an image!")
        return

    avg_conf = float(np.mean([h["confidence"] for h in history]))
    top_class = pd.Series([h["predicted_class"] for h in history]).mode().iloc[0]
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-label">Total Classified</div><div class="kpi-value">{len(history)}</div><div class="kpi-sub">Current session</div></div>', unsafe_allow_html=True)
    with s2:
        st.markdown(f'<div class="kpi-card"><div class="kpi-label">Average Confidence</div><div class="kpi-value">{avg_conf:.2f}%</div><div class="kpi-sub">Across session uploads</div></div>', unsafe_allow_html=True)
    with s3:
        st.markdown(f'<div class="kpi-card"><div class="kpi-label">Most Frequent Class</div><div class="kpi-value">{CLASS_ICONS.get(top_class, "")} {top_class}</div><div class="kpi-sub">Top predicted label</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)
    a1, a2, _ = st.columns([1.2, 1.4, 3.0])
    with a1:
        if st.button("🗑️ Clear History", type="secondary", width="stretch"):
            st.session_state["prediction_history"] = []
            st.session_state["last_classified_hash"] = None
            st.rerun()
    with a2:
        export_df = pd.DataFrame(
            [
                {
                    "Timestamp": h["timestamp"],
                    "Filename": h["filename"],
                    "Predicted Class": h["predicted_class"],
                    "Confidence (%)": h["confidence"],
                    "2nd Choice": h["runner_up"],
                    "2nd Confidence (%)": h["runner_up_conf"],
                    "3rd Choice": h["third_class"],
                    "3rd Confidence (%)": h["third_conf"],
                }
                for h in history
            ]
        )
        st.download_button("⬇️ Download History (CSV)", data=export_df.to_csv(index=False).encode("utf-8"), file_name="prediction_history.csv", mime="text/csv", width="stretch")

    st.divider()
    for idx, entry in enumerate(history):
        c_img, c_info, c_conf = st.columns([0.9, 3.4, 1.4], vertical_alignment="center")
        with c_img:
            st.image(entry["thumbnail"], width=78)
        with c_info:
            st.markdown(f"**{entry['icon']} {entry['predicted_class']}** &nbsp;·&nbsp; `{entry['filename']}`")
            st.markdown(f"<div class='history-meta'>Runner-up: {entry['runner_up']} ({entry['runner_up_conf']:.1f}%) | 3rd: {entry['third_class']} ({entry['third_conf']:.1f}%) | {entry['timestamp']}</div>", unsafe_allow_html=True)
        with c_conf:
            st.metric("Confidence", f"{entry['confidence']:.2f}%")
        if idx < len(history) - 1:
            st.markdown("<hr style='margin: 0.45rem 0; border-color: #E2E8F0;'>", unsafe_allow_html=True)


def page_dataset(dataset_info: Optional[Dict[str, Any]]) -> None:
    st.markdown("## 🗂️ CIFAR-10 Dataset Explorer")
    st.write("The official **CIFAR-10** dataset contains 60,000 labeled 32×32 RGB images across 10 balanced object categories.")
    c1, c2, c3, c4 = st.columns(4)
    total = dataset_info["total_images"] if dataset_info else 60000
    train_n = dataset_info["train_images"] if dataset_info else 50000
    test_n = dataset_info["test_images"] if dataset_info else 10000
    arch_mb = dataset_info.get("local_archive_size_mb", "—") if dataset_info else "—"
    for col, (lbl, val, sub) in zip(
        (c1, c2, c3, c4),
        [
            ("Total Images", f"{total:,}", "Balanced across 10 classes"),
            ("Training Set", f"{train_n:,}", "5,000 per category"),
            ("Test Set", f"{test_n:,}", "1,000 per category"),
            ("Resolution", "32×32", f"RGB • Archive: {arch_mb} MB"),
        ],
    ):
        with col:
            st.markdown(f'<div class="kpi-card"><div class="kpi-label">{lbl}</div><div class="kpi-value">{val}</div><div class="kpi-sub">{sub}</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)
    if SAMPLE_GRID_PATH.exists():
        st.markdown('<div class="section-title">Sample Images From All 10 Classes</div>', unsafe_allow_html=True)
        st.image(str(SAMPLE_GRID_PATH), width="stretch")

    if DATASET_SAMPLES_DIR.exists():
        st.markdown('<div class="section-title">Browse Saved Local Examples</div>', unsafe_allow_html=True)
        chosen = st.selectbox("Select a CIFAR-10 category:", CLASS_NAMES)
        class_dir = DATASET_SAMPLES_DIR / chosen.lower()
        if class_dir.exists():
            imgs = sorted(class_dir.glob("*.png"))
            if imgs:
                cols = st.columns(len(imgs))
                nearest_enum = Image.Resampling.NEAREST if hasattr(Image, "Resampling") else Image.NEAREST
                for col, img_path in zip(cols, imgs):
                    with col:
                        raw = Image.open(img_path)
                        st.image(raw.resize((160, 160), resample=nearest_enum), caption=f"{chosen} — {img_path.name}", width="stretch")
            st.caption(CLASS_DESCRIPTIONS[chosen])


def page_how_it_works() -> None:
    st.markdown("## ⚙️ How CNN Works")
    st.write("A simple step-by-step explanation of how the Convolutional Neural Network classifies an uploaded image.")
    if ARCHITECTURE_DIAGRAM_PATH.exists():
        st.markdown('<div class="section-title">CNN Architecture Diagram</div>', unsafe_allow_html=True)
        st.image(str(ARCHITECTURE_DIAGRAM_PATH), width="stretch")

    steps = [
        ("1. Image Upload", "You upload a JPG, JPEG, or PNG image. Pillow safely decodes it and fixes camera orientation."),
        ("2. Preprocessing", "RGB conversion (handles RGBA/Grayscale too), resize to 32×32 px, and normalize pixels to [0.0, 1.0]."),
        ("3. Convolution & ReLU", "3×3 filters scan the image to learn edges, textures, colors, and higher-level object patterns."),
        ("4. BatchNorm, Pooling & Dropout", "BatchNorm stabilizes learning, MaxPooling shrinks spatial maps (32→16→8→4), and Dropout reduces overfitting."),
        ("5. Dense & Softmax", "Extracted features pass to Dense(128) and finally Softmax(10) to output probabilities summing to 100%."),
        ("6. Results & History", "The highest probability class is highlighted alongside Top-3 bars, 10-class chart, and session history."),
    ]
    c1, c2 = st.columns(2)
    for idx, (title, desc) in enumerate(steps):
        with (c1 if idx % 2 == 0 else c2):
            st.markdown(f'<div class="ui-card" style="min-height: 115px;"><div style="font-weight: 800; color: #1D4ED8; font-size: 1rem;">{title}</div><div style="font-size: 0.89rem; color: #334155; margin-top: 0.35rem; line-height: 1.5;">{desc}</div></div>', unsafe_allow_html=True)


def page_about(metrics: Optional[Dict[str, Any]]) -> None:
    st.markdown("## ℹ️ About Model & Project")
    st.markdown(
        """
        <div class="ui-card">
            <h3 style="margin-top: 0; color: #0F172A;">IMAGE CLASSIFICATION SYSTEM (CNN &amp; CIFAR-10)</h3>
            <p style="color: #334155; line-height: 1.65;">
                An end-to-end Deep Learning college project built with Python, TensorFlow/Keras, and Streamlit.
                It downloads the official CIFAR-10 dataset, trains a regularized Convolutional Neural Network,
                evaluates it honestly on 10,000 unseen test images, and deploys real-time predictions in a clean web interface.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div class="ui-card">
                <h4 style="margin-top: 0; color: #1D4ED8;">🎯 Project Objectives</h4>
                <ul style="color: #334155; line-height: 1.7; font-size: 0.92rem;">
                    <li>Train a genuine CNN on the 60,000-image CIFAR-10 dataset.</li>
                    <li>Evaluate real accuracy, loss, precision, recall, F1, and confusion matrix.</li>
                    <li>Deliver a modern Streamlit UI with JPG/JPEG/PNG uploads and charts.</li>
                    <li>Document architecture, testing, limitations, and PDF report honestly.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="ui-card">
                <h4 style="margin-top: 0; color: #1D4ED8;">🛠️ Technology Stack</h4>
                <ul style="color: #334155; line-height: 1.7; font-size: 0.92rem;">
                    <li><b>Language:</b> Python 3.14</li>
                    <li><b>Deep Learning:</b> TensorFlow / Keras (CNN)</li>
                    <li><b>Dataset:</b> CIFAR-10 (60,000 32×32 RGB images)</li>
                    <li><b>UI &amp; Viz:</b> Streamlit, Matplotlib, Pandas, NumPy, Pillow, scikit-learn</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown(
        """
        <div class="ui-card">
            <h4 style="margin-top: 0; color: #B45309;">⚠️ Honest Limitations</h4>
            <ul style="color: #334155; line-height: 1.65; font-size: 0.92rem;">
                <li><b>32×32 Input Size:</b> Fine textures from high-resolution smartphone photos are lost when resized.</li>
                <li><b>Fixed 10 Classes:</b> Unrelated objects must still map to the closest of the 10 CIFAR-10 labels.</li>
                <li><b>Low Confidence Warning:</b> Always inspect the Top-3 probabilities when confidence is below 75%.</li>
            </ul>
            <h4 style="margin-top: 0.8rem; color: #059669;">🚀 Future Scope</h4>
            <ul style="color: #334155; line-height: 1.65; font-size: 0.92rem;">
                <li>Transfer Learning (MobileNetV2 / EfficientNet) for high-resolution images.</li>
                <li>Grad-CAM visual heatmaps explaining which pixels drove the prediction.</li>
                <li>SQLite-backed persistent prediction history and webcam live capture.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if metrics:
        st.caption(
            f"TensorFlow {metrics['tensorflow_version']} | Test Accuracy: {metrics['test_accuracy']:.2f}% "
            f"| Test Loss: {metrics['test_loss']:.4f} | Params: {metrics['total_parameters']:,}"
        )


def main() -> None:
    init_session_state()
    metrics = get_model_metrics()
    history = get_training_history()
    dataset_info = get_dataset_info()
    model_ready = MODEL_PATH.exists()

    page = render_sidebar(metrics, model_ready)
    if page == "🏠 Home":
        page_home(metrics, dataset_info)
    elif page == "🔍 Classify Image":
        page_classify(metrics)
    elif page == "📊 Model Performance":
        page_performance(metrics, history)
    elif page == "🕘 Prediction History":
        page_history()
    elif page == "🗂️ Dataset Explorer":
        page_dataset(dataset_info)
    elif page == "⚙️ How CNN Works":
        page_how_it_works()
    elif page == "ℹ️ About Model & Project":
        page_about(metrics)


if __name__ == "__main__":
    main()
