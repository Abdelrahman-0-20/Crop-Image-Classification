"""Streamlit app for the Crop Image Classification project.

Run from the project root (or anywhere) with:

    streamlit run app/streamlit_app.py

The app classifies crop images with the trained PyTorch model (30 classes).
It never crashes on a missing checkpoint: a friendly error and the training
command are shown instead.

Tabs
----
* 🔍 Classify — single-image classification with preview and top-5 chart.
* 📁 Batch   — multi-image classification with CSV export.
* ℹ️ Model Card — checkpoint metadata, class list, limitations & responsible use.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Entry-point bootstrap: make the project root importable before config/src.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

import config
from src.inference import CropClassifier

st.set_page_config(
    page_title="Crop Image Classification",
    layout="wide",
)

# Tasteful, minimal custom styling.
st.markdown(
    """
    <style>
    .crop-title { font-size: 2.2rem; font-weight: 700; margin: 0.2rem 0 0.1rem 0; }
    .crop-sub   { color: #6b7280; font-size: 0.95rem; margin-bottom: 0.8rem; }
    .stAlert > div { padding: 0.6rem 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

TRAIN_COMMAND = "python scripts/train.py"
DEVICE = "cpu"


# ---------------------------------------------------------------------------
# Model loading (cached across reruns and sessions)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading crop classifier…")
def load_classifier(model_path: str, device: str = DEVICE) -> CropClassifier:
    """Load the model checkpoint exactly once per Streamlit server process."""
    return CropClassifier(model_path=model_path, device=device)


def get_classifier() -> tuple[CropClassifier | None, str | None]:
    """Return ``(classifier, error_message)`` without ever crashing the app."""
    try:
        return load_classifier(str(config.MODEL_PATH), DEVICE), None
    except FileNotFoundError as exc:
        return None, str(exc)
    except Exception as exc:  # noqa: BLE001 - user-facing app must not crash
        return None, f"Unexpected error while loading the model: {exc}"


def show_missing_model(error: str | None) -> None:
    """Friendly missing-checkpoint message used across all tabs."""
    st.error(error or f"Model checkpoint not found at {config.MODEL_PATH}.")
    st.markdown("Train the model first, then reload this page:")
    st.code(TRAIN_COMMAND, language="bash")


# ---------------------------------------------------------------------------
# Shared result rendering
# ---------------------------------------------------------------------------
def prediction_dataframe(result: dict) -> pd.DataFrame:
    """Top-k prediction dict list as a display-ready DataFrame."""
    rows = [
        {
            "Class": entry["class"],
            "Confidence": f"{entry['confidence'] * 100:.1f}%",
        }
        for entry in result["top_k"]
    ]
    return pd.DataFrame(rows)


def show_prediction(result: dict, threshold: float) -> None:
    """Render one prediction: big class, confidence, top-5 chart, top-k table."""
    confidence = result["confidence"]

    left, right = st.columns([2, 1])
    with left:
        st.markdown(
            f"<div class='crop-title'>{result['predicted_class'].title()}</div>"
            "<div class='crop-sub'>predicted crop class</div>",
            unsafe_allow_html=True,
        )
    with right:
        st.metric("Confidence", f"{confidence * 100:.1f}%")

    if confidence < threshold:
        st.warning(
            f"Low confidence ({confidence * 100:.1f}% < {threshold * 100:.0f}%). "
            "This prediction should be reviewed by a human before it is used."
        )

    st.subheader("Top predictions")
    chart = pd.Series(
        {entry["class"]: entry["confidence"] for entry in result["top_k"]}
    )
    st.bar_chart(chart, horizontal=True)
    st.dataframe(prediction_dataframe(result), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Tab: 🔍 Classify
# ---------------------------------------------------------------------------
def tab_classify(classifier: CropClassifier | None, error: str | None, threshold: float) -> None:
    """Single-image classification tab (auto-predicts on upload)."""
    st.subheader("Classify a crop image")
    st.caption("Upload one JPG/JPEG/PNG image — it is classified automatically.")

    uploaded = st.file_uploader(
        "Crop image",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
        key="single_uploader",
    )
    if uploaded is None:
        st.info("No image uploaded yet.")
        return

    st.image(uploaded, caption=uploaded.name, width=420)

    if classifier is None:
        show_missing_model(error)
        return

    try:
        result = classifier.predict(uploaded, top_k=config.DEFAULT_TOP_K)
    except ValueError as exc:
        st.error(f"Could not read that image: {exc}")
        return

    show_prediction(result, threshold)


# ---------------------------------------------------------------------------
# Tab: 📁 Batch
# ---------------------------------------------------------------------------
def tab_batch(classifier: CropClassifier | None, error: str | None) -> None:
    """Multi-image classification tab with CSV export."""
    st.subheader("Batch classification")
    st.caption("Upload several JPG/JPEG/PNG images and export the results as CSV.")

    uploads = st.file_uploader(
        "Crop images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_uploader",
    )
    if not uploads:
        st.info("No images uploaded yet.")
        return

    if classifier is None:
        show_missing_model(error)
        return

    rows: list[dict] = []
    with st.spinner(f"Classifying {len(uploads)} image(s)…"):
        for file in uploads:
            try:
                result = classifier.predict(file, top_k=1)
                rows.append(
                    {
                        "file": file.name,
                        "predicted_class": result["predicted_class"],
                        "confidence": result["confidence"],
                    }
                )
            except (ValueError, OSError) as exc:
                rows.append(
                    {
                        "file": file.name,
                        "predicted_class": "unreadable",
                        "confidence": None,
                    }
                )
                st.warning(f"{file.name}: {exc}")

    frame = pd.DataFrame(rows, columns=["file", "predicted_class", "confidence"])
    st.dataframe(
        frame,
        width="stretch",
        hide_index=True,
        column_config={
            "file": st.column_config.TextColumn("File"),
            "predicted_class": st.column_config.TextColumn("Predicted class"),
            "confidence": st.column_config.NumberColumn("Confidence", format="percent"),
        },
    )

    st.download_button(
        "Download results as CSV",
        data=frame.to_csv(index=False),
        file_name="crop_predictions.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Tab: ℹ️ Model Card
# ---------------------------------------------------------------------------
def tab_model_card(classifier: CropClassifier | None, error: str | None) -> None:
    """Model card tab: metadata, class list, how it works, limitations."""
    st.subheader("Model Card")

    if classifier is None:
        show_missing_model(error)
        return

    meta = classifier.metadata
    metrics = meta.get("metrics", {})

    st.markdown("#### Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Architecture", meta["arch"])
    col2.metric("Classes", meta["num_classes"])
    col3.metric("Val accuracy", f"{float(metrics.get('val_accuracy', 0.0)) * 100:.1f}%")
    col4.metric("Val macro F1", f"{float(metrics.get('val_macro_f1', 0.0)):.3f}")

    col5, col6, col7 = st.columns(3)
    col5.metric("Image size", f"{meta['image_size']}×{meta['image_size']}")
    col6.metric("Trained at", str(meta["trained_at"]))
    col7.metric("Torch version", str(meta["torch_version"]))

    st.markdown("#### Class list")
    st.markdown(
        ", ".join(f"`{name}`" for name in classifier.class_names)
    )

    st.markdown("#### How it works")
    st.markdown(
        "* **Transfer learning** on a pretrained image backbone (ImageNet weights); "
        "the classifier head is trained on the crop dataset, then the full network is fine-tuned.\n"
        f"* Every image is resized to **{meta['image_size']}×{meta['image_size']}** and normalized with "
        "**ImageNet mean/std** (`[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`) — "
        "the inference transform matches the training/eval pipeline exactly.\n"
        "* The model outputs softmax probabilities over the crop classes; the highest-scoring "
        "class is the prediction and the top-k scores are shown as confidence."
    )

    st.markdown("#### Limitations & Responsible Use")
    st.markdown(
        "* This model classifies **crop TYPE only** — it is **NOT** a plant-disease "
        "diagnosis tool and **NOT** agronomic advice. Do not base treatment, "
        "spraying, or harvest decisions on its output alone.\n"
        "* The dataset is ~829 web images, which introduces **lighting, background, "
        "and geographic bias**; accuracy may drop on photos taken in conditions "
        "differing from the training data.\n"
        "* **Low-confidence outputs should be reviewed by a human** before being "
        "recorded or acted upon.\n"
        "* Predictions describe the dominant crop visible in the image; mixed-cropping "
        "scenes or close-up leaf photos may be unreliable."
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar(threshold_default: float) -> float:
    """Sidebar: model status, device, low-confidence threshold slider."""
    with st.sidebar:
        st.title("Crop Classifier")
        st.caption("Crop image classification · 30 classes")

        classifier, error = get_classifier()
        if classifier is None:
            st.error("Model checkpoint missing")
            st.code(TRAIN_COMMAND, language="bash")
        else:
            st.success("Model loaded OK")

        st.markdown(f"**Device:** `{DEVICE}`")
        threshold = st.slider(
            "Low-confidence threshold",
            min_value=0.0,
            max_value=1.0,
            value=threshold_default,
            step=0.05,
            help="Predictions below this confidence are flagged for human review.",
        )
        st.caption(f"Checkpoint: `{config.MODEL_PATH.name}`")
    return threshold


# ---------------------------------------------------------------------------
# App entry point
# ---------------------------------------------------------------------------
def main() -> None:
    """Render the whole app."""
    threshold = render_sidebar(float(config.LOW_CONFIDENCE_THRESHOLD))
    classifier, error = get_classifier()

    classify_tab, batch_tab, card_tab = st.tabs(["Classify", "Batch", "Model Card"])
    with classify_tab:
        tab_classify(classifier, error, threshold)
    with batch_tab:
        tab_batch(classifier, error)
    with card_tab:
        tab_model_card(classifier, error)


if __name__ == "__main__":
    main()
