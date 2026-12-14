"""Streamlit interface for the trained CIFAR-10 image classifier."""
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from data_loader import CLASS_NAMES

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "cnn_model.keras"

st.set_page_config(page_title="CNN Image Classifier", page_icon="🖼️", layout="wide")
st.title("🖼️ CNN Image Classification")
st.write("Upload an image to see which CIFAR-10 category the trained CNN predicts.")
st.caption("Dataset: CIFAR-10 • 10 classes • 32 × 32 colour images")

@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return tf.keras.models.load_model(MODEL_PATH)
    return None

model = load_model()
if model is None:
    st.warning("The trained model is not available yet. Install requirements, then run `python train.py`.")
    st.stop()

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    left, right = st.columns([1, 1])
    with left:
        st.image(image, caption="Uploaded image", use_container_width=True)
    resized = image.resize((32, 32))
    array = np.asarray(resized, dtype=np.float32)[None, ...]
    probabilities = model.predict(array, verbose=0)[0]
    order = np.argsort(probabilities)[::-1]

    with right:
        best = int(order[0])
        st.subheader(f"Prediction: {CLASS_NAMES[best].title()}")
        st.metric("Confidence", f"{probabilities[best]:.1%}")
        st.write("Top predictions")
        for index in order[:5]:
            st.write(f"**{CLASS_NAMES[index].title()}** — {probabilities[index]:.1%}")
            st.progress(float(probabilities[index]))

    st.info(
        "This model was trained on CIFAR-10's small 32×32 images. "
        "Predictions on unrelated real-world photos may be unreliable."
    )

st.divider()
st.subheader("Evaluation files")
report_path = ROOT / "results" / "classification_report.txt"
matrix_path = ROOT / "results" / "confusion_matrix.png"
history_path = ROOT / "results" / "training_history.png"
if report_path.exists():
    st.text(report_path.read_text(encoding="utf-8"))
else:
    st.caption("Run `python evaluate.py` to generate the classification report.")
if matrix_path.exists():
    st.image(str(matrix_path), caption="Confusion matrix", use_container_width=True)
if history_path.exists():
    st.image(str(history_path), caption="Training accuracy", use_container_width=True)
