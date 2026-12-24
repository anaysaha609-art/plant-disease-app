import json, time
import numpy as np, streamlit as st, tensorflow as tf
from PIL import Image, ImageOps
from utils import gradcam, overlay, recommend

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿")

@st.cache_resource
def load():
    return tf.keras.models.load_model("effnet.keras"), json.load(open("classes.json"))

st.title("🌿 Plant Disease Detector")
st.caption("Upload a clear photo of a single leaf. Only the crops in the training data are supported.")
file = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"])

if file:
    model, classes = load()
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    batch = tf.image.resize(np.array(img)[None], (224, 224))
    start = time.time()
    cam, probs = gradcam(model, batch)
    elapsed = time.time() - start
    top = int(probs.argmax())
    name = classes[top].replace("___", " - ").replace("_", " ")

    st.subheader(name)
    st.metric("Confidence", f"{probs[top]:.1%}")
    if probs[top] < 0.6:
        st.warning("Low confidence. Try a clearer photo or get an expert opinion.")
    else:
        st.info(recommend(classes[top]))
    left, right = st.columns(2)
    left.image(img, caption="Your image")
    right.image(overlay(img, cam), caption="Grad-CAM: where the model looked")
    st.caption(f"Prediction + heatmap time: {elapsed:.2f} s")
