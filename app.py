import json
from pathlib import Path
import numpy as np
import tensorflow as tf
import keras
import streamlit as st
import matplotlib
from PIL import Image, ImageOps

HERE = Path(__file__).parent

@st.cache_resource                       # load the model only once
def load():
    model = keras.models.load_model(HERE / "plant_model.keras")
    names = json.loads((HERE / "class_names.json").read_text())
    return model, names

def grad_cam(model, batch, class_id):
    base = model.get_layer("efficientnetb0")
    with tf.GradientTape() as tape:
        features = base(batch, training=False)
        tape.watch(features)
        # use the score before softmax: softmax flattens gradients when confidence is high
        dense = model.layers[-1]
        pooled = tf.reduce_mean(features, axis=(1, 2))
        score = tf.matmul(pooled, dense.kernel)[:, class_id] + dense.bias[class_id]
    grads = tape.gradient(score, features)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    heat = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))[0]
    return (heat / (tf.reduce_max(heat) + 1e-8)).numpy()

ADVICE = {
    "healthy": "No disease detected. Keep monitoring the plant.",
    "late_blight": "Act quickly: remove infected plants and ask about a suitable fungicide.",
    "early_blight": "Remove affected lower leaves, avoid wetting foliage, ask about a fungicide.",
    "bacterial": "Remove infected leaves, avoid overhead watering, ask about copper-based sprays.",
    "virus": "No cure. Remove infected plants, clean tools and hands, and control insect pests.",
    "greening": "No cure. Report it to your agriculture office and control psyllid insects.",
    "mite": "Check leaf undersides, rinse with water, ask about a miticide.",
    "mildew": "Improve air flow and ask about a suitable fungicide.",
    "other": "Remove affected leaves, improve air flow, ask about a suitable fungicide.",
}

def advice(label):
    text = label.lower()
    for key in ["healthy", "late_blight", "early_blight", "bacterial", "virus",
                "greening", "mite", "mildew"]:
        if key in text:
            return ADVICE[key]
    return ADVICE["other"]

st.title("Plant Disease Detector")
file = st.file_uploader("Upload a photo of one leaf", type=["jpg", "jpeg", "png"])

if file:
    model, names = load()
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    batch = tf.image.resize(np.array(image), (224, 224))[None]
    probs = model.predict(batch, verbose=0)[0]
    best = int(probs.argmax())
    label = names[best]

    plant, _, disease = label.partition("___")
    st.subheader(f"{plant.replace('_', ' ')}: {disease.replace('_', ' ')}")
    st.write(f"Confidence: {probs[best]:.1%}")
    st.info(advice(label))

    heat = grad_cam(model, batch, best)
    small = image.resize((224, 224))
    colour = matplotlib.colormaps["jet"](heat)[..., :3]
    colour = Image.fromarray((colour * 255).astype("uint8")).resize((224, 224), Image.BICUBIC)
    # tint only the areas that mattered, so the rest of the leaf stays visible
    mask = Image.fromarray((heat * 255).astype("uint8")).resize((224, 224), Image.BICUBIC)
    mask = mask.point(lambda v: int(v * 0.6))
    left, right = st.columns(2)
    left.image(small, caption="Your photo")
    right.image(Image.composite(colour, small, mask), caption="Where the model looked (Grad-CAM)")
    st.caption("Student project. It only knows the plants it was trained on. "
               "Confirm with a local agriculture expert before treating crops.")
