"""Grad-CAM and recommendations (used by the app)."""
import numpy as np, tensorflow as tf
from matplotlib import colormaps
from PIL import Image

def gradcam(model, batch, layer="top_activation"):
    grad_model = tf.keras.Model(model.inputs, [model.get_layer(layer).output, model.output])
    with tf.GradientTape() as tape:
        conv, preds = grad_model(batch, training=False)
        preds = preds[0] if isinstance(preds, list) else preds
        idx = int(tf.argmax(preds[0]))
        score = preds[:, idx]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * weights[:, None, None, :], axis=-1))[0]
    cam = (cam / (tf.reduce_max(cam) + 1e-8)).numpy()
    return cam, preds[0].numpy()

def overlay(image, cam, alpha=0.4):
    heat = (colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    return Image.blend(image, Image.fromarray(heat).resize(image.size), alpha)

# First matching keyword wins. General guidance only.
ADVICE = {
    "healthy": "No disease detected. Keep monitoring the crop.",
    "virus": "No spray cures a viral disease. Remove infected plants and control insect carriers.",
    "greening": "No cure. Report it to your agriculture office and control psyllid insects.",
    "bacterial": "Remove affected leaves, avoid overhead watering, ask about a copper-based bactericide.",
    "mite": "Check leaf undersides and ask about a suitable miticide or insecticidal soap.",
    "blight": "Remove infected leaves, avoid wetting foliage, ask about a suitable fungicide.",
}
DEFAULT = "Remove badly affected leaves, improve airflow and ask about a suitable fungicide."

def recommend(label):
    low = label.lower()
    tip = next((v for k, v in ADVICE.items() if k in low), DEFAULT)
    if "healthy" not in low:
        tip += " Confirm with a local agricultural officer before applying any chemical."
    return tip
