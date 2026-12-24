"""Train and evaluate. Run on a GPU (e.g. Google Colab):
   python train.py --model effnet      (or --model baseline)"""
import argparse, json, pathlib
import numpy as np, tensorflow as tf, kagglehub, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from tensorflow.keras import layers

SIZE, BATCH, SEED = 224, 32, 42
ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["baseline", "effnet"], default="effnet")
args = ap.parse_args()
tf.keras.utils.set_random_seed(SEED)

# 1. Data: 38-class PlantVillage, colour images
root = pathlib.Path(kagglehub.dataset_download("abdallahalidev/plantvillage-dataset"))
data = next(p for p in root.rglob("color") if p.is_dir())
classes = sorted(p.name for p in data.iterdir() if p.is_dir())
files, labels = [], []
for i, c in enumerate(classes):
    for f in sorted((data / c).iterdir()):
        if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            files.append(str(f)); labels.append(i)
print(len(files), "images,", len(classes), "classes, TensorFlow", tf.__version__)

# 70 / 15 / 15 stratified split
x_tr, x_tmp, y_tr, y_tmp = train_test_split(files, labels, test_size=0.3, stratify=labels, random_state=SEED)
x_va, x_te, y_va, y_te = train_test_split(x_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)

def load(path, y):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return tf.image.resize(img, (SIZE, SIZE)), y

def make(x, y, train=False):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if train:
        ds = ds.shuffle(len(x), seed=SEED)
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(tf.data.AUTOTUNE)

train, val, test = make(x_tr, y_tr, True), make(x_va, y_va), make(x_te, y_te)

# 2. Model (augmentation is active only during training)
inputs = tf.keras.Input((SIZE, SIZE, 3))
x = layers.RandomFlip("horizontal_and_vertical")(inputs)
x = layers.RandomRotation(0.15)(x)
x = layers.RandomZoom(0.15)(x)
x = layers.RandomBrightness(0.15)(x)

if args.model == "effnet":
    # Keras EfficientNet expects 0-255 pixels; it rescales internally
    base = tf.keras.applications.EfficientNetB0(include_top=False, input_tensor=x, weights="imagenet")
    for l in base.layers:
        l.trainable = False
    x = layers.GlobalAveragePooling2D()(base.output)
else:
    x = layers.Rescaling(1 / 255)(x)
    for n in (32, 64, 128):
        x = layers.Conv2D(n, 3, activation="relu", padding="same")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)
model = tf.keras.Model(inputs, layers.Dense(len(classes), activation="softmax")(x))
out = f"{args.model}.keras"

def fit(lr, epochs):
    model.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", ["accuracy"])
    model.fit(train, validation_data=val, epochs=epochs, callbacks=[
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])

fit(1e-3, 8 if args.model == "effnet" else 15)
if args.model == "effnet":  # fine-tune the top layers, keeping BatchNorm frozen
    for l in base.layers[-30:]:
        if not isinstance(l, layers.BatchNormalization):
            l.trainable = True
    fit(1e-5, 6)

model.save(out)
json.dump(classes, open("classes.json", "w"))

# 3. Evaluation on the untouched test set
pred = np.argmax(model.predict(test), axis=1)
report = classification_report(y_te, pred, target_names=classes, digits=4)
print(report)
open(f"{args.model}_report.txt", "w").write(report)
fig, ax = plt.subplots(figsize=(20, 20))
ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=classes, ax=ax,
                                        xticks_rotation=90, colorbar=False)
plt.tight_layout()
plt.savefig(f"{args.model}_confusion_matrix.png", dpi=120)
