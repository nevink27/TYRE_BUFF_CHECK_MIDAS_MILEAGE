import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, Dropout, Conv2D, MaxPooling2D,
    Flatten
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# ======================================================
# GPU OPTIMIZATION
# ======================================================
tf.keras.mixed_precision.set_global_policy("mixed_float16")

# ======================================================
# CONFIG
# ======================================================
IMG_SIZE = (384, 384)
BATCH_SIZE = 8
EPOCHS = 25

TRAIN_DIR = r"D:\MIDAS\PROJECT2\TRAIN"
VAL_DIR   = r"D:\MIDAS\PROJECT2\LESS\TEST"
SAVE_PATH = r"D:\MIDAS\PROJECT2\LESS\mobilenetv2_eleven_industrial.keras"

CONFIDENCE_THRESHOLD = 0.65

# ======================================================
# CENTER STRIPE NEUTRALIZATION
# ======================================================
def neutralize_center_color(img):
    h, w, _ = img.shape
    strip_width = int(w * 0.10)
    start = (w - strip_width) // 2
    end = start + strip_width

    gray_strip = cv2.cvtColor(img[:, start:end], cv2.COLOR_RGB2GRAY)
    gray_strip = np.stack([gray_strip] * 3, axis=-1)

    img = img.copy()
    img[:, start:end] = gray_strip
    return img

# ======================================================
# 🔥 INDUSTRIAL PREPROCESS (PATTERN-ONLY)
# ======================================================
def industrial_preprocess(x):
    # 1️⃣ Remove centre markings
    x = neutralize_center_color(x)

    # 2️⃣ Kill ALL colour information
    gray = cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_RGB2GRAY)

    # 3️⃣ Extract tread edges (geometry)
    edges = cv2.Canny(gray, 50, 150)

    # 4️⃣ Combine texture + edges
    pattern = cv2.addWeighted(gray, 0.7, edges, 0.3, 0)

    # 5️⃣ Convert back to 3-channel
    pattern = np.stack([pattern, pattern, pattern], axis=-1)

    # 6️⃣ Normalize
    pattern = preprocess_input(pattern.astype(np.float32))

    return pattern

# ======================================================
# DATA GENERATORS (INDUSTRIAL SAFE)
# ======================================================
train_datagen = ImageDataGenerator(
    preprocessing_function=industrial_preprocess,
    rotation_range=8,
    width_shift_range=0.08,
    height_shift_range=0.08,
    zoom_range=0.15,
    brightness_range=[0.7, 1.3],
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    preprocessing_function=industrial_preprocess
)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)

val_gen = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

NUM_CLASSES = train_gen.num_classes
labels = list(train_gen.class_indices.keys())

print("\nClass Order:")
for i, l in enumerate(labels):
    print(i, l)

# ======================================================
# CLASS WEIGHTS (MANDATORY)
# ======================================================
y_train = train_gen.classes

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)

class_weights = {i: w for i, w in enumerate(weights)}

# ======================================================
# MODEL – SHAPE-PRESERVING HEAD
# ======================================================
base_model = MobileNetV2(
    include_top=False,
    weights="imagenet",
    input_shape=(*IMG_SIZE, 3)
)
base_model.trainable = False  # ❌ DO NOT FINE-TUNE

x = base_model.output

x = Conv2D(256, 3, padding="same", activation="relu")(x)
x = MaxPooling2D()(x)

x = Conv2D(256, 3, padding="same", activation="relu")(x)
x = MaxPooling2D()(x)

x = Flatten()(x)
x = Dense(512, activation="relu")(x)
x = Dropout(0.5)(x)

output = Dense(
    NUM_CLASSES,
    activation="softmax",
    dtype="float32"
)(x)

model = Model(base_model.input, output)

# ======================================================
# COMPILE & TRAIN
# ======================================================
model.compile(
    optimizer=Adam(1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[
        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True
        )
    ]
)

model.save(SAVE_PATH)

# ======================================================
# INDUSTRIAL EVALUATION (WITH REJECTION)
# ======================================================
val_gen.reset()

probs = model.predict(val_gen)
max_probs = np.max(probs, axis=1)
preds = np.argmax(probs, axis=1)
true = val_gen.classes

preds_industrial = []
for p, conf in zip(preds, max_probs):
    if conf < CONFIDENCE_THRESHOLD:
        preds_industrial.append(-1)
    else:
        preds_industrial.append(p)

mask = np.array(preds_industrial) != -1

print("\n=== INDUSTRIAL CLASSIFICATION REPORT (CONFIDENT ONLY) ===")
print(classification_report(
    true[mask],
    np.array(preds_industrial)[mask],
    target_names=labels,
    zero_division=0
))

# ======================================================
# CONFUSION MATRIX
# ======================================================
cm = confusion_matrix(true[mask], np.array(preds_industrial)[mask])

plt.figure(figsize=(12, 10))
plt.imshow(cm, cmap="Blues")
plt.title("Industrial Confusion Matrix (Pattern-Only)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.tight_layout()
plt.show()
