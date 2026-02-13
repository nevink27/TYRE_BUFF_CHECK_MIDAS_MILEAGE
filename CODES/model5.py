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
    BatchNormalization, GlobalAveragePooling2D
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
SAVE_PATH = r"D:\MIDAS\PROJECT2\LESS\mobilenetv2_industrial_12_final.keras"

CONFIDENCE_THRESHOLD = 0.55  # reduced for industrial calibration

# ======================================================
# RANDOMIZED CENTER COLOR SUPPRESSION (NO POSITION LEAK)
# ======================================================
def neutralize_center_color(img):
    h, w, _ = img.shape

    strip_width = np.random.randint(int(0.08 * w), int(0.18 * w))
    jitter = np.random.randint(-int(0.05 * w), int(0.05 * w))

    start = (w - strip_width) // 2 + jitter
    start = max(0, start)
    end = min(w, start + strip_width)

    center = img[:, start:end, :]
    gray = cv2.cvtColor(center.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray = np.stack([gray, gray, gray], axis=-1)

    img[:, start:end, :] = gray
    return img

def industrial_preprocess(x):
    x = neutralize_center_color(x)
    x = preprocess_input(x)
    return x

# ======================================================
# DATA GENERATORS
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

# ======================================================
# CLASS WEIGHTS
# ======================================================
y_train = train_gen.classes

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)

class_weights = {i: w for i, w in enumerate(weights)}

print("\nClass Weights:")
for k, v in class_weights.items():
    print(f"{labels[k]}: {v:.2f}")

# ======================================================
# FOCAL LOSS (FIXES WEAK CLASSES)
# ======================================================
def focal_loss(gamma=2.0, alpha=0.5):
    def loss(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0)
        ce = -y_true * tf.math.log(y_pred)
        weight = alpha * tf.pow(1 - y_pred, gamma)
        return tf.reduce_sum(weight * ce, axis=1)
    return loss

# ======================================================
# MODEL
# ======================================================
base_model = MobileNetV2(
    include_top=False,
    weights="imagenet",
    input_shape=(*IMG_SIZE, 3)
)
base_model.trainable = False  # IMPORTANT

x = base_model.output

x = Conv2D(256, 3, padding="same", activation="relu")(x)
x = BatchNormalization()(x)
x = MaxPooling2D()(x)

x = Conv2D(256, 3, padding="same", activation="relu")(x)
x = BatchNormalization()(x)
x = MaxPooling2D()(x)

x = GlobalAveragePooling2D()(x)
x = Dense(512, activation="relu")(x)
x = Dropout(0.4)(x)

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
    loss=focal_loss(gamma=2.0, alpha=0.5),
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
# EVALUATION WITH INDUSTRIAL REJECTION
# ======================================================
val_gen.reset()

probs = model.predict(val_gen)
max_probs = np.max(probs, axis=1)
preds = np.argmax(probs, axis=1)
true = val_gen.classes

preds_industrial = []
for p, conf in zip(preds, max_probs):
    if conf < CONFIDENCE_THRESHOLD:
        preds_industrial.append(-1)  # UNKNOWN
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
plt.title("Industrial Confusion Matrix (Confident Predictions)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.tight_layout()
plt.show()
