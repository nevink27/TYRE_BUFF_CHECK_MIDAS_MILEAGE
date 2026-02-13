import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, Dropout, BatchNormalization,
    GlobalAveragePooling2D
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

print("TensorFlow Version:", tf.__version__)

# ======================================================
# MIXED PRECISION
# ======================================================
tf.keras.mixed_precision.set_global_policy("mixed_float16")

# ======================================================
# CONFIG
# ======================================================
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS_FROZEN = 8
EPOCHS_FINE = 15

TRAIN_DIR = r"D:\MIDAS\PROJECT2\TRAIN"
VAL_DIR   = r"D:\MIDAS\PROJECT2\LESS\TEST"
SAVE_PATH = r"D:\MIDAS\PROJECT2\LESS\mobilenetv2_industrial_15_optimized.keras"

CONFIDENCE_THRESHOLD = 0.35  # lowered

# ======================================================
# PREPROCESS
# ======================================================
def neutralize_center_color(img):
    h, w, _ = img.shape
    strip_width = np.random.randint(int(0.08 * w), int(0.18 * w))
    jitter = np.random.randint(-int(0.05 * w), int(0.05 * w))

    start = max(0, (w - strip_width) // 2 + jitter)
    end = min(w, start + strip_width)

    center = img[:, start:end, :]
    gray = cv2.cvtColor(center.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray = np.stack([gray, gray, gray], axis=-1)

    img[:, start:end, :] = gray
    return img

def industrial_preprocess(x):
    x = neutralize_center_color(x)
    return preprocess_input(x)

# ======================================================
# DATA GENERATORS
# ======================================================
train_datagen = ImageDataGenerator(
    preprocessing_function=industrial_preprocess,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.2,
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
class_weights = dict(enumerate(weights))

# ======================================================
# MODEL
# ======================================================
base_model = MobileNetV2(
    include_top=False,
    weights="imagenet",
    input_shape=(*IMG_SIZE, 3)
)

base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)

output = Dense(
    NUM_CLASSES,
    activation="softmax",
    dtype="float32"
)(x)

model = Model(base_model.input, output)

# ======================================================
# STAGE 1 (FROZEN)
# ======================================================
model.compile(
    optimizer=Adam(1e-4),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=["accuracy"]
)

print("\nTraining Frozen Backbone...\n")

model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS_FROZEN,
    class_weight=class_weights,
    callbacks=[
        EarlyStopping(patience=3, restore_best_weights=True)
    ]
)

# ======================================================
# STAGE 2 (FINE-TUNE DEEPER)
# ======================================================
print("\nFine-Tuning Backbone...\n")

base_model.trainable = True

for layer in base_model.layers[:-80]:
    layer.trainable = False

model.compile(
    optimizer=Adam(1e-5),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=["accuracy"]
)

model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS_FINE,
    class_weight=class_weights,
    callbacks=[
        EarlyStopping(patience=4, restore_best_weights=True),
        ReduceLROnPlateau(patience=2, factor=0.3)
    ]
)

# ======================================================
# SAVE
# ======================================================
model.save(SAVE_PATH)
print("Model saved:", SAVE_PATH)

# ======================================================
# INDUSTRIAL EVALUATION
# ======================================================
val_gen.reset()
probs = model.predict(val_gen)

max_probs = np.max(probs, axis=1)
preds = np.argmax(probs, axis=1)
true = val_gen.classes

preds_industrial = np.where(max_probs < CONFIDENCE_THRESHOLD, -1, preds)

mask = preds_industrial != -1
y_true_conf = true[mask]
y_pred_conf = preds_industrial[mask]

unique_labels = np.unique(np.concatenate([y_true_conf, y_pred_conf]))
target_names = [labels[i] for i in unique_labels]

print("\n=== INDUSTRIAL REPORT ===")
print(classification_report(
    y_true_conf,
    y_pred_conf,
    labels=unique_labels,
    target_names=target_names,
    zero_division=0
))

unknown_rate = np.mean(preds_industrial == -1) * 100
print(f"\nUNKNOWN RATE: {unknown_rate:.2f}%")

# ======================================================
# CONFUSION MATRIX
# ======================================================
cm = confusion_matrix(y_true_conf, y_pred_conf, labels=unique_labels)

plt.figure(figsize=(12, 10))
plt.imshow(cm, cmap="Blues")
plt.title("Industrial Confusion Matrix")
plt.xticks(range(len(target_names)), target_names, rotation=90)
plt.yticks(range(len(target_names)), target_names)
plt.colorbar()
plt.tight_layout()
plt.show()
