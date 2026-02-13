import cv2
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ======================================================
# CONFIG
# ======================================================
MODEL_PATH = r"D:\MIDAS\PROJECT2\LESS\mobilenetv2_ten_industrial.keras"
TRAIN_DIR  = r"D:\MIDAS\PROJECT2\TRAIN"   # used ONLY to load class names
IMG_SIZE = (384, 384)
CONFIDENCE_THRESHOLD = 0.65
CAMERA_INDEX = 0   # 0 = laptop cam, 1 = USB cam

# ======================================================
# LOAD MODEL
# ======================================================
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully.")

# ======================================================
# LOAD CLASS LABELS AUTOMATICALLY (MATCH TRAINING ORDER)
# ======================================================
labels = sorted([
    d for d in os.listdir(TRAIN_DIR)
    if os.path.isdir(os.path.join(TRAIN_DIR, d))
])

print(f"\nLoaded {len(labels)} classes:")
for i, label in enumerate(labels):
    print(f"{i}: {label}")

# Sanity check
print("\nModel output shape:", model.output_shape)
if model.output_shape[-1] != len(labels):
    print("❌ ERROR: Model output classes do not match TRAIN folder")
    exit()
else:
    print("✅ Model and class count match")

# ======================================================
# WARM LIGHT CORRECTION
# ======================================================
def correct_warm_light(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Reduce yellow tint
    b = cv2.subtract(b, 15)

    lab = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

# ======================================================
# CENTRE LINE COLOR NEUTRALIZATION
# ======================================================
def neutralize_center_line(img):
    """
    Removes colour dependency from tyre centre line
    while preserving texture.
    """
    h, w, _ = img.shape

    line_width = int(w * 0.03)  # 3% width
    cx = w // 2

    start = cx - line_width // 2
    end   = cx + line_width // 2

    center_line = img[:, start:end, :]

    gray = cv2.cvtColor(center_line, cv2.COLOR_BGR2GRAY)
    gray = np.stack([gray, gray, gray], axis=-1)

    alpha = 0.85  # strong neutralization
    blended = (alpha * gray + (1 - alpha) * center_line).astype(np.uint8)

    img[:, start:end, :] = blended
    return img

# ======================================================
# PREPROCESS PIPELINE
# ======================================================
def preprocess_frame(frame):
    frame = correct_warm_light(frame)
    frame = neutralize_center_line(frame)
    frame = cv2.resize(frame, IMG_SIZE)
    frame = preprocess_input(frame.astype(np.float32))
    return frame

# ======================================================
# CAMERA SETUP
# ======================================================
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("\nCamera started. Press Q to quit.")

# ======================================================
# LIVE PREDICTION LOOP
# ======================================================
while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera read failed.")
        break

    input_img = preprocess_frame(frame)
    input_img = np.expand_dims(input_img, axis=0)

    probs = model.predict(input_img, verbose=0)[0]
    conf = float(np.max(probs))
    pred = int(np.argmax(probs))

    if conf < CONFIDENCE_THRESHOLD:
        label = "UNKNOWN"
        color = (0, 0, 255)   # Red
    else:
        label = labels[pred]
        color = (0, 255, 0)   # Green

    text = f"{label} | {conf:.2f}"

    cv2.putText(
        frame,
        text,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        color,
        3
    )

    # Debug centre line (remove in final deployment if needed)
    h, w, _ = frame.shape
    cx = w // 2
    cv2.line(frame, (cx, 0), (cx, h), (255, 0, 0), 1)

    cv2.imshow("Industrial Tyre Classification", frame)

    if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q')):
        break

cap.release()
cv2.destroyAllWindows()
