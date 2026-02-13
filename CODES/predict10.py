import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ======================================================
# CONFIG
# ======================================================
MODEL_PATH = r"D:\MIDAS\PROJECT2\LESS\mobilenetv2_ten_industrial.keras"
IMG_SIZE = (384, 384)
CAMERA_INDEX = 0

MARGIN_THRESHOLD = 0.15

# ======================================================
# LOAD MODEL
# ======================================================
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.")

# ======================================================
# CLASS LABELS (MUST MATCH TRAINING)
# ======================================================
labels = [
    'AJAX', 'ARYAG', 'GPZH', 'LUG_MASTER', 'M24', 'M27', 'M30',
    'MAXIMUS', 'MERCURY', 'MGRIP', 'MINES_SUPER', 'MRK', 'MT',
    'M_RIB', 'M_TITIAN', 'NOVA', 'PORT_MILLER', 'R2',
    'SEMI_LUG', 'TRACK_MASTER', 'ZLUG'
]

print("Model output classes:", model.output_shape[-1])
print("Labels provided     :", len(labels))
assert model.output_shape[-1] == len(labels)

# ======================================================
# CLASS-WISE CONFIDENCE THRESHOLDS
# ======================================================
CLASS_THRESHOLDS = {
    'ARYAG': 0.55, 'M30': 0.55, 'MT': 0.55,
    'M_TITIAN': 0.55, 'NOVA': 0.55, 'R2': 0.55,

    'AJAX': 0.60, 'GPZH': 0.60, 'M24': 0.60,
    'M_RIB': 0.60, 'ZLUG': 0.60,
    'TRACK_MASTER': 0.60, 'SEMI_LUG': 0.60,

    'MINES_SUPER': 0.65, 'PORT_MILLER': 0.65, 'MGRIP': 0.65,

    'LUG_MASTER': 0.75, 'M27': 0.75,
    'MRK': 0.80, 'MAXIMUS': 0.90, 'MERCURY': 0.90
}

# ======================================================
# REMOVE CENTRE COLOUR (IGNORE IT COMPLETELY)
# ======================================================
def neutralize_center_color(img):
    h, w, _ = img.shape
    strip_width = int(w * 0.10)
    start = (w - strip_width) // 2
    end = start + strip_width

    gray_strip = cv2.cvtColor(img[:, start:end], cv2.COLOR_BGR2GRAY)
    gray_strip = np.stack([gray_strip]*3, axis=-1)

    img = img.copy()
    img[:, start:end] = gray_strip
    return img

# ======================================================
# WARM LIGHT CORRECTION (OUTSIDE CENTRE ONLY)
# ======================================================
def correct_warm_light(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    b = cv2.subtract(b, 15)
    lab = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

# ======================================================
# PREPROCESS PIPELINE (ORDER FIXED)
# ======================================================
def preprocess_frame(frame):
    frame = neutralize_center_color(frame)   # ⬅️ FIRST: ignore centre colour
    frame = correct_warm_light(frame)        # ⬅️ THEN: colour correction
    frame = cv2.resize(frame, IMG_SIZE)
    frame = preprocess_input(frame.astype(np.float32))
    return frame

# ======================================================
# CAMERA SETUP
# ======================================================
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Camera started. Press Q to quit.")

# ======================================================
# LIVE LOOP
# ======================================================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    input_img = preprocess_frame(frame)
    input_img = np.expand_dims(input_img, axis=0)

    probs = model.predict(input_img, verbose=0)[0]

    pred_idx = int(np.argmax(probs))
    conf = float(probs[pred_idx])
    pred_label = labels[pred_idx]

    top2 = np.sort(probs)[-2:]
    margin = top2[1] - top2[0]
    threshold = CLASS_THRESHOLDS.get(pred_label, 1.0)

    if conf < threshold or margin < MARGIN_THRESHOLD:
        label = "UNKNOWN"
        color = (0, 0, 255)
    else:
        label = pred_label
        color = (0, 255, 0)

    cv2.putText(frame, f"{label} ({conf:.2f})",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, color, 3)

    cv2.imshow("Industrial Tyre Classification", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
