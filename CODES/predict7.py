import cv2
import numpy as np
import tensorflow as tf
from collections import Counter
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ======================================================
# CONFIG
# ======================================================
MODEL_PATH = r"D:\MIDAS\PROJECT2\LESS\mobilenetv2_eight_industrial.keras"
IMG_SIZE = (384, 384)
CAMERA_INDEX = 0

# Frame-level thresholds
FRAME_CONF_THRESHOLD = 0.65

# Class-specific stricter thresholds (KEY FIX)
CLASS_THRESHOLDS = {
    "MT": 0.80,             # stricter
    "TRACK_MASTER": 0.65    # normal
}

# Tyre-level decision thresholds
FINAL_CONF_THRESHOLD = 0.70
MIN_VOTE_RATIO = 0.30

# Tyre presence
MIN_TYRE_AREA = 0.20       # % of frame area
MAX_FRAMES_PER_TYRE = 60

# ======================================================
# LOAD MODEL
# ======================================================
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.")

labels = [
    'AJAX', 'ARYAG', 'GPZH', 'LUG_MASTER', 'M24', 'MAXIMUS',
    'MERCURY', 'MGRIP', 'MINES_SUPER', 'MT', 'M_RIB',
    'M_TITIAN', 'PORT_MILLER', 'R2', 'SEMI_LUG',
    'TRACK_MASTER', 'ZLUG'
]

IDX_MT = labels.index("MT")
IDX_TM = labels.index("TRACK_MASTER")

# ======================================================
# PREPROCESSING (MATCH TRAINING)
# ======================================================
def neutralize_center_color(img):
    h, w, _ = img.shape
    sw = int(w * 0.10)
    s = (w - sw) // 2
    e = s + sw
    gray = cv2.cvtColor(img[:, s:e], cv2.COLOR_BGR2GRAY)
    img[:, s:e] = np.stack([gray]*3, axis=-1)
    return img

def correct_warm_light(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    b = cv2.subtract(b, 15)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

def preprocess(frame):
    frame = correct_warm_light(frame)
    frame = neutralize_center_color(frame)
    frame = cv2.resize(frame, IMG_SIZE)
    return preprocess_input(frame.astype(np.float32))

# ======================================================
# TYRE PRESENCE DETECTION
# ======================================================
bg = cv2.createBackgroundSubtractorMOG2(
    history=300, varThreshold=40, detectShadows=False
)

def tyre_present(frame):
    fg = bg.apply(frame)
    fg = cv2.medianBlur(fg, 5)
    area = np.sum(fg > 0)
    frame_area = frame.shape[0] * frame.shape[1]
    return (area / frame_area) > MIN_TYRE_AREA

# ======================================================
# TRACK_MASTER ↔ MT ARBITRATION (CRITICAL FIX)
# ======================================================
def resolve_mt_trackmaster(probs):
    conf_mt = probs[IDX_MT]
    conf_tm = probs[IDX_TM]

    # Prefer TRACK_MASTER if close or stronger
    if conf_tm > 0.60 and conf_tm > conf_mt - 0.05:
        return IDX_TM, conf_tm

    return np.argmax(probs), np.max(probs)

# ======================================================
# AGGREGATION BUFFERS
# ======================================================
frame_preds = []
frame_confs = []
tyre_active = False

def reset_buffers():
    frame_preds.clear()
    frame_confs.clear()

def final_decision():
    if len(frame_preds) == 0:
        return "UNKNOWN", 0.0

    counts = Counter(frame_preds)

    # FINAL OVERRIDE: TRACK_MASTER beats MT if close
    if IDX_TM in counts and IDX_MT in counts:
        tm_votes = counts[IDX_TM]
        mt_votes = counts[IDX_MT]

        if tm_votes >= 0.8 * mt_votes:
            avg_conf = np.mean([
                c for p, c in zip(frame_preds, frame_confs)
                if p == IDX_TM
            ])
            return "TRACK_MASTER", avg_conf

    best_class, votes = counts.most_common(1)[0]
    vote_ratio = votes / len(frame_preds)

    avg_conf = np.mean([
        c for p, c in zip(frame_preds, frame_confs)
        if p == best_class
    ])

    if vote_ratio >= MIN_VOTE_RATIO and avg_conf >= FINAL_CONF_THRESHOLD:
        return labels[best_class], avg_conf

    return "UNKNOWN", avg_conf

# ======================================================
# CAMERA
# ======================================================
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Industrial conveyor system started (Q to quit)")

# ======================================================
# MAIN LOOP
# ======================================================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    present = tyre_present(frame)

    # TYRE ENTER
    if present and not tyre_active:
        tyre_active = True
        reset_buffers()
        print("Tyre detected → collecting frames")

    # TYRE MOVING
    if tyre_active and present:
        inp = preprocess(frame)
        probs = model.predict(np.expand_dims(inp, 0), verbose=0)[0]

        pred, conf = resolve_mt_trackmaster(probs)
        label_name = labels[pred]

        threshold = CLASS_THRESHOLDS.get(label_name, FRAME_CONF_THRESHOLD)

        if conf >= threshold:
            frame_preds.append(pred)
            frame_confs.append(conf)

    # TYRE EXIT
    if tyre_active and not present:
        label, final_conf = final_decision()
        print(f"FINAL DECISION → {label} ({final_conf:.2f})")
        tyre_active = False
        reset_buffers()

    # UI
    status = "TYRE PRESENT" if tyre_active else "NO TYRE"
    cv2.putText(frame, status, (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 255), 2)

    cv2.imshow("Industrial Tyre Conveyor (Final)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
