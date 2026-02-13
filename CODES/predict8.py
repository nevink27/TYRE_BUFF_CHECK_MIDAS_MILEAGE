import cv2
import numpy as np
import tensorflow as tf

# ======================================================
# ---------------- DESIGN MODEL ------------------------
# ======================================================
DESIGN_MODEL_PATH = r"D:\MIDAS\PROJECT2\LESS\mobilenetv2_eight_industrial.keras"
IMG_SIZE = (384, 384)

design_model = tf.keras.models.load_model(DESIGN_MODEL_PATH)
print("Design model loaded.")

DESIGN_LABELS = [
    'AJAX','ARYAG','GPZH','LUG_MASTER','M24','M27','M30',
    'MAXIMUS','MERCURY','MGRIP','MINES_SUPER','MRK','MT',
    'M_RIB','M_TITIAN','NOVA','PORT_MILLER','R2',
    'SEMI_LUG','TRACK_MASTER','ZLUG'
]

# ---- design preprocess (same as training) ----
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

def preprocess_design(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    pattern = cv2.addWeighted(gray, 0.7, edges, 0.3, 0)
    pattern = np.stack([pattern]*3, axis=-1)
    pattern = cv2.resize(pattern, IMG_SIZE)
    pattern = preprocess_input(pattern.astype(np.float32))
    return np.expand_dims(pattern, axis=0)

def predict_design(frame):
    x = preprocess_design(frame)
    probs = design_model.predict(x, verbose=0)[0]
    idx = np.argmax(probs)
    return DESIGN_LABELS[idx], probs[idx]

# ======================================================
# --------------- COMPOUND DETECTOR --------------------
# ======================================================
CENTER_WIDTH_RATIO = 1

COLOR_RANGES = {
    "GREEN":  ((35, 60, 60), (85, 255, 255)),
    "YELLOW": ((20, 80, 80), (35, 255, 255)),
    "ORANGE": ((10, 100, 100), (20, 255, 255)),
    "BLUE":   ((90, 80, 80), (130, 255, 255))
}

def extract_center_roi(img):
    h, w, _ = img.shape
    strip_w = int(w * CENTER_WIDTH_RATIO)
    s = (w - strip_w) // 2
    e = s + strip_w
    return img[:, s:e], s, e

def count_vertical_stripes(mask, min_height_ratio=0.3):
    h, w = mask.shape
    col_sum = np.sum(mask > 0, axis=0)
    active = col_sum > (min_height_ratio * h)

    count = 0
    in_strip = False
    for v in active:
        if v and not in_strip:
            count += 1
            in_strip = True
        elif not v:
            in_strip = False
    return count

def detect_colour_stripes(hsv_roi):
    detections = {}
    for color, (low, high) in COLOR_RANGES.items():
        mask = cv2.inRange(hsv_roi, np.array(low), np.array(high))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        c = count_vertical_stripes(mask)
        if c > 0:
            detections[color] = c
    return detections

def classify_compound(d):
    g = d.get("GREEN", 0)
    y = d.get("YELLOW", 0)
    o = d.get("ORANGE", 0)
    b = d.get("BLUE", 0)

    if g == 2: return "DOUBLE_GREEN"
    if g == 1: return "GREEN"
    if y == 2: return "DOUBLE_YELLOW"
    if b == 1 and y == 1: return "BLUE_YELLOW"
    if o == 1: return "PREMIUM_ORANGE"
    return "UNKNOWN"

def detect_compound(frame):
    roi, s, e = extract_center_roi(frame)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    detections = detect_colour_stripes(hsv)
    return classify_compound(detections), s, e

# ======================================================
# ------------------- LIVE LOOP ------------------------
# ======================================================
def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    print("Final Vision System Running. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        design, conf = predict_design(frame)
        compound, s, e = detect_compound(frame)

        # Draw center ROI
        cv2.rectangle(frame, (s, 0), (e, frame.shape[0]), (255, 0, 0), 2)

        label = f"{design} ({compound})"
        cv2.putText(
            frame,
            label,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )

        cv2.imshow("Design + Compound System", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

# ======================================================
if __name__ == "__main__":
    main()
