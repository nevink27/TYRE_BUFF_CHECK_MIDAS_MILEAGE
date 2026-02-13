import cv2
import numpy as np

# ======================================================
# CONFIG
# ======================================================
CAMERA_INDEX = 0
CENTER_WIDTH_RATIO = 0.30   # 10% center strip

# ======================================================
# HSV COLOUR RANGES (TUNE ON SITE)
# ======================================================
COLOR_RANGES = {
    "GREEN":  ((35, 60, 60), (85, 255, 255)),
    "YELLOW": ((20, 80, 80), (35, 255, 255)),
    "ORANGE": ((10, 100, 100), (20, 255, 255)),
    "BLUE":   ((90, 80, 80), (130, 255, 255))
}

# ======================================================
# EXTRACT CENTER ROI
# ======================================================
def extract_center_roi(img, width_ratio=CENTER_WIDTH_RATIO):
    h, w, _ = img.shape
    strip_w = int(w * width_ratio)
    start = (w - strip_w) // 2
    end = start + strip_w
    return img[:, start:end], start, end

# ======================================================
# COUNT VERTICAL STRIPES OF A COLOR
# ======================================================
def count_vertical_stripes(mask, min_height_ratio=0.3):
    h, w = mask.shape
    col_sum = np.sum(mask > 0, axis=0)

    active_cols = col_sum > (min_height_ratio * h)

    count = 0
    in_stripe = False
    for v in active_cols:
        if v and not in_stripe:
            count += 1
            in_stripe = True
        elif not v:
            in_stripe = False

    return count

# ======================================================
# DETECT COLOUR STRIPES
# ======================================================
def detect_colour_stripes(hsv_roi):
    detections = {}

    for color, (low, high) in COLOR_RANGES.items():
        mask = cv2.inRange(
            hsv_roi,
            np.array(low, dtype=np.uint8),
            np.array(high, dtype=np.uint8)
        )

        # Noise removal (vertical stripe friendly)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        count = count_vertical_stripes(mask)

        if count > 0:
            detections[color] = count

    return detections

# ======================================================
# BUSINESS LOGIC: COMPOUND CLASSIFICATION
# ======================================================
def classify_compound(detections):
    g = detections.get("GREEN", 0)
    y = detections.get("YELLOW", 0)
    o = detections.get("ORANGE", 0)
    b = detections.get("BLUE", 0)

    if g == 2:
        return "DOUBLE_GREEN"

    if g == 1:
        return "GREEN"

    if y == 2:
        return "DOUBLE_YELLOW"

    if b == 1 and y == 1:
        return "BLUE_YELLOW"

    if o == 1:
        return "PREMIUM_ORANGE"

    return "UNKNOWN"

# ======================================================
# MAIN DETECTION FUNCTION (CALL THIS LATER)
# ======================================================
def detect_compound(img):
    roi, start, end = extract_center_roi(img)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    detections = detect_colour_stripes(hsv)
    compound = classify_compound(detections)

    return compound, detections, start, end

# ======================================================
# LIVE CAMERA TEST
# ======================================================
def main():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    print("Compound detector running. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        compound, detections, s, e = detect_compound(frame)

        # Draw ROI
        cv2.rectangle(frame, (s, 0), (e, frame.shape[0]), (255, 0, 0), 2)

        text = f"{compound} | {detections}"
        cv2.putText(
            frame,
            text,
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Compound / Stripe Detector", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

# ======================================================
# ENTRY POINT
# ======================================================
if __name__ == "__main__":
    main()
