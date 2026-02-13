import cv2
import numpy as np

# ======================================================
# CONFIG
# ======================================================
CAMERA_INDEX = 0
CENTER_WIDTH_RATIO = 0.30   # wider ROI for safety

# ======================================================
# HSV COLOUR RANGES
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
# FIND STRIPE POSITIONS FOR ONE COLOUR
# ======================================================
def find_stripes(mask, min_height_ratio=0.3):
    h, w = mask.shape
    col_sum = np.sum(mask > 0, axis=0)
    active = col_sum > (min_height_ratio * h)

    stripes = []
    start = None

    for i, v in enumerate(active):
        if v and start is None:
            start = i
        elif not v and start is not None:
            stripes.append((start, i))
            start = None

    if start is not None:
        stripes.append((start, w))

    return stripes

# ======================================================
# DETECT ALL STRIPES WITH COLOUR
# ======================================================
def detect_stripes_with_colour(hsv_roi):
    stripe_list = []

    for color, (low, high) in COLOR_RANGES.items():
        mask = cv2.inRange(hsv_roi, np.array(low), np.array(high))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        stripes = find_stripes(mask)

        for s, e in stripes:
            center_x = (s + e) // 2
            stripe_list.append((center_x, color))

    # left → right
    stripe_list.sort(key=lambda x: x[0])
    return stripe_list

# ======================================================
# FINAL COMPOUND LOGIC
# ======================================================
def classify_compound_from_stripes(stripes):
    colors = [c for _, c in stripes]

    if colors == ["GREEN", "GREEN"]:
        return "DOUBLE_GREEN"
    if colors == ["YELLOW", "YELLOW"]:
        return "DOUBLE_YELLOW"
    if colors == ["BLUE", "YELLOW"] or colors == ["YELLOW", "BLUE"]:
        return "BLUE_YELLOW"
    if colors == ["GREEN"]:
        return "GREEN"
    if colors == ["ORANGE"]:
        return "PREMIUM_ORANGE"

    return "UNKNOWN"

# ======================================================
# MAIN DETECTION FUNCTION
# ======================================================
def detect_compound(img):
    roi, start, end = extract_center_roi(img)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    stripes = detect_stripes_with_colour(hsv)
    compound = classify_compound_from_stripes(stripes)

    return stripes, compound, start, end

# ======================================================
# LIVE CAMERA (TERMINAL OUTPUT)
# ======================================================
def main():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    print("Stripe-wise Compound Detector (Terminal Mode)")
    print("Press Q to quit.\n")

    last_output = None  # to avoid spamming

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        stripes, compound, s, e = detect_compound(frame)

        # Prepare terminal output
        output_lines = []
        for i, (_, color) in enumerate(stripes):
            output_lines.append(f"STRIP_{i+1}: {color}")
        output_lines.append(f"FINAL: {compound}")

        output_text = " | ".join(output_lines)

        # Print only if changed
        if output_text != last_output:
            print(output_text)
            last_output = output_text

        # Optional: show only ROI visually
        cv2.rectangle(frame, (s, 0), (e, frame.shape[0]), (255, 0, 0), 2)
        cv2.imshow("Compound Detector (View Only)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

# ======================================================
if __name__ == "__main__":
    main()
