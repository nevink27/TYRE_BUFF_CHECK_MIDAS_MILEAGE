import cv2
import re
import numpy as np
from paddleocr import PaddleOCR

# ================= CONFIG =================
IMAGE_PATH = r"D:\MIDAS\PROJECT2\23.jpeg"  # <-- CHANGE IF NEEDED
UPSCALE = 3

# ================= OCR =================
ocr = PaddleOCR(
    lang="en",
    det=False,
    rec=True,
    use_angle_cls=False,
    show_log=False
)

# ================= LOAD =================
img = cv2.imread(IMAGE_PATH)
if img is None:
    raise RuntimeError("❌ Image not found. Fix IMAGE_PATH")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ================= ZOOM =================
gray = cv2.resize(
    gray, None,
    fx=UPSCALE, fy=UPSCALE,
    interpolation=cv2.INTER_CUBIC
)

# ================= EMBOSS EXTRACTION =================
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)

edges = cv2.Canny(tophat, 60, 180)

edges = cv2.dilate(
    edges,
    cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
    iterations=2
)

# ================= FIND DIGIT REGION =================
contours, _ = cv2.findContours(
    edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

candidates = [
    cv2.boundingRect(c)
    for c in contours
    if 300 < cv2.contourArea(c) < 15000
]

if not candidates:
    print("❌ No digit contours found")
    exit()

# merge all boxes
x1 = min(x for x, y, w, h in candidates)
y1 = min(y for x, y, w, h in candidates)
x2 = max(x + w for x, y, w, h in candidates)
y2 = max(y + h for x, y, w, h in candidates)

crop = gray[y1:y2, x1:x2]

# ================= CONTRAST BOOST =================
crop = cv2.equalizeHist(crop)
crop = cv2.GaussianBlur(crop, (3, 3), 0)

# ================= OCR =================
result = ocr.ocr(crop, cls=False)

raw_text = ""

if result:
    for line in result:
        if line:
            for _, (text, conf) in line:
                raw_text += text + " "

# ================= CLEAN =================
match = re.search(r"\d+\s*/\s*\d+|\d{2,}", raw_text)

print("RAW OCR:", raw_text.strip())
print("FINAL:", match.group(0).replace(" ", "") if match else "NOT FOUND")

# ================= DEBUG =================
cv2.imshow("Edges", edges)
cv2.imshow("Crop", crop)
cv2.waitKey(0)
cv2.destroyAllWindows()
