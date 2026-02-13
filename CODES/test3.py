import cv2
import re
from paddleocr import PaddleOCR

# ================= CONFIG =================
IMAGE_PATH = "15.jpeg"
ROI_Y1 = 0.45
ROI_Y2 = 0.70
UPSCALE = 3

# ================= OCR INIT =================
ocr = PaddleOCR(
    use_angle_cls=False,
    lang="en",
    show_log=False
)

# ================= LOAD IMAGE =================
img = cv2.imread(IMAGE_PATH)
if img is None:
    raise RuntimeError("❌ Image not found")

h, w, _ = img.shape

# ================= ROI =================
roi = img[int(h * ROI_Y1):int(h * ROI_Y2), :]
gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

# ================= TEXT LOCALIZATION =================
grad = cv2.morphologyEx(
    gray,
    cv2.MORPH_GRADIENT,
    cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
)

_, bw = cv2.threshold(
    grad, 0, 255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

bw = cv2.morphologyEx(
    bw,
    cv2.MORPH_CLOSE,
    cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
)

contours, _ = cv2.findContours(
    bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

boxes = [
    cv2.boundingRect(c)
    for c in contours
    if cv2.contourArea(c) > 150
]

if not boxes:
    print("❌ No number region detected")
    exit()

# ================= MERGE BOXES =================
x1 = min(b[0] for b in boxes)
y1 = min(b[1] for b in boxes)
x2 = max(b[0] + b[2] for b in boxes)
y2 = max(b[1] + b[3] for b in boxes)

crop = gray[y1:y2, x1:x2]

# ================= UPSCALE =================
crop = cv2.resize(
    crop, None,
    fx=UPSCALE,
    fy=UPSCALE,
    interpolation=cv2.INTER_CUBIC
)

# ================= OCR =================
result = ocr.ocr(crop, cls=False)

raw_text = ""

if result:
    for line in result:
        if line:
            for _, (text, conf) in line:
                raw_text += text + " "

# ================= POST PROCESS =================
match = re.search(r"\d+\s*/\s*\d+|\d{2,}", raw_text)

print("RAW OCR:", raw_text.strip())
print("FINAL:", match.group(0).replace(" ", "") if match else "NOT FOUND")
