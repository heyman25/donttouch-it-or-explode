import cv2
import pytesseract
import numpy as np
from PIL import Image

# --------------------------
# Load scoreboard image
# --------------------------
image_path = "scoretest.jpg"
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f"Cannot find image at {image_path}")

# Resize to improve OCR
img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

# --------------------------
# Detect vertical lines to separate frames
# --------------------------
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 31, 15)

vertical = thresh.copy()
v_size = max(1, int(vertical.shape[0]/30))
v_structure = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_size))
vertical = cv2.erode(vertical, v_structure)
vertical = cv2.dilate(vertical, v_structure)

contours, _ = cv2.findContours(vertical, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
lines = sorted([b for b in [cv2.boundingRect(c) for c in contours] if b[2]>5], key=lambda b: b[0])

# Determine frame boundaries
frame_boundaries = []
for i in range(len(lines)-1):
    x_start = lines[i][0]+lines[i][2]
    x_end = lines[i+1][0]
    if x_end-x_start>5:
        frame_boundaries.append((x_start,x_end))
if lines:
    if lines[0][0]>5:
        frame_boundaries.insert(0,(0,lines[0][0]))
    frame_boundaries.append((lines[-1][0]+lines[-1][2], thresh.shape[1]))

# --------------------------
# OCR per frame
# --------------------------
frames = []
for idx,(x_start,x_end) in enumerate(frame_boundaries[:10]):  # first 10 frames
    x_start = max(0,x_start)
    x_end = min(thresh.shape[1], x_end)
    if x_end <= x_start:
        continue

    frame_roi = img[:, x_start:x_end]
    h, w = frame_roi.shape[:2]

    # ----- top 50% = rolls row -----
    top_h = h//2
    top_crop = frame_roi[0:top_h,:]

    # Boost contrast and threshold
    top_gray = cv2.cvtColor(top_crop, cv2.COLOR_BGR2GRAY)
    top_gray = cv2.convertScaleAbs(top_gray, alpha=2.0, beta=0)
    _, top_thresh = cv2.threshold(top_gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)

    # Split top row into 2 roll cells
    mid = w//2
    roll_cells = [top_thresh[:,0:mid], top_thresh[:,mid:w]]

    rolls_text = ""
    for cell in roll_cells:
        if cell.size==0:
            continue
        cell_pil = Image.fromarray(cell)
        t = pytesseract.image_to_string(cell_pil,
                                        config=r'--oem 3 --psm 10 -c tessedit_char_whitelist=0123456789X/-').strip()
        if t:
            t = t.replace('K','X').replace('1/','/').replace('—','-')
            t = ''.join([c for c in t if c in '0123456789X/-'])
            rolls_text += t

    # ----- bottom 50% = cumulative score -----
    bottom_crop = frame_roi[top_h:h,:]
    bottom_gray = cv2.cvtColor(bottom_crop, cv2.COLOR_BGR2GRAY)
    bottom_gray = cv2.convertScaleAbs(bottom_gray, alpha=2.0, beta=0)
    _, bottom_thresh = cv2.threshold(bottom_gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    if bottom_thresh.size==0:
        score_text = ""
    else:
        bottom_pil = Image.fromarray(bottom_thresh)
        score_text = pytesseract.image_to_string(bottom_pil,
                                                 config=r'--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789').strip()

    frames.append({'frame': idx+1, 'rolls': rolls_text, 'score': score_text})

# --------------------------
# Print results
# --------------------------
for f in frames:
    print(f"Frame {f['frame']}: Rolls: {f['rolls']} | Score: {f['score']}")



