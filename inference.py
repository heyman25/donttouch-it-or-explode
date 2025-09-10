import cv2
import numpy as np
import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model("bowling_symbol_classifier.h5")

# Class labels (must match training folder order)
class_names = ["gutter", "strike", "spare", "1","2","3","4","5","6","7","8","9"]

# Preprocess single symbol image
def preprocess_symbol(img):
    # Resize to model input
    img = cv2.resize(img, (64, 64))

    # Convert grayscale to RGB if needed
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    # Normalize
    img = img.astype("float32") / 255.0

    # Add batch dimension
    return np.expand_dims(img, axis=0)

# Predict symbol class
def predict_symbol(img):
    processed = preprocess_symbol(img)
    pred = model.predict(processed, verbose=0)
    return class_names[np.argmax(pred)]

# Improved extraction of symbols
def extract_symbols(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Slight blur to reduce noise
    gray = cv2.GaussianBlur(gray, (3,3), 0)

    # Adaptive threshold for uneven lighting
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter contours by size and aspect ratio
    valid_boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        aspect_ratio = w / h
        if 15 < w < 100 and 15 < h < 100 and 0.3 < aspect_ratio < 1.5:
            valid_boxes.append((x, y, w, h))

    # Sort top-to-bottom, left-to-right
    valid_boxes = sorted(valid_boxes, key=lambda b: (b[1], b[0]))

    symbols = []
    for (x, y, w, h) in valid_boxes:
        pad = 2
        crop = img[max(y-pad,0):y+h+pad, max(x-pad,0):x+w+pad]
        symbols.append(crop)

    # Save debug image
    debug_img = img.copy()
    for (x, y, w, h) in valid_boxes:
        cv2.rectangle(debug_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.imwrite("detected_symbols_debug.jpg", debug_img)
    print("Saved debug image as detected_symbols_debug.jpg")
    print(f"Detected {len(symbols)} symbols")

    return symbols

# Group predicted symbols into frames safely
def group_into_frames(preds):
    frames = []
    i = 0
    for frame in range(9):
        if i >= len(preds):
            print(f"Warning: fewer symbols than expected at frame {frame+1}")
            break
        if preds[i] == "strike":
            frames.append([preds[i]])
            i += 1
        else:
            if i + 1 < len(preds):
                frames.append([preds[i], preds[i+1]])
            else:
                frames.append([preds[i]])
            i += 2
    if i < len(preds):
        frames.append(preds[i:])
    return frames

# -------- MAIN --------
image_path = "scoretest4.jpg"  # replace with your scoreboard image
symbols = extract_symbols(image_path)

# Predict each symbol
preds = [predict_symbol(s) for s in symbols]
print("Predicted symbols:", preds)

# Group into frames
frames = group_into_frames(preds)

# Print results frame by frame
for idx, f in enumerate(frames, 1):
    print(f"Frame {idx}: Symbols detected -> {f}")



