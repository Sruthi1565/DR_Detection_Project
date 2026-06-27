import cv2
import numpy as np
from config import IMAGE_SIZE

def preprocess_image(image_bytes):
    """
    Takes raw image bytes, returns:
      - processed_tensor : (1, 224, 224, 3) float32 array ready for model
      - original_display : (224, 224, 3) uint8 BGR image for saving
    """
    image = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(image, cv2.IMREAD_COLOR)

    # Keep a copy for display
    original_display_image = cv2.resize(image, IMAGE_SIZE)

    # Crop to non-black region
    image = image.astype(np.uint8)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    coords = cv2.findNonZero(gray)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        if w > 0 and h > 0:
            image = image[y:y+h, x:x+w]

    image = cv2.resize(image, IMAGE_SIZE)

    # CLAHE enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge((l_clahe, a, b))
    image = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

    # Gaussian blur & normalize
    image = cv2.GaussianBlur(image, (5, 5), 0)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    processed_tensor = image.astype(np.float32) / 255.0
    processed_tensor = np.expand_dims(processed_tensor, axis=0)

    return processed_tensor, original_display_image