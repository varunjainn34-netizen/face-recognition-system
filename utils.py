"""Utility functions for face recognition system."""

import cv2
import numpy as np
import logging
import os
from config import LOG_FILE, DEBUG_MODE

# Setup logging
logging.basicConfig(
    level=logging.DEBUG if DEBUG_MODE else logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def load_image_safe(image_path):
    """Load image with error handling."""
    try:
        image = cv2.imread(image_path)
        if image is None:
            logger.warning(f"Failed to load image: {image_path}")
            return None
        return image
    except Exception as e:
        logger.error(f"Error loading image {image_path}: {e}")
        return None


def rotate_image(image, angle):
    """Rotate image by given angle (in degrees)."""
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, rotation_matrix, (w, h))
    return rotated


def adjust_brightness(image, delta):
    """Adjust image brightness by given delta value."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] + delta, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def add_gaussian_noise(image, stddev=10):
    """Add Gaussian noise to image."""
    rng = np.random.default_rng(seed=42)
    noise = rng.normal(0, stddev, image.shape).astype(np.uint8)
    noisy = cv2.add(image, noise)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def resize_face(face, target_size=(200, 200)):
    """Resize face to target size."""
    if face.size == 0:
        return None
    return cv2.resize(face, target_size)


def equalize_histogram(image):
    """Apply histogram equalization."""
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.equalizeHist(image)


def get_largest_face(results, frame_shape):
    """Extract largest detected face from MediaPipe results."""
    if not results.detections:
        return None, None
    
    h, w, _ = frame_shape
    det = max(
        results.detections,
        key=lambda d: d.location_data.relative_bounding_box.width *
                      d.location_data.relative_bounding_box.height
    )
    
    box = det.location_data.relative_bounding_box
    x = int(box.xmin * w)
    y = int(box.ymin * h)
    bw = int(box.width * w)
    bh = int(box.height * h)
    
    # Ensure coordinates are within bounds
    x = max(0, x)
    y = max(0, y)
    bw = min(bw, w - x)
    bh = min(bh, h - y)
    
    return (x, y, bw, bh), det


def draw_detection(frame, coords, name, confidence, color=(0, 255, 0)):
    """Draw detection box and label on frame."""
    x, y, bw, bh = coords
    
    # Draw bounding box
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
    
    # Draw label with background
    label = f"{name} ({confidence:.1%})" if isinstance(confidence, float) else f"{name} ({confidence})"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 1
    text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]
    
    # Background rectangle for text
    cv2.rectangle(
        frame,
        (x, y - text_size[1] - 5),
        (x + text_size[0] + 5, y),
        color,
        -1
    )
    
    # Text
    cv2.putText(
        frame,
        label,
        (x + 2, y - 5),
        font,
        font_scale,
        (255, 255, 255),
        thickness
    )
    
    return frame


def create_directories():
    """Ensure required directories exist."""
    from config import DATASET_PATH
    os.makedirs(DATASET_PATH, exist_ok=True)
    logger.info("Directory structure verified")


if __name__ == "__main__":
    logger.info("Utils module loaded successfully")
