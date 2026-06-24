"""Configuration file for face recognition system."""

# Dataset paths
DATASET_PATH = "dataset"

# Recognition confidence threshold (0.0 - 1.0)
# Lower = more permissive, higher = more strict
CONFIDENCE_THRESHOLD = 0.6

# Model parameters
MODEL_TOLERANCE = 0.6  # Face comparison tolerance (lower = stricter)
MODEL_SELECTION = 0  # Short-range for speed, 1 for full-range accuracy

# Detection parameters
MIN_DETECTION_CONFIDENCE = 0.5
FACE_LOCATION_MODEL = "hog"  # or "cnn" for better accuracy (slower)

# Video processing
RECOGNIZE_EVERY_N_FRAMES = 3  # Process every Nth frame (higher = faster)
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 30

# Confidence smoothing (rolling average buffer size)
CONFIDENCE_BUFFER_SIZE = 5

# Logging
LOG_FILE = "face_recognition.log"
DEBUG_MODE = True

# Data augmentation for training
AUGMENT_ROTATIONS = [-15, -10, -5, 0, 5, 10, 15]  # degrees
AUGMENT_BRIGHTNESS = [-20, -10, 0, 10, 20]  # pixel values
MIN_IMAGES_PER_PERSON = 5  # Minimum training images required
