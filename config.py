import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Folders
MODEL_DIR = BASE_DIR / "models"
DATASET_DIR = BASE_DIR / "dataset"
DATA_DIR = BASE_DIR / "data"
ATTENDANCE_DIR = BASE_DIR / "attendance"
DB_PATH = DATA_DIR / "attendance.db"
LEGACY_PEOPLE_FILE = DATA_DIR / "people.json"   # imported once into the database if present
KNN_MODEL_PATH = MODEL_DIR / "face_knn_model.npz"

# Web server (open http://127.0.0.1:5000 in a browser)
HOST = os.environ.get("FACE_HOST", "127.0.0.1")
PORT = int(os.environ.get("FACE_PORT", "5000"))

# Camera: a webcam index (0 = built-in camera) or a path to a video file for testing.
_camera = os.environ.get("FACE_CAMERA", "0")
CAMERA_INDEX = int(_camera) if _camera.isdigit() else _camera
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MAX_FAILED_READS = 60          # stop if the camera returns no frames this many times in a row
STREAM_JPEG_QUALITY = 80

# Registration
IMAGES_PER_PERSON = 200        # default shown in the UI; 100-300 is plenty for KNN
MIN_IMAGES_PER_PERSON = 20     # fewer than this and the student is NOT saved
CAPTURE_GAP_SECONDS = 0.1
CAPTURE_TIMEOUT_SECONDS = 600
WARMUP_SECONDS = 2

# Attendance session (0 = run until the Stop button is pressed)
SESSION_SECONDS = 0

# Detection / recognition thresholds
DETECTION_SCORE_THRESHOLD = 0.85
NMS_THRESHOLD = 0.3
K_NEIGHBOURS = 3
CONFIDENCE_THRESHOLD = 0.70    # cosine similarity; below this the face is labelled "Unknown"
RECOGNITION_CONFIRMATION_FRAMES = 15

# Pretrained models (already included in models/; downloaded only if missing)
MODEL_URLS = {
    "face_detection_yunet_2023mar.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}
