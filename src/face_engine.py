import sys
import urllib.request

import cv2
import numpy as np

import config

print("OpenCV version:", cv2.__version__)
major, minor = (int(part) for part in cv2.__version__.split(".")[:2])
if (major, minor) < (4, 8):
    raise RuntimeError("This project needs OpenCV 4.8 or newer.")

config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

for filename, url in config.MODEL_URLS.items():
    path = config.MODEL_DIR / filename
    # A real model file is several hundred KB; a tiny file means the download failed.
    if not path.exists() or path.stat().st_size < 100_000:
        print("Downloading", filename, "...")
        urllib.request.urlretrieve(url, path)
    if path.stat().st_size < 100_000:
        raise RuntimeError(f"{filename} did not download correctly. Run the script again.")

# YuNet: finds faces and 5 landmarks (eyes, nose, mouth corners) in a frame.
detector = cv2.FaceDetectorYN.create(
    str(config.MODEL_DIR / "face_detection_yunet_2023mar.onnx"), "", (640, 480),
    score_threshold=config.DETECTION_SCORE_THRESHOLD,
    nms_threshold=config.NMS_THRESHOLD, top_k=5000
)
# SFace: converts an aligned 112x112 face into a 128-number embedding.
recognizer = cv2.FaceRecognizerSF.create(
    str(config.MODEL_DIR / "face_recognition_sface_2021dec.onnx"), ""
)


def detect_faces(frame):
    # Return every face YuNet finds in the frame (each row: box, landmarks, score).
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    return [] if faces is None else list(faces)


def get_embedding(aligned_face):
    # 112x112 aligned face -> unit-length 128-number embedding.
    embedding = recognizer.feature(aligned_face).flatten().astype(np.float32)
    return embedding / (np.linalg.norm(embedding) + 1e-10)


def open_camera():
    """Open the webcam (or a video file when CAMERA_INDEX is a path)."""
    source = config.CAMERA_INDEX
    if isinstance(source, int) and sys.platform.startswith("win"):
        # DirectShow opens most Windows webcams much faster than the default backend.
        camera = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera = cv2.VideoCapture(source)
    else:
        camera = cv2.VideoCapture(source)
    if not camera.isOpened():
        raise RuntimeError(
            "Could not open the webcam. Close other apps using the camera (Zoom, Teams, etc.) "
            "or change CAMERA_INDEX in config.py."
        )
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    return camera


def draw_face_label(frame, face, text, color_bgr):
    x, y, w, h = face[:4].astype(int)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color_bgr, 3)
    if text:
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        top = max(y - th - baseline - 8, 0)
        cv2.rectangle(frame, (x, top), (x + tw + 10, top + th + baseline + 8), color_bgr, -1)
        cv2.putText(frame, text, (x + 5, top + th + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)


def draw_message(frame, message):
    cv2.putText(frame, message, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, message, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2, cv2.LINE_AA)
