from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Folders
MODEL_DIR = BASE_DIR / "models"
DATASET_DIR = BASE_DIR / "dataset"
DATA_DIR = BASE_DIR / "data"
ATTENDANCE_DIR = BASE_DIR / "attendance"
PEOPLE_FILE = DATA_DIR / "people.json"
KNN_MODEL_PATH = MODEL_DIR / "face_knn_model.npz"

# Camera
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Registration
IMAGES_PER_PERSON = 500
CAPTURE_GAP_SECONDS = 0.1
CAPTURE_TIMEOUT_SECONDS = 600
WARMUP_SECONDS = 2

# Attendance session
SESSION_SECONDS = 180   # 3 minutes

# Detection / recognition thresholds
DETECTION_SCORE_THRESHOLD = 0.85
NMS_THRESHOLD = 0.3
K_NEIGHBOURS = 3
CONFIDENCE_THRESHOLD = 0.70   # Below 70% cosine similarity the face is labelled "Unknown".
RECOGNITION_CONFIRMATION_FRAMES = 15

# Pretrained models
MODEL_URLS = {
    "face_detection_yunet_2023mar.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}
