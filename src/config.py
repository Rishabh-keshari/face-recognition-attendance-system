
from pathlib import Path
import cv2


# Main project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Project folders
ASSETS_DIR = PROJECT_ROOT / "assets"
DATA_DIR = PROJECT_ROOT / "data"

STUDENTS_DIR = DATA_DIR / "students"
FACE_SAMPLES_DIR = DATA_DIR / "face_samples"
MODELS_DIR = DATA_DIR / "models"
ATTENDANCE_DIR = DATA_DIR / "attendance"


# Data files
STUDENT_DETAILS_FILE = STUDENTS_DIR / "student_details.csv"
LBPH_MODEL_FILE = MODELS_DIR / "lbph_model.yml"
LABEL_MAP_FILE = MODELS_DIR / "label_map.json"

# OpenCV's built-in Haar Cascade file
HAAR_CASCADE_PATH = (
    Path(cv2.data.haarcascades)
    / "haarcascade_frontalface_default.xml"
)


def create_data_directories():
    """Create the folders required to store application data."""

    directories = [
        STUDENTS_DIR,
        FACE_SAMPLES_DIR,
        MODELS_DIR,
        ATTENDANCE_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
