
import csv
import json
import math
from datetime import datetime

import cv2

from src.config import (
    ATTENDANCE_DIR,
    HAAR_CASCADE_PATH,
    LABEL_MAP_FILE,
    LBPH_MODEL_FILE,
)
from src.student_manager import get_all_students


FACE_SIZE = (200, 200)

# Initial LBPH distance threshold. This will need calibration.
RECOGNITION_THRESHOLD = 60.0

ATTENDANCE_FIELDS = [
    "student_id",
    "name",
    "date",
    "time",
    "recognition_distance",
]


def _load_label_mapping():
    """Load the numerical labels assigned to student IDs."""

    if not LABEL_MAP_FILE.exists():
        raise FileNotFoundError("Student label mapping was not found.")

    with open(LABEL_MAP_FILE, "r", encoding="utf-8") as file:
        label_map = json.load(file)

    if not isinstance(label_map, dict) or not label_map:
        raise ValueError("Student label mapping is empty or invalid.")

    label_to_student = {}

    for student_id, label in label_map.items():

        if (
            not isinstance(student_id, str)
            or not student_id
            or not student_id.isascii()
            or not all(char.isalnum() or char in "_-" for char in student_id)
        ):
            raise ValueError("Invalid student ID in label mapping.")

        if type(label) is not int or label < 0:
            raise ValueError("Invalid numerical label in mapping.")

        if label in label_to_student:
            raise ValueError("Duplicate numerical labels found.")

        label_to_student[label] = student_id

    return label_to_student


def load_recognition_components():
    """Load the trained model and registered student information."""

    if not LBPH_MODEL_FILE.exists():
        raise FileNotFoundError(
            "Trained face model not found. Train the model first."
        )

    label_to_student = _load_label_mapping()

    students = get_all_students()

    if not students:
        raise ValueError("No registered students found.")

    student_lookup = {}

    for student in students:

        student_id = str(student.get("student_id", "")).strip()

        if not student_id:
            raise ValueError("A registered student has an invalid ID.")

        normalized_id = student_id.casefold()

        if any(
            existing_id.casefold() == normalized_id
            for existing_id in student_lookup
        ):
            raise ValueError(f"Duplicate student ID found: {student_id}")

        student_lookup[student_id] = student

    # Ignore mappings belonging to students not currently registered.
    active_mappings = {
        label: student_id
        for label, student_id in label_to_student.items()
        if student_id in student_lookup
    }

    if not active_mappings:
        raise ValueError(
            "No trained student identities match the student records."
        )

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    try:
        recognizer.read(str(LBPH_MODEL_FILE))
    except cv2.error as error:
        raise RuntimeError("Could not load the trained LBPH model.") from error

    return recognizer, active_mappings, student_lookup


def _get_attendance_file(recorded_at=None):
    """Get the daily attendance file path."""

    if recorded_at is None:
        recorded_at = datetime.now().astimezone()

    filename = f"attendance_{recorded_at.strftime('%Y-%m-%d')}.csv"

    return ATTENDANCE_DIR / filename


def _load_marked_student_ids(recorded_at=None):
    """Return IDs that already have attendance for the given day."""

    attendance_file = _get_attendance_file(recorded_at)

    if not attendance_file.exists() or attendance_file.stat().st_size == 0:
        return set()

    with open(
        attendance_file,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        if reader.fieldnames is None or "student_id" not in reader.fieldnames:
            raise ValueError("Existing attendance CSV has an invalid header.")

        return {
            row["student_id"].strip().casefold()
            for row in reader
            if row.get("student_id")
        }


def record_attendance(
    student_id,
    name,
    recognition_distance,
    recorded_at=None
):
    """Save attendance once per student per day."""

    student_id = str(student_id).strip()
    name = str(name).strip()

    if not student_id or not name:
        raise ValueError("Student ID and name are required.")

    try:
        recognition_distance = float(recognition_distance)
    except (TypeError, ValueError):
        raise ValueError("Recognition distance must be a number.")

    if not math.isfinite(recognition_distance) or recognition_distance < 0:
        raise ValueError("Recognition distance must be finite and non-negative.")

    if recorded_at is None:
        recorded_at = datetime.now().astimezone()

    if not isinstance(recorded_at, datetime):
        raise ValueError("Invalid attendance timestamp.")

    attendance_file = _get_attendance_file(recorded_at)

    marked_ids = _load_marked_student_ids(recorded_at)

    if student_id.casefold() in marked_ids:
        return False

    attendance_file.parent.mkdir(parents=True, exist_ok=True)

    file_exists = (
        attendance_file.exists()
        and attendance_file.stat().st_size > 0
    )

    attendance_record = {
        "student_id": student_id,
        "name": name,
        "date": recorded_at.strftime("%Y-%m-%d"),
        "time": recorded_at.strftime("%H:%M:%S"),
        "recognition_distance": f"{recognition_distance:.2f}",
    }

    with open(
        attendance_file,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=ATTENDANCE_FIELDS
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(attendance_record)

    return True


def _prepare_face(gray_frame, x, y, width, height):
    """Prepare a detected face using the capture preprocessing."""

    padding = int(0.15 * max(width, height))

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(gray_frame.shape[1], x + width + padding)
    y2 = min(gray_frame.shape[0], y + height + padding)

    face_image = gray_frame[y1:y2, x1:x2]

    if face_image.size == 0:
        return None

    return cv2.resize(
        face_image,
        FACE_SIZE,
        interpolation=cv2.INTER_AREA
    )


def start_attendance(camera_index=0):
    """Recognise registered students and record their attendance."""

    recognizer, label_to_student, student_lookup = (
        load_recognition_components()
    )

    detector = cv2.CascadeClassifier(str(HAAR_CASCADE_PATH))

    if detector.empty():
        raise FileNotFoundError("Could not load the Haar Cascade file.")

    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open the webcam.")

    current_time = datetime.now().astimezone()
    active_date = current_time.date()

    marked_ids = _load_marked_student_ids(current_time)

    window_title = "Attendance System - Press Q to quit"

    try:
        while True:

            success, frame = camera.read()

            if not success:
                raise RuntimeError("Could not read a frame from the webcam.")

            current_time = datetime.now().astimezone()

            # Refresh the attendance list when the date changes.
            if current_time.date() != active_date:
                active_date = current_time.date()
                marked_ids = _load_marked_student_ids(current_time)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.2,
                minNeighbors=5,
                minSize=(80, 80)
            )

            for (x, y, width, height) in faces:

                face_image = _prepare_face(
                    gray,
                    x,
                    y,
                    width,
                    height
                )

                if face_image is None:
                    continue

                predicted_label, distance = recognizer.predict(face_image)

                student_id = label_to_student.get(int(predicted_label))
                student = (
                    student_lookup.get(student_id)
                    if student_id is not None
                    else None
                )

                if (
                    student is not None
                    and distance <= RECOGNITION_THRESHOLD
                ):

                    student_name = student["name"]
                    normalized_id = student_id.casefold()

                    if normalized_id in marked_ids:
                        status = "Already marked"

                    else:
                        saved = record_attendance(
                            student_id,
                            student_name,
                            distance,
                            recorded_at=current_time
                        )

                        marked_ids.add(normalized_id)

                        status = (
                            "Attendance marked"
                            if saved
                            else "Already marked"
                        )

                    display_text = f"{student_name} - {status}"
                    box_color = (0, 255, 0)

                else:
                    display_text = f"Unknown - Distance: {distance:.1f}"
                    box_color = (0, 0, 255)

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + width, y + height),
                    box_color,
                    2
                )

                cv2.putText(
                    frame,
                    display_text,
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    box_color,
                    2
                )

            cv2.putText(
                frame,
                f"Date: {current_time.strftime('%d-%m-%Y')}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Press Q to stop attendance",
                (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.imshow(window_title, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
