
import time

import cv2

from src.config import FACE_SAMPLES_DIR, HAAR_CASCADE_PATH
from src.student_manager import get_student_by_id


FACE_SIZE = (200, 200)
CAPTURE_INTERVAL = 0.25


def _get_next_sample_number(student_folder):
    """Find the next available image number for a student."""

    existing_numbers = []

    for image_path in student_folder.glob("sample_*.jpg"):
        try:
            number = int(image_path.stem.split("_")[1])
            existing_numbers.append(number)
        except (IndexError, ValueError):
            continue

    return max(existing_numbers, default=0) + 1


def capture_face_samples(student_id, sample_count=100, camera_index=0):
    """Capture and save face images for a registered student."""

    student = get_student_by_id(student_id)

    if student is None:
        raise ValueError("Student is not registered.")

    if (
        not isinstance(sample_count, int)
        or isinstance(sample_count, bool)
        or sample_count <= 0
    ):
        raise ValueError("Sample count must be a positive integer.")

    student_id = student["student_id"]

    # Validate IDs already present in the student CSV as well.
    if (
        len(student_id) > 64
        or not student_id.isascii()
        or not all(char.isalnum() or char in "_-" for char in student_id)
    ):
        raise ValueError("Invalid student ID for face sample storage.")

    student_folder = FACE_SAMPLES_DIR / f"student_{student_id}"
    student_folder.mkdir(parents=True, exist_ok=True)

    detector = cv2.CascadeClassifier(str(HAAR_CASCADE_PATH))

    if detector.empty():
        raise FileNotFoundError("Could not load the Haar Cascade file.")

    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open the webcam.")

    saved_images = []
    sample_number = _get_next_sample_number(student_folder)
    last_capture_time = 0.0

    window_title = "Face Capture - Press Q to stop"

    try:
        while len(saved_images) < sample_count:

            success, frame = camera.read()

            if not success:
                raise RuntimeError("Could not read a frame from the webcam.")

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.2,
                minNeighbors=5,
                minSize=(80, 80)
            )

            if len(faces) == 1:

                x, y, width, height = faces[0]

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + width, y + height),
                    (0, 255, 0),
                    2
                )

                current_time = time.monotonic()

                if current_time - last_capture_time >= CAPTURE_INTERVAL:

                    padding = int(0.15 * max(width, height))

                    x1 = max(0, x - padding)
                    y1 = max(0, y - padding)
                    x2 = min(gray.shape[1], x + width + padding)
                    y2 = min(gray.shape[0], y + height + padding)

                    face_image = gray[y1:y2, x1:x2]

                    face_image = cv2.resize(
                        face_image,
                        FACE_SIZE,
                        interpolation=cv2.INTER_AREA
                    )

                    image_path = (
                        student_folder / f"sample_{sample_number:04d}.jpg"
                    )

                    saved = cv2.imwrite(str(image_path), face_image)

                    if not saved:
                        raise OSError(f"Could not save image: {image_path}")

                    saved_images.append(image_path)

                    sample_number += 1
                    last_capture_time = current_time

                status = "Face detected - capturing..."

            elif len(faces) > 1:

                for (x, y, width, height) in faces:
                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x + width, y + height),
                        (0, 0, 255),
                        2
                    )

                status = "Multiple faces detected - show only one face"

            else:
                status = "No face detected - look at the camera"

            cv2.putText(
                frame,
                f"Student: {student_id}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Samples: {len(saved_images)}/{sample_count}",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                status,
                (10, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1
            )

            cv2.putText(
                frame,
                "Move your face slightly | Press Q to stop",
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

    return saved_images
