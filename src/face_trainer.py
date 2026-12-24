
import json
import os

import cv2
import numpy as np

from src.config import (
    FACE_SAMPLES_DIR,
    LABEL_MAP_FILE,
    LBPH_MODEL_FILE,
)
from src.student_manager import get_all_students


FACE_SIZE = (200, 200)
MIN_SAMPLES_PER_STUDENT = 5


def _is_valid_student_id(student_id):
    """Check whether a student ID is safe to use as a folder name."""

    return (
        isinstance(student_id, str)
        and 0 < len(student_id) <= 64
        and student_id.isascii()
        and all(char.isalnum() or char in "_-" for char in student_id)
    )


def _load_label_map():
    """Load previously assigned numerical labels."""

    if not LABEL_MAP_FILE.exists():
        return {}

    with open(LABEL_MAP_FILE, "r", encoding="utf-8") as file:
        label_map = json.load(file)

    if not isinstance(label_map, dict):
        raise ValueError("Invalid label mapping file.")

    labels = []

    for student_id, label in label_map.items():

        if not _is_valid_student_id(student_id):
            raise ValueError("Invalid student ID in label mapping.")

        if type(label) is not int or label < 0:
            raise ValueError("Invalid numerical label in mapping.")

        labels.append(label)

    if len(labels) != len(set(labels)):
        raise ValueError("Duplicate numerical labels found.")

    return label_map


def _load_student_images(student_folder):
    """Load valid grayscale images from a student's folder."""

    images = []
    unreadable_images = []

    for image_path in sorted(student_folder.glob("sample_*.jpg")):

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            unreadable_images.append(image_path.name)
            continue

        if image.shape != (FACE_SIZE[1], FACE_SIZE[0]):
            image = cv2.resize(image, FACE_SIZE)

        images.append(image)

    return images, unreadable_images


def train_face_model():
    """Train an LBPH recognizer using the available student samples."""

    students = get_all_students()

    if not students:
        raise ValueError("No registered students found.")

    label_map = _load_label_map()

    faces = []
    labels = []

    trained_students = []
    skipped_students = []
    unreadable_images = []

    seen_ids = set()

    for student in students:

        student_id = str(student.get("student_id", "")).strip()

        if not _is_valid_student_id(student_id):
            raise ValueError(f"Invalid student ID: {student_id!r}")

        normalized_id = student_id.casefold()

        if normalized_id in seen_ids:
            raise ValueError(f"Duplicate student ID found: {student_id}")

        seen_ids.add(normalized_id)

        student_folder = (
            FACE_SAMPLES_DIR / f"student_{student_id}"
        )

        if not student_folder.exists():
            skipped_students.append({
                "student_id": student_id,
                "reason": "No face sample directory found."
            })
            continue

        student_images, bad_images = _load_student_images(student_folder)

        unreadable_images.extend(
            f"{student_id}/{filename}"
            for filename in bad_images
        )

        if len(student_images) < MIN_SAMPLES_PER_STUDENT:
            skipped_students.append({
                "student_id": student_id,
                "reason": (
                    f"Only {len(student_images)} valid images found. "
                    f"At least {MIN_SAMPLES_PER_STUDENT} are required."
                )
            })
            continue

        # Preserve an existing label or assign a new one.
        if student_id not in label_map:
            next_label = max(label_map.values(), default=-1) + 1
            label_map[student_id] = next_label

        student_label = label_map[student_id]

        faces.extend(student_images)
        labels.extend([student_label] * len(student_images))

        trained_students.append(student_id)

    if not faces:
        raise ValueError(
            "No students have enough valid face samples for training."
        )

    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=1,
        neighbors=8,
        grid_x=8,
        grid_y=8
    )

    recognizer.train(
        faces,
        np.asarray(labels, dtype=np.int32)
    )

    # Prepare temporary files before replacing the previous artifacts.
    LBPH_MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)

    model_temp = LBPH_MODEL_FILE.with_name(
        f"{LBPH_MODEL_FILE.stem}.tmp{LBPH_MODEL_FILE.suffix}"
    )

    map_temp = LABEL_MAP_FILE.with_name(
        f"{LABEL_MAP_FILE.stem}.tmp{LABEL_MAP_FILE.suffix}"
    )

    try:
        recognizer.save(str(model_temp))

        with open(map_temp, "w", encoding="utf-8") as file:
            json.dump(
                label_map,
                file,
                indent=4,
                sort_keys=True
            )

        os.replace(model_temp, LBPH_MODEL_FILE)
        os.replace(map_temp, LABEL_MAP_FILE)

    finally:
        model_temp.unlink(missing_ok=True)
        map_temp.unlink(missing_ok=True)

    return {
        "students_trained": len(trained_students),
        "images_used": len(faces),
        "trained_student_ids": trained_students,
        "skipped_students": skipped_students,
        "unreadable_images": unreadable_images,
        "model_path": str(LBPH_MODEL_FILE),
        "label_map_path": str(LABEL_MAP_FILE)
    }
