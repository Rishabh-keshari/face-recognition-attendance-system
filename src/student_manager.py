
import csv
from datetime import datetime

from src.config import STUDENT_DETAILS_FILE


FIELDNAMES = ["student_id", "name", "registered_at"]


def get_all_students():
    """Return all registered students."""

    if not STUDENT_DETAILS_FILE.exists():
        return []

    with open(
        STUDENT_DETAILS_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            return []

        missing_fields = set(FIELDNAMES) - set(reader.fieldnames)

        if missing_fields:
            raise ValueError(
                f"Student CSV is missing columns: {', '.join(sorted(missing_fields))}"
            )

        return [
            student
            for student in reader
            if student.get("student_id") and student.get("name")
        ]


def get_student_by_id(student_id):
    """Find a student using their ID."""

    if student_id is None:
        return None

    student_id = str(student_id).strip()

    if not student_id:
        return None

    for student in get_all_students():
        if student["student_id"].casefold() == student_id.casefold():
            return student

    return None


def register_student(student_id, name):
    """Register a new student and save their details."""

    if student_id is None or name is None:
        raise ValueError("Student ID and name are required.")

    student_id = str(student_id).strip()
    name = str(name).strip()

    if not student_id or not name:
        raise ValueError("Student ID and name cannot be empty.")

    # Keep student IDs safe for use in folder names.
    if (
        len(student_id) > 64
        or not student_id.isascii()
        or not all(
            char.isalnum() or char in "_-"
            for char in student_id
        )
    ):
        raise ValueError(
            "Student ID can contain only letters, numbers, hyphens and underscores."
        )

    if any(char in name for char in "\r\n"):
        raise ValueError("Student name cannot contain line breaks.")

    # Check whether this student ID is already registered.
    if get_student_by_id(student_id):
        raise ValueError(
            f"Student ID '{student_id}' is already registered."
        )

    student = {
        "student_id": student_id,
        "name": name,
        "registered_at": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
    }

    STUDENT_DETAILS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    file_exists = (
        STUDENT_DETAILS_FILE.exists()
        and STUDENT_DETAILS_FILE.stat().st_size > 0
    )

    with open(
        STUDENT_DETAILS_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(student)

    return student
