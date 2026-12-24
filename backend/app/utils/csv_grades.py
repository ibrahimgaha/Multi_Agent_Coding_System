"""Read and summarize student grades from a CSV file."""

import csv
from os import PathLike


def process_student_grades(file_path: str | PathLike[str]) -> dict[str, float | int | list[str]]:
    """Summarize valid grades, preserving the order and duplicates of student names."""
    passed: list[str] = []
    failed: list[str] = []
    total = 0.0
    valid_count = 0
    skipped_count = 0

    with open(file_path, encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.reader(csv_file)
        headers = [header.strip() for header in next(reader, [])]
        required = {"student_name", "grade"}
        missing = required - set(headers)
        if missing:
            raise ValueError(f"Missing required header(s): {', '.join(sorted(missing))}")
        name_index = headers.index("student_name")
        grade_index = headers.index("grade")

        for row in reader:
            if len(row) > len(headers) or len(row) <= max(name_index, grade_index):
                skipped_count += 1
                continue
            name = row[name_index].strip()
            grade_text = row[grade_index].strip()
            if not name:
                skipped_count += 1
                continue
            try:
                grade = float(grade_text)
            except ValueError:
                skipped_count += 1
                continue
            if not 0.0 <= grade <= 20.0:
                skipped_count += 1
                continue

            valid_count += 1
            total += grade
            (passed if grade >= 10.0 else failed).append(name)

    return {
        "average": total / valid_count if valid_count else 0.0,
        "passed": passed,
        "failed": failed,
        "valid_count": valid_count,
        "skipped_count": skipped_count,
    }
