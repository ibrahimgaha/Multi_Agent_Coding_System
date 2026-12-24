import csv

import pytest

from app.utils.csv_grades import process_student_grades


def write_grades(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        csv.writer(file).writerows(rows)
    return path


def test_missing_file(tmp_path):
    missing = tmp_path / "missing.csv"
    with pytest.raises(FileNotFoundError, match="missing.csv"):
        process_student_grades(missing)


@pytest.mark.parametrize(
    "headers", [[], ["Student_Name", "grade"], ["student_name", "Grade"], ["name", "score"]]
)
def test_required_headers_are_case_sensitive(tmp_path, headers):
    file = write_grades(tmp_path / "grades.csv", [headers])
    with pytest.raises(ValueError, match="Missing required header"):
        process_student_grades(file)


def test_bom_whitespace_boundaries_duplicates_and_order(tmp_path):
    file = write_grades(
        tmp_path / "grades.csv",
        [
            [" grade ", " student_name ", "notes"],
            [" 20 ", "  Zoë  ", ""],
            [" 9.5 ", " Alex ", ""],
            ["10", "Zoë", ""],
            ["0", "Alex", ""],
            ["12.5", "Alex", ""],
        ],
    )
    assert process_student_grades(file) == {
        "average": 10.4,
        "passed": ["Zoë", "Zoë", "Alex"],
        "failed": ["Alex", "Alex"],
        "valid_count": 5,
        "skipped_count": 0,
    }


def test_invalid_and_incomplete_rows_are_counted(tmp_path):
    file = write_grades(
        tmp_path / "grades.csv",
        [
            ["student_name", "grade"],
            ["", "12"],
            ["A", ""],
            ["B", "not a grade"],
            ["C", "-0.1"],
            ["D", "20.1"],
            ["E", "NaN"],
            ["F", "inf"],
            ["G"],
            [],
            ["H", "11", "extra"],
            ["Valid", "10"],
        ],
    )
    assert process_student_grades(file) == {
        "average": 10.0,
        "passed": ["Valid"],
        "failed": [],
        "valid_count": 1,
        "skipped_count": 10,
    }


@pytest.mark.parametrize(
    "rows, skipped",
    [
        ([["student_name", "grade"]], 0),
        ([["student_name", "grade"], ["A", "bad"], ["", "10"]], 2),
    ],
)
def test_no_valid_records(tmp_path, rows, skipped):
    file = write_grades(tmp_path / "grades.csv", rows)
    assert process_student_grades(file) == {
        "average": 0.0,
        "passed": [],
        "failed": [],
        "valid_count": 0,
        "skipped_count": skipped,
    }


def test_quoted_name_and_optional_columns(tmp_path):
    file = write_grades(
        tmp_path / "grades.csv",
        [
            ["student_name", "grade", "notes"],
            ["  Smith, Jane  ", " 13.25 ", "quoted"],
            ["No notes", "8"],
        ],
    )
    result = process_student_grades(str(file))
    assert result["average"] == 10.625
    assert result["passed"] == ["Smith, Jane"]
    assert result["failed"] == ["No notes"]
    assert result["valid_count"] == 2
