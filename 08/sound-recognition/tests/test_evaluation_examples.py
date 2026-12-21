"""Tests for reproducible selection of evaluation examples."""

import csv
from pathlib import Path

import pytest

from sound_recognition.evaluation_examples import (
    CSV_COLUMNS,
    EvaluatedRecording,
    select_demonstration_examples,
    write_evaluation_csv,
)


def _recording(
    filename: str,
    true_label: str,
    predicted_label: str,
    confidence: float,
) -> EvaluatedRecording:
    """Create a compact evaluation row with a deterministic top-three ranking."""

    return EvaluatedRecording(
        filename=filename,
        true_label=true_label,
        top_1_label=predicted_label,
        top_1_confidence=confidence,
        top_2_label="rain",
        top_2_confidence=0.2,
        top_3_label="wind",
        top_3_confidence=0.1,
    )


def test_selection_returns_confident_examples_from_distinct_classes() -> None:
    """Selection should cover both outcomes without repeating a true class."""

    evaluated = [
        _recording("correct-a.wav", "dog", "dog", 0.95),
        _recording("correct-a-lower.wav", "dog", "dog", 0.90),
        _recording("correct-b.wav", "cat", "cat", 0.85),
        _recording("wrong-a.wav", "frog", "siren", 0.92),
        _recording("wrong-a-lower.wav", "frog", "dog", 0.88),
        _recording("wrong-b.wav", "pig", "car_horn", 0.80),
    ]

    selected = select_demonstration_examples(evaluated, examples_per_kind=2)

    assert [row.filename for row in selected] == [
        "correct-a.wav",
        "correct-b.wav",
        "wrong-a.wav",
        "wrong-b.wav",
    ]


def test_selection_rejects_an_impossible_example_count() -> None:
    """The command should explain when a requested group cannot be produced."""

    evaluated = [
        _recording("correct.wav", "dog", "dog", 0.9),
        _recording("wrong.wav", "frog", "dog", 0.8),
    ]

    with pytest.raises(ValueError, match="Not enough distinct correct examples"):
        select_demonstration_examples(evaluated, examples_per_kind=2)


def test_csv_output_contains_derived_evaluation_columns(tmp_path: Path) -> None:
    """CSV output should retain rankings and explicit correctness indicators."""

    output_path = tmp_path / "examples.csv"
    evaluated = [_recording("example.wav", "dog", "dog", 0.9)]

    write_evaluation_csv(output_path, evaluated)

    with output_path.open(encoding="utf-8", newline="") as input_file:
        rows = list(csv.DictReader(input_file))
    assert tuple(rows[0]) == CSV_COLUMNS
    assert rows[0]["is_correct"] == "true"
    assert rows[0]["true_label_rank"] == "1"
