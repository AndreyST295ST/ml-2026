"""Create reproducible prediction examples from the held-out ESC-50 fold."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from sound_recognition.dataset import load_esc50_metadata
from sound_recognition.model_artifact import DEFAULT_MODEL_PATH
from sound_recognition.prediction import AudioClassifier

DEFAULT_DATASET_DIRECTORY = Path("data/ESC-50")
DEFAULT_RESULTS_DIRECTORY = Path("artifacts/results")
DEFAULT_TEST_FOLD = 5


@dataclass(frozen=True)
class EvaluatedRecording:
    """Store the labels and confidence values needed for error analysis."""

    filename: str
    true_label: str
    top_1_label: str
    top_1_confidence: float
    top_2_label: str
    top_2_confidence: float
    top_3_label: str
    top_3_confidence: float

    @property
    def is_correct(self) -> bool:
        """Return whether the model's first choice matches the dataset label."""

        return self.top_1_label == self.true_label

    @property
    def true_label_rank(self) -> int | None:
        """Return the true class position when it appears in the top three."""

        ranked_labels = (self.top_1_label, self.top_2_label, self.top_3_label)
        try:
            return ranked_labels.index(self.true_label) + 1
        except ValueError:
            return None

    def to_csv_row(self) -> dict[str, str | int | float]:
        """Convert the record to stable column names suitable for CSV output."""

        return {
            "filename": self.filename,
            "true_label": self.true_label,
            "top_1_label": self.top_1_label,
            "top_1_confidence": self.top_1_confidence,
            "top_2_label": self.top_2_label,
            "top_2_confidence": self.top_2_confidence,
            "top_3_label": self.top_3_label,
            "top_3_confidence": self.top_3_confidence,
            "is_correct": str(self.is_correct).lower(),
            "true_label_rank": self.true_label_rank or "outside_top_3",
        }


CSV_COLUMNS = tuple(EvaluatedRecording.__dataclass_fields__) + (
    "is_correct",
    "true_label_rank",
)


def evaluate_test_fold(
    classifier: AudioClassifier,
    dataset_directory: str | Path,
    test_fold: int = DEFAULT_TEST_FOLD,
) -> list[EvaluatedRecording]:
    """Run the saved application model on every recording in one ESC-50 fold."""

    metadata = load_esc50_metadata(dataset_directory)
    fold_rows = metadata.loc[metadata["fold"] == test_fold]
    if fold_rows.empty:
        raise ValueError(f"ESC-50 fold {test_fold} does not contain recordings.")

    evaluated: list[EvaluatedRecording] = []
    total = len(fold_rows)
    for position, row in enumerate(fold_rows.itertuples(index=False), start=1):
        result = classifier.predict(row.audio_path, top_k=3)
        first, second, third = result.predictions
        evaluated.append(
            EvaluatedRecording(
                filename=str(row.filename),
                true_label=str(row.category),
                top_1_label=first.label,
                top_1_confidence=first.confidence,
                top_2_label=second.label,
                top_2_confidence=second.confidence,
                top_3_label=third.label,
                top_3_confidence=third.confidence,
            )
        )
        # A compact progress update is helpful because feature extraction is the
        # slowest part of this command and may take several seconds on 400 files.
        if position == 1 or position % 50 == 0 or position == total:
            print(f"Evaluated fold {test_fold}: {position}/{total}")

    return evaluated


def select_demonstration_examples(
    evaluated: list[EvaluatedRecording],
    examples_per_kind: int = 3,
) -> list[EvaluatedRecording]:
    """Select confident correct and incorrect examples with distinct true labels."""

    if examples_per_kind < 1:
        raise ValueError("examples_per_kind must be at least 1.")

    selected: list[EvaluatedRecording] = []
    for expected_correctness in (True, False):
        candidates = sorted(
            (
                recording
                for recording in evaluated
                if recording.is_correct is expected_correctness
            ),
            key=lambda recording: (-recording.top_1_confidence, recording.filename),
        )
        used_true_labels: set[str] = set()
        for recording in candidates:
            # Distinct classes make the demonstration more representative than
            # several nearly identical recordings from one ESC-50 category.
            if recording.true_label in used_true_labels:
                continue
            selected.append(recording)
            used_true_labels.add(recording.true_label)
            if len(used_true_labels) == examples_per_kind:
                break

        if len(used_true_labels) < examples_per_kind:
            kind = "correct" if expected_correctness else "incorrect"
            raise ValueError(
                f"Not enough distinct {kind} examples to select "
                f"{examples_per_kind} recordings."
            )

    return selected


def write_evaluation_csv(
    output_path: str | Path,
    evaluated: list[EvaluatedRecording],
) -> None:
    """Write evaluation rows with fixed headers and reproducible numeric values."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(recording.to_csv_row() for recording in evaluated)


def parse_arguments() -> argparse.Namespace:
    """Parse paths and selection settings for the evaluation command."""

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the saved classifier on ESC-50 fold 5 and select "
            "examples for the project demonstration."
        )
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIRECTORY)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_DIRECTORY)
    parser.add_argument("--fold", type=int, default=DEFAULT_TEST_FOLD)
    parser.add_argument("--examples-per-kind", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    """Evaluate the test fold and save both complete and selected results."""

    arguments = parse_arguments()
    classifier = AudioClassifier(arguments.model)
    evaluated = evaluate_test_fold(classifier, arguments.dataset, arguments.fold)
    selected = select_demonstration_examples(
        evaluated,
        examples_per_kind=arguments.examples_per_kind,
    )

    full_output = arguments.output / f"fold{arguments.fold}_predictions.csv"
    examples_output = arguments.output / "evaluation_examples.csv"
    write_evaluation_csv(full_output, evaluated)
    write_evaluation_csv(examples_output, selected)
    print(f"Saved {len(evaluated)} fold predictions to {full_output}")
    print(f"Saved {len(selected)} demonstration examples to {examples_output}")


if __name__ == "__main__":
    main()
