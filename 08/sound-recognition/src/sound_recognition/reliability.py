"""Run repeatable robustness scenarios against the saved audio classifier."""

import argparse
import json
import math
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from sound_recognition.audio import DEFAULT_AUDIO_CONFIG, AudioConfig
from sound_recognition.model_artifact import DEFAULT_MODEL_PATH
from sound_recognition.prediction import AudioClassifier

DEFAULT_OUTPUT_PATH = Path("artifacts/results/reliability_results.json")


@dataclass(frozen=True)
class ReliabilityScenario:
    """Describe one waveform variant used by the reliability check."""

    name: str
    description: str
    signal: NDArray[np.float32]
    sample_rate: int


def _read_source_prefix(
    path: Path,
    config: AudioConfig,
) -> tuple[NDArray[np.float32], int]:
    """Read only the source interval that can influence model inference."""

    with sf.SoundFile(path) as audio_file:
        sample_rate = audio_file.samplerate
        signal = audio_file.read(
            frames=math.ceil(sample_rate * config.duration_seconds),
            dtype="float32",
            always_2d=False,
        )

    audio = np.asarray(signal, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError(
            "The reference recording must contain at least one audio sample."
        )
    if not np.isfinite(audio).all():
        raise ValueError("The reference recording contains non-finite samples.")
    return audio, sample_rate


def build_reliability_scenarios(
    source_signal: NDArray[np.floating],
    sample_rate: int,
    config: AudioConfig = DEFAULT_AUDIO_CONFIG,
    *,
    noise_snr_db: float = 10.0,
    random_seed: int = 8,
) -> tuple[ReliabilityScenario, ...]:
    """Create normal, boundary, and out-of-distribution test recordings.

    Quiet and long variants should retain the same useful first-five-second
    content as the reference. The noisy variant measures graceful degradation.
    Silence and a pure tone are deliberately outside the environmental classes;
    they confirm that the closed-set model still returns a valid response, not
    that its label is semantically meaningful for unknown sounds.
    """

    audio = np.asarray(source_signal, dtype=np.float32)
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("source_signal must be a non-empty one-dimensional array.")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    if not math.isfinite(noise_snr_db):
        raise ValueError("noise_snr_db must be finite.")

    source_rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    noise_rms = source_rms / math.sqrt(10 ** (noise_snr_db / 10))
    if noise_rms == 0:
        noise_rms = 0.01
    random_generator = np.random.default_rng(random_seed)
    noisy = audio + random_generator.normal(0.0, noise_rms, audio.size)

    required_samples = math.ceil(sample_rate * config.duration_seconds)
    repetition_count = max(1, math.ceil(required_samples * 3 / audio.size))
    long_audio = np.tile(audio, repetition_count)
    scenario_duration_samples = required_samples
    time_axis = np.arange(scenario_duration_samples) / sample_rate
    pure_tone = 0.2 * np.sin(2 * np.pi * 1_000 * time_axis)

    return (
        ReliabilityScenario(
            "reference",
            "Unmodified reference recording.",
            audio,
            sample_rate,
        ),
        ReliabilityScenario(
            "quiet",
            "Reference amplitude reduced by 40 dB before normalization.",
            audio * 0.01,
            sample_rate,
        ),
        ReliabilityScenario(
            "noisy",
            (
                "Reference mixed with deterministic white noise at "
                f"{noise_snr_db:g} dB SNR."
            ),
            noisy.astype(np.float32),
            sample_rate,
        ),
        ReliabilityScenario(
            "long",
            "Reference repeated to exceed the model interval by at least three times.",
            long_audio.astype(np.float32),
            sample_rate,
        ),
        ReliabilityScenario(
            "silence",
            "Silent input outside the informative training distribution.",
            np.zeros(scenario_duration_samples, dtype=np.float32),
            sample_rate,
        ),
        ReliabilityScenario(
            "pure_tone",
            "One-kilohertz sine wave not represented by an ESC-50 class.",
            pure_tone.astype(np.float32),
            sample_rate,
        ),
    )


def run_reliability_check(
    audio_path: str | Path,
    *,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    repeats: int = 5,
    noise_snr_db: float = 10.0,
) -> dict[str, Any]:
    """Run every scenario repeatedly and return a JSON-ready result summary."""

    if repeats <= 0:
        raise ValueError("repeats must be positive.")

    source_path = Path(audio_path).expanduser().resolve()
    classifier = AudioClassifier(model_path)
    source_signal, source_sample_rate = _read_source_prefix(
        source_path,
        classifier.config,
    )
    scenarios = build_reliability_scenarios(
        source_signal,
        source_sample_rate,
        classifier.config,
        noise_snr_db=noise_snr_db,
    )

    scenario_results: list[dict[str, Any]] = []
    every_processing_time: list[float] = []
    with tempfile.TemporaryDirectory(prefix="sound-recognition-reliability-") as folder:
        temporary_directory = Path(folder)
        for scenario in scenarios:
            scenario_path = temporary_directory / f"{scenario.name}.wav"
            # Floating-point WAV prevents the quiet test from losing information
            # through integer quantization before the server normalizes its peak.
            sf.write(
                scenario_path,
                scenario.signal,
                scenario.sample_rate,
                subtype="FLOAT",
            )

            results = [
                classifier.predict(scenario_path, top_k=3) for _ in range(repeats)
            ]
            rankings = [
                tuple(prediction.label for prediction in result.predictions)
                for result in results
            ]
            processing_times = np.asarray(
                [result.processing_ms for result in results],
                dtype=float,
            )
            every_processing_time.extend(processing_times.tolist())
            first_result = results[0]
            scenario_results.append(
                {
                    "name": scenario.name,
                    "description": scenario.description,
                    "duration_seconds": scenario.signal.size / scenario.sample_rate,
                    "top_predictions": [
                        {
                            "label": prediction.label,
                            "confidence": prediction.confidence,
                        }
                        for prediction in first_result.predictions
                    ],
                    "ranking_consistent": all(
                        ranking == rankings[0] for ranking in rankings[1:]
                    ),
                    "first_processing_ms": float(processing_times[0]),
                    "mean_processing_ms": float(np.mean(processing_times)),
                    "p95_processing_ms": float(np.percentile(processing_times, 95)),
                    "maximum_processing_ms": float(np.max(processing_times)),
                }
            )

    reference_label = scenario_results[0]["top_predictions"][0]["label"]
    for scenario_result in scenario_results:
        scenario_result["matches_reference_top_label"] = (
            scenario_result["top_predictions"][0]["label"] == reference_label
        )

    warm_processing_times = np.asarray(every_processing_time[1:], dtype=float)
    try:
        displayed_source_path = source_path.relative_to(Path.cwd())
    except ValueError:
        displayed_source_path = Path(source_path.name)
    resolved_model_path = classifier.model_path
    try:
        displayed_model_path = resolved_model_path.relative_to(Path.cwd())
    except ValueError:
        displayed_model_path = Path(resolved_model_path.name)

    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "source_audio": str(displayed_source_path),
        "model_path": str(displayed_model_path),
        "repeats_per_scenario": repeats,
        "noise_snr_db": noise_snr_db,
        "total_predictions": repeats * len(scenario_results),
        "all_rankings_consistent": all(
            scenario["ranking_consistent"] for scenario in scenario_results
        ),
        "cold_start_processing_ms": every_processing_time[0],
        "warm_mean_processing_ms": float(np.mean(warm_processing_times)),
        "warm_p95_processing_ms": float(np.percentile(warm_processing_times, 95)),
        "warm_maximum_processing_ms": float(np.max(warm_processing_times)),
        "scenarios": scenario_results,
    }


def parse_arguments() -> argparse.Namespace:
    """Parse the reference recording and reliability-check settings."""

    parser = argparse.ArgumentParser(
        description="Check repeated predictions for boundary audio scenarios."
    )
    parser.add_argument("audio", type=Path, help="Reference WAV, FLAC, or OGG file.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--noise-snr-db", type=float, default=10.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def main() -> None:
    """Run the reliability scenarios and write their measurements as JSON."""

    arguments = parse_arguments()
    results = run_reliability_check(
        arguments.audio,
        model_path=arguments.model,
        repeats=arguments.repeats,
        noise_snr_db=arguments.noise_snr_db,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
