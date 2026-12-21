"""Tests for deterministic audio preprocessing."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from sound_recognition.audio import AudioConfig, load_audio, prepare_audio


def test_prepare_audio_downmixes_resamples_resizes_and_normalizes() -> None:
    """A stereo signal should become a normalized fixed-size mono signal."""

    source_sample_rate = 8_000
    source_time = np.arange(source_sample_rate // 2) / source_sample_rate
    stereo_signal = np.column_stack(
        (
            0.2 * np.sin(2 * np.pi * 220 * source_time),
            0.4 * np.sin(2 * np.pi * 440 * source_time),
        )
    )
    config = AudioConfig(sample_rate=16_000, duration_seconds=1.0)

    prepared = prepare_audio(stereo_signal, source_sample_rate, config)

    assert prepared.shape == (16_000,)
    assert prepared.dtype == np.float32
    assert np.max(np.abs(prepared)) == pytest.approx(config.peak_amplitude)
    # The original recording lasts half a second, so the second half is padding.
    assert np.allclose(prepared[8_100:], 0.0, atol=1e-5)


def test_prepare_audio_preserves_silence() -> None:
    """Peak normalization must not divide a silent signal by zero."""

    config = AudioConfig(sample_rate=8_000, duration_seconds=1.0)
    prepared = prepare_audio(np.zeros(2_000, dtype=np.float32), 8_000, config)

    assert prepared.shape == (8_000,)
    assert np.isfinite(prepared).all()
    assert np.count_nonzero(prepared) == 0


def test_prepare_audio_normalizes_very_quiet_signal() -> None:
    """A quiet recording should use the same stable peak-normalization path."""

    config = AudioConfig(sample_rate=8_000, duration_seconds=1.0)
    time_axis = np.arange(config.number_of_samples) / config.sample_rate
    quiet_signal = 1e-5 * np.sin(2 * np.pi * 440 * time_axis)

    prepared = prepare_audio(quiet_signal, config.sample_rate, config)

    assert np.isfinite(prepared).all()
    assert np.max(np.abs(prepared)) == pytest.approx(config.peak_amplitude)


def test_prepare_audio_rejects_non_finite_samples() -> None:
    """NaN and infinite values must fail before feature extraction."""

    signal = np.asarray([0.0, np.nan, np.inf], dtype=np.float32)

    with pytest.raises(ValueError, match="NaN or infinite"):
        prepare_audio(signal, 8_000)


def test_load_audio_decodes_only_configured_duration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Samples after the model interval must not be decoded into its input."""

    config = AudioConfig(sample_rate=8_000, duration_seconds=1.0)
    audio_path = tmp_path / "long-recording.wav"
    first_second = np.full(config.sample_rate, 0.25, dtype=np.float32)
    remaining_seconds = np.full(config.sample_rate * 9, -0.75, dtype=np.float32)
    sf.write(
        audio_path,
        np.concatenate((first_second, remaining_seconds)),
        config.sample_rate,
        subtype="FLOAT",
    )
    original_sound_file = sf.SoundFile
    requested_frame_counts: list[int] = []

    class TrackingSoundFile:
        """Record the requested frame limit while delegating real decoding."""

        def __init__(self, path: Path) -> None:
            self._audio_file = original_sound_file(path)

        @property
        def samplerate(self) -> int:
            """Expose the source rate used to calculate the bounded read."""

            return self._audio_file.samplerate

        def __enter__(self) -> "TrackingSoundFile":
            return self

        def __exit__(self, *exception: object) -> None:
            self._audio_file.close()

        def read(
            self,
            *,
            frames: int,
            always_2d: bool,
            dtype: str,
        ) -> np.ndarray:
            """Forward the read and retain its explicit maximum frame count."""

            requested_frame_counts.append(frames)
            return self._audio_file.read(
                frames=frames,
                always_2d=always_2d,
                dtype=dtype,
            )

    monkeypatch.setattr("sound_recognition.audio.sf.SoundFile", TrackingSoundFile)

    prepared = load_audio(audio_path, config)

    assert requested_frame_counts == [config.number_of_samples]
    assert prepared.shape == (config.number_of_samples,)
    assert np.allclose(prepared, config.peak_amplitude)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("sample_rate", 0),
        ("duration_seconds", float("nan")),
        ("peak_amplitude", 1.1),
        ("n_fft", -1),
        ("hop_length", 0),
        ("n_mfcc", 0),
    ),
)
def test_audio_config_rejects_invalid_values(field: str, value: object) -> None:
    """Invalid model configuration should be rejected at construction time."""

    with pytest.raises(ValueError):
        AudioConfig(**{field: value})
