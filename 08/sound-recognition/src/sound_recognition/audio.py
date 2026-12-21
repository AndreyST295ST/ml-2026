"""Audio loading and preprocessing shared by training and inference."""

import math
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from numpy.typing import NDArray


@dataclass(frozen=True)
class AudioConfig:
    """Parameters that define the single audio format used by the project."""

    sample_rate: int = 22_050
    duration_seconds: float = 5.0
    peak_amplitude: float = 0.95
    n_fft: int = 2_048
    hop_length: int = 512
    n_mfcc: int = 20

    def __post_init__(self) -> None:
        """Reject invalid settings before they reach audio libraries.

        The configuration is also stored inside the serialized model artifact.
        Validating it when the dataclass is created makes a damaged or manually
        edited artifact fail during application startup instead of during the
        first user request.
        """

        if not isinstance(self.sample_rate, int) or self.sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer.")
        if not math.isfinite(self.duration_seconds) or self.duration_seconds <= 0:
            raise ValueError("duration_seconds must be a positive finite number.")
        if not math.isfinite(self.peak_amplitude) or not 0 < self.peak_amplitude <= 1:
            raise ValueError("peak_amplitude must be between 0 and 1.")
        for name, value in (
            ("n_fft", self.n_fft),
            ("hop_length", self.hop_length),
            ("n_mfcc", self.n_mfcc),
        ):
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

    @property
    def number_of_samples(self) -> int:
        """Return the exact signal length expected by the feature extractor."""

        return round(self.sample_rate * self.duration_seconds)


DEFAULT_AUDIO_CONFIG = AudioConfig()
SUPPORTED_AUDIO_EXTENSIONS = frozenset({".flac", ".ogg", ".wav"})


class AudioLoadingError(ValueError):
    """Report an audio file that cannot be decoded by the project pipeline."""


def prepare_audio(
    signal: NDArray[np.floating],
    source_sample_rate: int,
    config: AudioConfig = DEFAULT_AUDIO_CONFIG,
) -> NDArray[np.float32]:
    """Convert an in-memory signal to mono, resample, resize, and normalize it.

    Two-dimensional input is expected in the sample-major layout returned by
    ``soundfile``: ``(number_of_samples, number_of_channels)``. Short signals are
    padded with silence at the end, while long signals are cropped. Peak
    normalization preserves the shape of the waveform and leaves silence intact.
    """

    if source_sample_rate <= 0:
        raise ValueError("The source sample rate must be a positive integer.")

    audio = np.asarray(signal, dtype=np.float32)
    if audio.ndim == 2:
        # Averaging all channels provides a deterministic mono downmix without
        # selecting one channel and silently discarding information from others.
        audio = audio.mean(axis=1)
    elif audio.ndim != 1:
        raise ValueError("Audio must be a one-dimensional or two-dimensional array.")

    if audio.size == 0:
        raise ValueError("Audio must contain at least one sample.")
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains NaN or infinite sample values.")

    if source_sample_rate != config.sample_rate:
        audio = librosa.resample(
            audio,
            orig_sr=source_sample_rate,
            target_sr=config.sample_rate,
        )

    # ``fix_length`` applies zero-padding or right-side cropping, so every file
    # produces the same number of time frames and therefore the same feature size.
    audio = librosa.util.fix_length(audio, size=config.number_of_samples)

    peak = float(np.max(np.abs(audio)))
    if peak > 0.0:
        audio = audio * (config.peak_amplitude / peak)

    return np.asarray(audio, dtype=np.float32)


def load_audio(
    path: str | Path,
    config: AudioConfig = DEFAULT_AUDIO_CONFIG,
) -> NDArray[np.float32]:
    """Read an audio file and return it in the project's standard format."""

    audio_path = Path(path).expanduser()
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {audio_path}")

    extension = audio_path.suffix.lower()
    if extension not in SUPPORTED_AUDIO_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        raise AudioLoadingError(
            f"Unsupported audio file extension '{extension or '<none>'}'. "
            f"Supported extensions: {supported}."
        )

    try:
        # The classifier uses only the first configured interval, so decoding a
        # complete long recording would waste memory without affecting the result.
        # Reading a bounded number of source frames is especially important for a
        # highly compressed OGG file whose decoded signal can be much larger than
        # its uploaded representation.
        with sf.SoundFile(audio_path) as audio_file:
            source_sample_rate = audio_file.samplerate
            frames_to_read = math.ceil(source_sample_rate * config.duration_seconds)
            signal = audio_file.read(
                frames=frames_to_read,
                always_2d=False,
                dtype="float32",
            )
    except (OSError, RuntimeError, ValueError) as error:
        # A stable project-specific exception lets the future HTTP API turn all
        # decoder failures into a clear client error without exposing internals.
        raise AudioLoadingError(f"Could not decode audio file: {audio_path}") from error

    return prepare_audio(signal, source_sample_rate, config)
