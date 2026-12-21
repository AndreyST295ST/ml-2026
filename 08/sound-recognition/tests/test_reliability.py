"""Tests for reproducible boundary-audio reliability scenarios."""

import numpy as np

from sound_recognition.audio import AudioConfig
from sound_recognition.reliability import build_reliability_scenarios


def test_build_reliability_scenarios_is_deterministic_and_complete() -> None:
    """The check should cover every planned boundary case reproducibly."""

    config = AudioConfig(sample_rate=8_000, duration_seconds=1.0)
    time_axis = np.arange(config.number_of_samples) / config.sample_rate
    signal = np.sin(2 * np.pi * 440 * time_axis).astype(np.float32)

    first = build_reliability_scenarios(signal, config.sample_rate, config)
    second = build_reliability_scenarios(signal, config.sample_rate, config)
    by_name = {scenario.name: scenario for scenario in first}

    assert tuple(by_name) == (
        "reference",
        "quiet",
        "noisy",
        "long",
        "silence",
        "pure_tone",
    )
    assert np.allclose(by_name["quiet"].signal, signal * 0.01)
    assert by_name["long"].signal.size >= config.number_of_samples * 3
    assert np.count_nonzero(by_name["silence"].signal) == 0
    assert np.count_nonzero(by_name["pure_tone"].signal) > 0
    assert np.array_equal(by_name["noisy"].signal, second[2].signal)
