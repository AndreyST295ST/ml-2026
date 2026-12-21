"""Tests for the public FastAPI endpoints and upload validation."""

import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from sound_recognition import api
from sound_recognition.api import create_app
from sound_recognition.audio import AudioLoadingError
from sound_recognition.prediction import ClassPrediction, PredictionResult


class StubClassifier:
    """Return deterministic predictions without running feature extraction."""

    classes = ("dog", "rain", "wind")

    def __init__(self, *, reject_audio: bool = False) -> None:
        self.reject_audio = reject_audio
        self.received_path: Path | None = None
        self.received_paths: list[Path] = []
        self.calls = 0

    def predict(self, audio_path: str | Path, top_k: int = 3) -> PredictionResult:
        """Record the temporary path and imitate the production predictor."""

        self.received_path = Path(audio_path)
        self.received_paths.append(self.received_path)
        self.calls += 1
        assert self.received_path.is_file()
        assert self.received_path.suffix == ".wav"
        assert top_k == 3

        if self.reject_audio:
            raise AudioLoadingError("Could not decode uploaded audio.")

        return PredictionResult(
            predictions=(
                ClassPrediction(label="rain", confidence=0.8),
                ClassPrediction(label="wind", confidence=0.15),
                ClassPrediction(label="dog", confidence=0.05),
            ),
            processing_ms=12.5,
        )


def test_health_and_classes_describe_loaded_classifier() -> None:
    """Readiness and class metadata should reflect the startup classifier."""

    with TestClient(create_app(classifier=StubClassifier())) as client:
        health_response = client.get("/health")
        classes_response = client.get("/classes")

    assert health_response.status_code == 200
    assert health_response.json() == {
        "status": "ok",
        "model_loaded": True,
        "classes_count": 3,
    }
    assert classes_response.status_code == 200
    assert classes_response.json() == {
        "count": 3,
        "classes": ["dog", "rain", "wind"],
    }


def test_index_serves_browser_interface_and_static_assets() -> None:
    """The root page should provide the complete upload interface and its assets."""

    with TestClient(create_app(classifier=StubClassifier())) as client:
        page_response = client.get("/")
        style_response = client.get("/static/styles.css")
        script_response = client.get("/static/app.js")
        favicon_response = client.get("/static/favicon.svg")

    assert page_response.status_code == 200
    assert "text/html" in page_response.headers["content-type"]
    assert 'id="prediction-form"' in page_response.text
    assert 'id="audio-preview"' in page_response.text
    assert 'id="prediction-list"' in page_response.text
    assert 'id="waveform-canvas"' in page_response.text
    assert 'id="spectrogram-canvas"' in page_response.text
    assert 'id="supported-class-list"' in page_response.text
    assert 'role="progressbar"' in page_response.text
    assert "WAV, FLAC или OGG · до 10 МБ" in page_response.text
    assert "Классификатор окружающих звуков" in page_response.text
    assert "Полный список поддерживаемых звуков" in page_response.text
    assert "ESC-50 - открытый набор" in page_response.text
    assert "Модель всегда выбирает ближайший из 50 классов ESC-50" in page_response.text
    assert "Что это за звук?" not in page_response.text
    assert "Загрузите короткую запись" not in page_response.text
    assert "Изменение амплитуды во времени" not in page_response.text
    assert "Яркие участки соответствуют большей энергии" not in page_response.text
    assert 'class="step-number"' not in page_response.text
    assert "<details" not in page_response.text
    assert style_response.status_code == 200
    assert "text/css" in style_response.headers["content-type"]
    assert script_response.status_code == 200
    assert "javascript" in script_response.headers["content-type"]
    assert favicon_response.status_code == 200
    assert "image/svg+xml" in favicon_response.headers["content-type"]


def test_predict_returns_top_three_and_removes_temporary_file() -> None:
    """A valid upload should be classified and deleted after processing."""

    classifier = StubClassifier()
    with TestClient(create_app(classifier=classifier)) as client:
        response = client.post(
            "/predict",
            files={"file": ("rain.wav", b"small audio body", "audio/wav")},
        )

    assert response.status_code == 200
    assert response.json() == {
        "filename": "rain.wav",
        "predictions": [
            {"label": "rain", "confidence": 0.8},
            {"label": "wind", "confidence": 0.15},
            {"label": "dog", "confidence": 0.05},
        ],
        "processing_ms": 12.5,
    }
    assert classifier.received_path is not None
    assert not classifier.received_path.exists()


def test_predict_reuses_classifier_for_repeated_requests() -> None:
    """Sequential uploads must reuse one classifier and clean every temp file."""

    classifier = StubClassifier()
    with TestClient(create_app(classifier=classifier)) as client:
        responses = [
            client.post(
                "/predict",
                files={"file": (f"recording-{index}.wav", b"audio", "audio/wav")},
            )
            for index in range(3)
        ]

    assert [response.status_code for response in responses] == [200, 200, 200]
    assert classifier.calls == 3
    assert len(set(classifier.received_paths)) == 3
    assert all(not path.exists() for path in classifier.received_paths)


def test_predict_rejects_unsupported_extension() -> None:
    """Formats outside the documented WAV, FLAC, and OGG set return HTTP 415."""

    with TestClient(create_app(classifier=StubClassifier())) as client:
        response = client.post(
            "/predict",
            files={"file": ("recording.mp3", b"audio", "audio/mpeg")},
        )

    assert response.status_code == 415
    assert "Supported extensions" in response.json()["detail"]


def test_predict_rejects_media_type_that_does_not_match_extension() -> None:
    """A misleading declared media type should fail before model execution."""

    with TestClient(create_app(classifier=StubClassifier())) as client:
        response = client.post(
            "/predict",
            files={"file": ("recording.wav", b"audio", "text/plain")},
        )

    assert response.status_code == 415
    assert "does not match" in response.json()["detail"]


def test_predict_rejects_file_larger_than_configured_limit() -> None:
    """Streaming validation should return HTTP 413 once the limit is crossed."""

    with TestClient(
        create_app(classifier=StubClassifier(), max_upload_bytes=4)
    ) as client:
        response = client.post(
            "/predict",
            files={"file": ("recording.wav", b"12345", "audio/wav")},
        )

    assert response.status_code == 413
    assert "Maximum size is 4 bytes" in response.json()["detail"]


def test_predict_accepts_file_at_exact_configured_limit() -> None:
    """The documented upload limit is inclusive rather than off by one."""

    with TestClient(
        create_app(classifier=StubClassifier(), max_upload_bytes=5)
    ) as client:
        response = client.post(
            "/predict",
            files={"file": ("recording.wav", b"12345", "audio/wav")},
        )

    assert response.status_code == 200


def test_predict_rejects_empty_file() -> None:
    """An empty upload should return a clear validation error."""

    with TestClient(create_app(classifier=StubClassifier())) as client:
        response = client.post(
            "/predict",
            files={"file": ("recording.wav", b"", "audio/wav")},
        )

    assert response.status_code == 422
    assert response.json()["detail"] == "Uploaded file is empty."


def test_predict_turns_decoder_failure_into_client_error() -> None:
    """Damaged supported containers should return HTTP 422 without internals."""

    with TestClient(create_app(classifier=StubClassifier(reject_audio=True))) as client:
        response = client.post(
            "/predict",
            files={"file": ("damaged.wav", b"not a wav stream", "audio/wav")},
        )

    assert response.status_code == 422
    assert response.json()["detail"] == "Could not decode uploaded audio."


def test_full_prediction_stack_accepts_generated_wav() -> None:
    """A real decoder, feature extractor, and saved model should work through HTTP."""

    sample_rate = 8_000
    time_axis = np.arange(sample_rate, dtype=np.float32) / sample_rate
    signal = 0.2 * np.sin(2 * np.pi * 440 * time_axis)
    encoded_audio = io.BytesIO()
    sf.write(encoded_audio, signal, sample_rate, format="WAV")

    with TestClient(create_app()) as client:
        response = client.post(
            "/predict",
            files={"file": ("tone.wav", encoded_audio.getvalue(), "audio/wav")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["filename"] == "tone.wav"
    assert len(payload["predictions"]) == 3
    assert payload["processing_ms"] > 0
    assert all(0 <= item["confidence"] <= 1 for item in payload["predictions"])
    assert [item["confidence"] for item in payload["predictions"]] == pytest.approx(
        sorted(
            (item["confidence"] for item in payload["predictions"]),
            reverse=True,
        )
    )


def test_server_command_uses_deployment_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The executable should honor the host and port assigned by a platform."""

    captured_arguments: dict[str, object] = {}

    def capture_run(application: str, **options: object) -> None:
        """Record Uvicorn arguments without starting a real network server."""

        captured_arguments["application"] = application
        captured_arguments.update(options)

    monkeypatch.setenv("HOST", "0.0.0.0")
    monkeypatch.setenv("PORT", "10000")
    monkeypatch.setattr(api.uvicorn, "run", capture_run)

    api.main()

    assert captured_arguments == {
        "application": "sound_recognition.api:app",
        "host": "0.0.0.0",
        "port": 10000,
        "reload": False,
    }
