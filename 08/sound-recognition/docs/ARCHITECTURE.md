# Application Architecture

## Overview

The project uses one FastAPI process for the browser interface, HTTP API, and
machine-learning inference. The trained model loads once during application
startup and remains in memory for subsequent requests.

```mermaid
flowchart LR
    U[Browser user] -->|Selects audio| B[HTML, CSS and JavaScript]
    B -->|Local Web Audio API| V[Waveform and spectrogram]
    B -->|POST /predict| A[FastAPI application]
    A --> C[Upload validation]
    C --> P[Audio preprocessing]
    P --> F[424-feature extraction]
    F --> M[StandardScaler and RBF SVM]
    M --> R[Top-three ranked result]
    R -->|JSON| B
    A -->|GET /classes| B
    A -->|GET /health| H[Render health check]
```

## Request Path

1. The browser checks the filename extension, declared type, size, and empty
   files before upload.
2. `POST /predict` repeats all security-relevant validation on the server.
3. The audio loader decodes at most five seconds, converts the signal to mono,
   resamples it to 22,050 Hz, pads or crops it to 110,250 samples, and applies
   peak normalization.
4. The feature extractor produces 424 values from MFCC, delta MFCC, chroma,
   basic spectral statistics, log-mel bands, and spectral contrast.
5. The saved pipeline scales the values and calculates RBF SVM decision scores
   for the 50 ESC-50 classes.
6. The prediction module converts the scores to normalized ranking confidence,
   returns the three highest-ranked classes, and reports complete processing
   time.
7. The browser renders the ranking while keeping the selected recording and
   locally generated visualizations available.

## Main Components

| Component | Responsibility | Main files |
|---|---|---|
| Browser interface | Upload, playback, visualization, result display, and client-side validation | `templates/index.html`, `static/app.js`, `static/styles.css` |
| FastAPI server | Page delivery, API endpoints, upload limits, temporary-file lifecycle, and error mapping | `api.py` |
| Audio pipeline | Bounded decoding, mono conversion, resampling, fixed duration, and normalization | `audio.py` |
| Feature pipeline | Baseline and improved numerical representations | `features.py` |
| Inference | Model validation, feature extraction, ranking, and timing | `prediction.py` |
| Training and evaluation | Baselines, model selection, fold-5 evaluation, saved model, and demonstration examples | `experiments.py`, `improved_experiments.py`, `model_training.py`, `evaluation_examples.py` |
| Deployment | Locked Docker build, hardened Compose service, and Render configuration | `Dockerfile`, `compose.yaml`, `render.yaml` |

## Model Lifecycle

```mermaid
flowchart LR
    D[ESC-50 data] --> E[Feature extraction]
    E --> T[Training folds 1 to 4]
    T --> S[Cross-validation and selection]
    S --> X[Untouched fold 5 evaluation]
    S --> J[sound_classifier.joblib]
    J --> A[FastAPI startup]
    A --> I[Repeated inference]
```

ESC-50 folds 1-4 supply both training data and the predefined validation splits
used during model selection. Fold 5 remains outside all parameter selection and
is used for final evaluation only. The serialized artifact records its schema,
audio configuration, feature order, class order, and fitted estimator so that
incompatible code fails explicitly during startup.

## Deployment Boundary

The production image contains the application package, locked runtime
dependencies, templates, static assets, and saved model. It excludes ESC-50,
feature caches, notebooks, tests, development tools, and research dependencies.
The process runs as the unprivileged `app` user. Compose additionally applies a
read-only root filesystem and a bounded temporary filesystem for uploads and
Numba cache files.

## Known Limitations

- The classifier is closed-set and always chooses labels from ESC-50, even for
  silence or an unknown sound.
- Ranking confidence comes from softmax-normalized SVM decision scores and is
  not a calibrated probability.
- Only the first five seconds affect the prediction.
- The model predicts one dominant class and does not locate multiple sounds in
  time.
- A free Render instance may need extra time to start after an idle period.
