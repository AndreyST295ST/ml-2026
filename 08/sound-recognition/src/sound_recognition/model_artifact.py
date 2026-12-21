"""Shared version and path definitions for the serialized application model."""

from pathlib import Path

# Training and inference import these lightweight constants from one module.
# Keeping them outside the experiment code prevents the production server from
# importing pandas and plotting libraries that are only needed during training.
MODEL_ARTIFACT_VERSION = 1
DEFAULT_MODEL_PATH = Path("artifacts/model/sound_classifier.joblib")
DEFAULT_METADATA_PATH = Path("artifacts/model/model_metadata.json")
