#!/usr/bin/env bash

# Build the production image and verify the same public workflow a user needs:
# readiness, the browser page, the class catalogue, and a real audio prediction.
set -Eeuo pipefail

image_name="${1:-sound-recognition:local}"
container_name="sound-recognition-smoke-$RANDOM"
host_port="${SOUND_RECOGNITION_TEST_PORT:-8000}"
temporary_directory="$(mktemp -d)"
container_started=false

cleanup() {
    # Removing the stopped test container makes the script safe to run again.
    exit_status=$?
    if [[ "$container_started" == true ]]; then
        # Failed requests are much easier to diagnose when server logs are shown
        # before the short-lived smoke-test container is removed.
        if [[ "$exit_status" -ne 0 ]]; then
            docker logs "$container_name" >&2 || true
        fi
        docker rm --force "$container_name" >/dev/null 2>&1 || true
    fi
    rm -rf "$temporary_directory"
    return "$exit_status"
}
trap cleanup EXIT

docker build --tag "$image_name" .

# The root filesystem is read-only in the smoke test. A small temporary volume
# is sufficient for streamed uploads because the API rejects files above 10 MiB.
docker run \
    --detach \
    --name "$container_name" \
    --read-only \
    --tmpfs /tmp:rw,noexec,nosuid,size=64m \
    --publish "127.0.0.1:${host_port}:8000" \
    "$image_name" >/dev/null
container_started=true

base_url="http://127.0.0.1:${host_port}"
health_file="$temporary_directory/health.json"
container_ready=false

# Model loading can take longer on the first container start. Polling gives it
# up to 60 seconds and prints container logs if readiness never succeeds.
for _ in {1..60}; do
    if curl --fail --silent --show-error "$base_url/health" >"$health_file"; then
        container_ready=true
        break
    fi
    sleep 1
done

if [[ "$container_ready" != true ]]; then
    docker logs "$container_name"
    echo "Container did not become ready within 60 seconds." >&2
    exit 1
fi

curl --fail --silent --show-error "$base_url/" >"$temporary_directory/index.html"
curl --fail --silent --show-error "$base_url/classes" \
    >"$temporary_directory/classes.json"

# A generated one-second sine wave avoids depending on the separately downloaded
# ESC-50 dataset while still exercising decoding, features, and the saved model.
python3 - "$temporary_directory/tone.wav" <<'PYTHON'
import math
import struct
import sys
import wave

output_path = sys.argv[1]
sample_rate = 8_000
sample_count = sample_rate

with wave.open(output_path, "wb") as output:
    output.setnchannels(1)
    output.setsampwidth(2)
    output.setframerate(sample_rate)
    samples = (
        struct.pack(
            "<h",
            round(6_000 * math.sin(2 * math.pi * 440 * index / sample_rate)),
        )
        for index in range(sample_count)
    )
    output.writeframes(b"".join(samples))
PYTHON

curl --fail --silent --show-error \
    --form "file=@$temporary_directory/tone.wav;type=audio/wav" \
    "$base_url/predict" >"$temporary_directory/prediction.json"

# Validate response structure with the host's standard Python installation so
# the check has no jq dependency and fails on an incomplete API response.
python3 - \
    "$health_file" \
    "$temporary_directory/classes.json" \
    "$temporary_directory/prediction.json" <<'PYTHON'
import json
import sys
from pathlib import Path

health, classes, prediction = (
    json.loads(Path(path).read_text(encoding="utf-8")) for path in sys.argv[1:]
)

assert health == {"status": "ok", "model_loaded": True, "classes_count": 50}
assert classes["count"] == 50
assert len(classes["classes"]) == 50
assert prediction["filename"] == "tone.wav"
assert len(prediction["predictions"]) == 3
assert prediction["processing_ms"] > 0
assert all(0 <= item["confidence"] <= 1 for item in prediction["predictions"])
PYTHON

echo "Container smoke test passed at $base_url."
