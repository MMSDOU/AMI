#!/usr/bin/env bash
# Smoke-test for the Hybrid Vision Docker image.
# Builds the container, starts it, hits the /healthz-equivalent (GET /),
# and confirms a 200 response. Run from the project root.
#
# Usage:
#     bash scripts/docker_smoketest.sh

set -euo pipefail

IMAGE_TAG="hybrid-vision:phase4"
CONTAINER_NAME="hybrid-vision-smoketest"
HOST_PORT=8001            # use a different port so we don't fight local dev server on 8000

echo "[1/5] Building image..."
docker build -t "$IMAGE_TAG" .

echo "[2/5] Cleaning up old test container (if any)..."
docker rm -f "$CONTAINER_NAME" 2>/dev/null || true

echo "[3/5] Starting container on host port ${HOST_PORT}..."
docker run -d --name "$CONTAINER_NAME" -p "${HOST_PORT}:8000" "$IMAGE_TAG"

echo "[4/5] Waiting for the FastAPI app to come up..."
for i in $(seq 1 30); do
    if curl -fsS "http://127.0.0.1:${HOST_PORT}/" >/dev/null 2>&1; then
        echo "       App is responding on port ${HOST_PORT}."
        break
    fi
    sleep 1
    if [ "$i" -eq 30 ]; then
        echo "FAIL: container never responded. Logs:"
        docker logs "$CONTAINER_NAME"
        docker rm -f "$CONTAINER_NAME" >/dev/null
        exit 1
    fi
done

echo "[5/5] Checking that the home page lists the demo videos..."
HOME=$(curl -fsS "http://127.0.0.1:${HOST_PORT}/")
if echo "$HOME" | grep -q "RGB_seq101.mp4" && echo "$HOME" | grep -q "Event_seq101.mp4"; then
    echo "       Demo videos visible on the home page."
else
    echo "WARN: home page rendered but demo videos not listed. Check Dockerfile COPY of docs/demo_inputs/"
fi

echo ""
echo "SUCCESS: container is up at http://127.0.0.1:${HOST_PORT}/"
echo "Stop with:   docker rm -f ${CONTAINER_NAME}"
