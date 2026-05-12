# syntax=docker/dockerfile:1.6
# Hybrid Vision — Phase 4 container.
# CPU-only PyTorch (keeps the image lean and portable). Inference runs at
# ~5-10 fps on a modern x86 CPU which is fine for the demo. Trained YOLO
# weights and demo input videos are baked in so the image is self-contained.

FROM python:3.13.2-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System deps:
#   libgl1, libglib2.0-0  — required by OpenCV (even the headless wheel needs libgl).
#   ffmpeg                 — re-encodes detection output to H.264 so HTML5 <video>
#                            in the browser can play it. Without this, play buttons
#                            are unresponsive in Chrome / Edge.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (largest cacheable layer).
COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

# Application code.
COPY src ./src
COPY app ./app
COPY scripts ./scripts
COPY configs ./configs

# Trained model weights — baked in so the image is self-contained.
# The webapp's LateFusionDetector loads from these exact relative paths.
COPY runs/detect/runs/detect/baseline_v3-2/weights/best.pt \
     /app/runs/detect/runs/detect/baseline_v3-2/weights/best.pt
COPY runs/detect/runs/detect/baseline_event_v1-2/weights/best.pt \
     /app/runs/detect/runs/detect/baseline_event_v1-2/weights/best.pt

# Pre-built synchronised demo videos so the user can run a demo without
# uploading anything from their own machine. Listed by the web UI under
# "Pre-built demo videos".
COPY docs/demo_inputs ./docs/demo_inputs

EXPOSE 8000

# Default command — runs the FastAPI web app on 0.0.0.0:8000.
CMD ["uvicorn", "app.webapp:app", "--host", "0.0.0.0", "--port", "8000"]
