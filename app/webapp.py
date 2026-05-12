"""Hybrid Vision — FastAPI web UI with video upload and playback.

Implements the deliverable required by the AMI 2026 Project Description:
  - file selection of synchronised RGB and event data
  - display input files alongside detection output
  - playback functionality (HTML5 native controls on every video)

Flow:
  1. User picks RGB.mp4 + Event.mp4 (or single image for quick image mode)
  2. Server processes frame-by-frame with the chosen model
     (RGB-only / Event-only / Fusion — late NMS merge)
  3. Server writes an annotated detection.mp4 and returns a page
     with three HTML5 <video controls> players (RGB | Event | Detection)

Run:
    .venv/Scripts/python.exe app/webapp.py
Open http://127.0.0.1:8000
"""

from __future__ import annotations

import base64
import io
import shutil
import sys
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.fusion import LateFusionDetector
from src.utils.visualize import draw_detections
from src.utils.video_encoder import reencode_to_h264, find_ffmpeg

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

OUTPUT_DIR = ROOT / "app/_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
DEMO_DIR   = ROOT / "docs/demo_inputs"


def _pick_device() -> str:
    """Use the first CUDA GPU if available, otherwise fall back to CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            print(f"GPU detected: {name} — running inference on cuda:0")
            return "cuda:0"
    except Exception as e:
        print(f"GPU check failed ({e}) — falling back to CPU")
    print("No CUDA GPU available — running inference on CPU")
    return "cpu"


DEVICE = _pick_device()
print(f"Loading RGB + Event models on {DEVICE}…")
FUSION = LateFusionDetector(device=DEVICE)
print(f"  RGB   : {FUSION._rgb.weights_used}")
print(f"  Event : {FUSION._event.weights_used}")

FFMPEG = find_ffmpeg()
if FFMPEG:
    print(f"ffmpeg found at {FFMPEG} — videos will be re-encoded to H.264 for browser playback")
else:
    print("WARNING: ffmpeg not on PATH — uploaded videos may not play in some browsers")

app = FastAPI(title="Hybrid Vision — Drone Detection")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
if DEMO_DIR.exists():
    app.mount("/demo", StaticFiles(directory=str(DEMO_DIR)), name="demo")


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

CSS = """
body { font-family: system-ui, sans-serif; max-width: 1400px; margin: 1.5em auto; padding: 0 1em; color: #222; }
h1   { margin: 0 0 0.2em; }
.sub { color: #666; margin-bottom: 1.2em; font-size: 0.9em; }
form { background: #f4f4f7; padding: 1.2em; border-radius: 8px; margin-bottom: 1.2em; }
label { display: block; margin: 0.6em 0 0.3em; font-weight: 600; }
.mode-row { display: flex; gap: 1em; margin: 0.2em 0 0.6em; flex-wrap: wrap; }
.mode-row label { font-weight: normal; display: flex; align-items: center; gap: 0.3em; }
input[type=range] { width: 220px; vertical-align: middle; }
button { background: #2b7; color: white; border: 0; padding: 0.6em 1.4em; border-radius: 5px; cursor: pointer; font-size: 1em; margin-top: 0.8em; }
button:disabled { background: #aaa; cursor: wait; }
.tabs { display: flex; gap: 0; margin-bottom: 0; border-bottom: 2px solid #ddd; }
.tab  { padding: 0.6em 1.2em; cursor: pointer; background: #eee; border: none; border-radius: 5px 5px 0 0; font-size: 0.95em; }
.tab.active { background: #2b7; color: #fff; }
.row { display: flex; gap: 0.8em; flex-wrap: wrap; margin-bottom: 1em; }
.col { flex: 1; min-width: 320px; }
.col h3 { margin: 0 0 0.4em; font-size: 1em; }
video, img.result { width: 100%; height: auto; border: 1px solid #ccc; border-radius: 4px; background: #000; }
.det  { background: #eef; padding: 0.6em 0.8em; border-radius: 4px; margin-top: 0.5em; font-family: monospace; font-size: 0.82em; }
.badge { display: inline-block; padding: 0.15em 0.5em; border-radius: 3px; font-size: 0.78em; font-weight: 700; color: #fff; margin-left: 0.4em; }
.rgb-badge   { background: #e55; }
.event-badge { background: #29a; }
.fused-badge { background: #a37; }
.demo-pill { display: inline-block; background: #fff; border: 1px solid #ccc; padding: 0.3em 0.7em; border-radius: 999px; font-size: 0.85em; margin: 0.2em 0.3em 0.2em 0; }
.demo-pill a { text-decoration: none; color: #29a; }
.meta { font-size: 0.85em; color: #666; }
.playback-bar { margin: 0.8em 0; padding: 0.6em 0.8em; background: #f4f4f7; border-radius: 6px; display: flex; gap: 0.5em; align-items: center; flex-wrap: wrap; }
.playback-bar button { background: #29a; color: #fff; border: 0; padding: 0.4em 0.9em; border-radius: 4px; cursor: pointer; font-size: 0.95em; margin-top: 0; }
.playback-bar button:hover { background: #1a8aa3; }
"""

JS = """
function showTab(id) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-panel').forEach(p => p.style.display = 'none');
  document.getElementById('tab-' + id).classList.add('active');
  document.getElementById('panel-' + id).style.display = 'block';
}
function disableForm(btn) { btn.disabled = true; btn.textContent = 'Processing on GPU…'; }

// Synchronised playback: any control on any video drives all videos with class "sync".
function setupSyncedPlayback() {
  const videos = Array.from(document.querySelectorAll('video.sync'));
  if (videos.length < 2) return;
  let syncing = false;
  const others = (v) => videos.filter(o => o !== v);

  videos.forEach(v => {
    v.addEventListener('play', () => {
      if (syncing) return;
      syncing = true;
      others(v).forEach(o => { o.currentTime = v.currentTime; o.play().catch(() => {}); });
      syncing = false;
    });
    v.addEventListener('pause', () => {
      if (syncing) return;
      syncing = true;
      others(v).forEach(o => { if (!o.paused) o.pause(); });
      syncing = false;
    });
    v.addEventListener('seeked', () => {
      if (syncing) return;
      syncing = true;
      others(v).forEach(o => {
        if (Math.abs(o.currentTime - v.currentTime) > 0.05) o.currentTime = v.currentTime;
      });
      syncing = false;
    });
  });
}

function playAll()  { document.querySelectorAll('video.sync').forEach(v => v.play().catch(()=>{})); }
function pauseAll() { document.querySelectorAll('video.sync').forEach(v => v.pause()); }
function restartAll() {
  document.querySelectorAll('video.sync').forEach(v => { v.pause(); v.currentTime = 0; });
}

document.addEventListener('DOMContentLoaded', setupSyncedPlayback);
"""


def _page(body: str) -> str:
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Hybrid Vision — Drone Detection</title>
<style>{CSS}</style></head><body>
<h1>Hybrid Vision — Drone Detection</h1>
<p class="sub">
  <span class="badge rgb-badge">RGB</span> YOLOv8s-p2 baseline_v3 &nbsp;|&nbsp;
  <span class="badge event-badge">Event</span> YOLOv8s-p2 baseline_event_v1 &nbsp;|&nbsp;
  <span class="badge fused-badge">Fusion</span> NMS late-fusion &nbsp;·&nbsp; device: {DEVICE.upper()}
</p>
{body}
<script>{JS}</script>
</body></html>"""


def _index_body() -> str:
    demo_pills = ""
    if DEMO_DIR.exists():
        rgb_files   = sorted(DEMO_DIR.glob("RGB_seq*.mp4"))
        event_files = sorted(DEMO_DIR.glob("Event_seq*.mp4"))
        if rgb_files and event_files:
            demo_pills = '<p class="meta">Pre-built demo videos: '
            for f in rgb_files + event_files:
                demo_pills += f'<span class="demo-pill"><a href="/demo/{f.name}" download>{f.name}</a></span>'
            demo_pills += '<br>Download both for a sequence, then upload them below.</p>'

    return f"""
<div class="tabs">
  <button id="tab-video" class="tab active" onclick="showTab('video')">Video mode (RGB + Event)</button>
  <button id="tab-image" class="tab" onclick="showTab('image')">Image mode (single frame)</button>
</div>

<div id="panel-video" class="tab-panel">
  <form action="/process-videos" method="post" enctype="multipart/form-data" onsubmit="disableForm(this.querySelector('button'))">
    <p class="meta">Upload a synchronised RGB.mp4 and Event.mp4. Both should have the same fps and frame count.</p>

    <label>Detection mode</label>
    <div class="mode-row">
      <label><input type="radio" name="mode" value="fusion" checked> Fusion (RGB + Event)</label>
      <label><input type="radio" name="mode" value="rgb"> RGB only</label>
      <label><input type="radio" name="mode" value="event"> Event only</label>
    </div>

    <label>RGB video (MP4)</label>
    <input type="file" name="rgb_video" accept="video/mp4,video/*" required>

    <label>Event video (MP4)</label>
    <input type="file" name="event_video" accept="video/mp4,video/*" required>

    <label>Confidence threshold: <span id="cv1">0.20</span></label>
    <input type="range" name="confidence" min="0.05" max="0.95" step="0.05" value="0.20"
           oninput="document.getElementById('cv1').textContent=this.value">
    <br><button type="submit">Run detection</button>
  </form>
  {demo_pills}
</div>

<div id="panel-image" class="tab-panel" style="display:none">
  <form action="/process-images" method="post" enctype="multipart/form-data">
    <p class="meta">Quick image-mode: detect on a single RGB + Event frame pair.</p>

    <label>Detection mode</label>
    <div class="mode-row">
      <label><input type="radio" name="mode" value="fusion" checked> Fusion</label>
      <label><input type="radio" name="mode" value="rgb"> RGB only</label>
      <label><input type="radio" name="mode" value="event"> Event only</label>
    </div>

    <label>RGB frame</label>
    <input type="file" name="rgb_image" accept="image/*">

    <label>Event frame</label>
    <input type="file" name="event_image" accept="image/*">

    <label>Confidence threshold: <span id="cv2">0.20</span></label>
    <input type="range" name="confidence" min="0.05" max="0.95" step="0.05" value="0.20"
           oninput="document.getElementById('cv2').textContent=this.value">
    <br><button type="submit">Detect</button>
  </form>
</div>
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _save_upload(upload: UploadFile, dest: Path) -> None:
    with dest.open("wb") as f:
        while chunk := await upload.read(1 << 20):
            f.write(chunk)
    # Re-encode to H.264 so HTML5 <video> can play it (OpenCV's mp4v isn't browser-friendly).
    if FFMPEG:
        reencode_to_h264(dest)


def _bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _png_data_url(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _process_videos(rgb_path: Path, event_path: Path, mode: str, conf: float, out_path: Path) -> dict:
    """Read both videos frame-by-frame, run detection, write annotated detection video.

    For mode='rgb'/'event' we still need only one video; the other is ignored.
    For mode='fusion' we pair frames by index.
    """
    cap_rgb = cv2.VideoCapture(str(rgb_path))
    cap_ev  = cv2.VideoCapture(str(event_path))

    fps = cap_rgb.get(cv2.CAP_PROP_FPS) or 15.0
    w_rgb = int(cap_rgb.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_rgb = int(cap_rgb.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_rgb = int(cap_rgb.get(cv2.CAP_PROP_FRAME_COUNT))
    n_ev  = int(cap_ev.get(cv2.CAP_PROP_FRAME_COUNT))
    n     = min(n_rgb, n_ev)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w_rgb, h_rgb))

    counts = {"rgb": 0, "event": 0, "fused": 0, "frames": 0}
    t_start = time.time()
    i = 0
    while i < n:
        ok_r, rgb_bgr = cap_rgb.read()
        ok_e, ev_bgr  = cap_ev.read()
        if not (ok_r and ok_e):
            break
        rgb = _bgr_to_rgb(rgb_bgr)
        ev  = _bgr_to_rgb(ev_bgr)

        if mode == "rgb":
            dets = FUSION._rgb.predict(rgb, confidence=conf)
            counts["rgb"] += len(dets)
            overlay = draw_detections(rgb, dets)
        elif mode == "event":
            dets = FUSION._event.predict(ev, confidence=conf)
            counts["event"] += len(dets)
            overlay = draw_detections(ev, dets)
        else:
            rgb_d, ev_d, fused = FUSION.predict(rgb, ev, confidence=conf)
            counts["rgb"]   += len(rgb_d)
            counts["event"] += len(ev_d)
            counts["fused"] += len(fused)
            overlay = draw_detections(rgb, fused)

        writer.write(cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        counts["frames"] += 1
        i += 1

    cap_rgb.release()
    cap_ev.release()
    writer.release()

    # Re-encode the detection output to H.264 for browser playback.
    if FFMPEG:
        reencode_to_h264(out_path)

    counts["elapsed_s"] = round(time.time() - t_start, 1)
    counts["fps_processed"] = round(counts["frames"] / max(counts["elapsed_s"], 0.01), 2)
    return counts


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _page(_index_body())


@app.post("/process-videos", response_class=HTMLResponse)
async def process_videos(
    rgb_video:   UploadFile = File(...),
    event_video: UploadFile = File(...),
    mode:        str        = Form("fusion"),
    confidence:  float      = Form(0.20),
) -> str:
    job_id = uuid.uuid4().hex[:8]
    job_dir = OUTPUT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    rgb_path = job_dir / "rgb.mp4"
    ev_path  = job_dir / "event.mp4"
    det_path = job_dir / "detection.mp4"
    await _save_upload(rgb_video,   rgb_path)
    await _save_upload(event_video, ev_path)

    print(f"[{job_id}] mode={mode} conf={confidence} rgb={rgb_video.filename} ev={event_video.filename}")
    counts = _process_videos(rgb_path, ev_path, mode, confidence, det_path)
    print(f"[{job_id}] done — {counts}")

    badge = {"rgb": '<span class="badge rgb-badge">RGB</span>',
             "event": '<span class="badge event-badge">Event</span>',
             "fusion": '<span class="badge fused-badge">Fusion</span>'}[mode]

    body = f"""
<p><a href="/">← Run another</a></p>
<h2>Detection result {badge} &nbsp; <span class="meta">conf ≥ {confidence:.2f}</span></h2>

<div class="playback-bar">
  <button type="button" onclick="playAll()">▶ Play all</button>
  <button type="button" onclick="pauseAll()">⏸ Pause all</button>
  <button type="button" onclick="restartAll()">⟲ Restart all</button>
  <span class="meta">— or play/pause/scrub any single video; the other two follow automatically.</span>
</div>

<div class="row">
  <div class="col">
    <h3>Input — RGB <span class="badge rgb-badge">RGB</span></h3>
    <video class="sync" controls preload="auto" src="/outputs/{job_id}/rgb.mp4"></video>
  </div>
  <div class="col">
    <h3>Input — Event <span class="badge event-badge">Event</span></h3>
    <video class="sync" controls preload="auto" src="/outputs/{job_id}/event.mp4"></video>
  </div>
  <div class="col">
    <h3>Detection output {badge}</h3>
    <video class="sync" controls preload="auto" src="/outputs/{job_id}/detection.mp4"></video>
  </div>
</div>

<div class="det">
  <b>Processing summary</b><br>
  Frames processed : {counts['frames']}<br>
  Elapsed          : {counts['elapsed_s']}s  ({counts['fps_processed']} fps · {DEVICE})<br>
  Detections — RGB: {counts['rgb']}  |  Event: {counts['event']}  |  Fused: {counts['fused']}<br>
  Job ID: {job_id}
</div>
"""
    return _page(body)


@app.post("/process-images", response_class=HTMLResponse)
async def process_images(
    rgb_image:   UploadFile = File(default=None),
    event_image: UploadFile = File(default=None),
    mode:        str        = Form("fusion"),
    confidence:  float      = Form(0.20),
) -> str:
    rgb_arr = ev_arr = None
    if rgb_image is not None and rgb_image.filename:
        raw = await rgb_image.read()
        rgb_arr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
    if event_image is not None and event_image.filename:
        raw = await event_image.read()
        ev_arr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))

    if mode == "rgb" and rgb_arr is None:
        return _page('<p style="color:red">RGB mode requires an RGB image. <a href="/">Back</a></p>')
    if mode == "event" and ev_arr is None:
        return _page('<p style="color:red">Event mode requires an Event image. <a href="/">Back</a></p>')
    if mode == "fusion" and (rgb_arr is None or ev_arr is None):
        return _page('<p style="color:red">Fusion needs both RGB and Event images. <a href="/">Back</a></p>')

    if mode == "rgb":
        dets = FUSION._rgb.predict(rgb_arr, confidence=confidence)
        overlay = draw_detections(rgb_arr, dets)
        cols = [("Input RGB", rgb_arr), ("Detections (RGB)", overlay)]
    elif mode == "event":
        dets = FUSION._event.predict(ev_arr, confidence=confidence)
        overlay = draw_detections(ev_arr, dets)
        cols = [("Input Event", ev_arr), ("Detections (Event)", overlay)]
    else:
        rgb_d, ev_d, fused = FUSION.predict(rgb_arr, ev_arr, confidence=confidence)
        cols = [
            ("RGB + detections",   draw_detections(rgb_arr, rgb_d)),
            ("Event + detections", draw_detections(ev_arr,  ev_d)),
            ("Late fusion (RGB)",  draw_detections(rgb_arr, fused)),
        ]

    panels = "\n".join(
        f'<div class="col"><h3>{name}</h3><img class="result" src="{_png_data_url(arr)}"></div>'
        for name, arr in cols
    )
    body = f'<p><a href="/">← Back</a></p><h2>Image-mode detection</h2><div class="row">{panels}</div>'
    return _page(body)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
