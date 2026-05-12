# Data Format

This document covers two distinct surfaces:

1. **FRED dataset layout** — what the training pipeline reads off disk.
2. **Web app input format** — what the FastAPI demo accepts via file upload.

---

## 1. FRED dataset layout

Source links:
- Website: https://miccunifi.github.io/FRED/
- GitHub: https://github.com/miccunifi/FRED
- Paper: https://arxiv.org/pdf/2506.05163

### Top-level

```
FRED/
├── train/
│   ├── 0/   1/   2/  ...   15/         # train sequences 0–15
└── test/
    ├── 100/   101/   102/  ...         # test sequences 100+
```

### Per-sequence contents (verified on seq 0, 101)

```
<seq_id>/
├── RGB/                                # *.jpg   1280×720  ~30 fps  wall-clock names
├── RGB_YOLO/                           # *.txt   YOLO format, class 0 = drone
├── Event/
│   ├── Frames/                         # *.png   1280×720  ~30 fps  microsecond names
│   └── events.raw                      # Prophesee event stream (not currently used)
├── Event_YOLO/                         # *.txt   YOLO format for event frames
├── Removed_frames/                     # *.jpg   frames explicitly excluded from training
├── coordinates.txt                     # "timestamp_sec: x1, y1, x2, y2" bare bbox per drone
├── interpolated_coordinates.txt
└── tracks.txt
```

### Filename conventions — **important sorting gotcha**

| Modality | Pattern | Sortable as |
|---|---|---|
| RGB | `Video_<seq>_HH_MM_SS.uuuuuu.jpg` | Yes — alphabetic sort = time order |
| Event | `Video_<seq>_frame_<microseconds>.png` | **NO** — must sort numerically |

The event filenames embed a microsecond integer that has **variable digit
count** (e.g. `33333`, `999990`, `100032333`). Sorted alphabetically,
`100032333` comes *before* `99999000` because `'1' < '9'` lexicographically —
which means frame 100 seconds into the recording appears earlier than frame
99 seconds. This wrecks any frame pairing done by sort-order index.

**Use `src/data/fred_sync.py`** for correct ordering:

```python
from src.data.fred_sync import sorted_rgb_frames, sorted_event_frames, pair_by_time

rgb_list   = sorted_rgb_frames(seq_dir / "RGB")            # [(Path, seconds_from_start), ...]
event_list = sorted_event_frames(seq_dir / "Event" / "Frames")
paired     = pair_by_time(rgb_list, event_list, fps=30.0)  # [(rgb_path, event_path, t), ...]
```

### Frame count mismatch

RGB ≈ 3 233 frames per sequence; Event ≈ 3 348 frames. Both modalities cover
the same physical event but at slightly different rates, so we resample both
onto a common 30 fps time grid in `pair_by_time(...)`.

### Annotation format (YOLO files)

`RGB_YOLO/*.txt` and `Event_YOLO/*.txt` each contain zero or more lines:

```
<class_id> <cx> <cy> <w> <h>
```

All coordinates are normalised to [0, 1]. `class_id` is always `0` (drone).
An empty file = no drone visible in that frame (valid negative sample).

### Train / val / test split

The dataset ships with a fixed split: sequences `0–15` are train, sequences
`100+` are test. We additionally hold out a val split internally:

| Split | Sequences | Use |
|-------|-----------|-----|
| train | 0, 1, 2, 4, 6, 7, 8, 10, 13, 14, 15 | model training |
| val   | 3, 5, 9, 11, 12 | model selection during training |
| test  | 101, 102 | final held-out evaluation |

This is encoded in `scripts/build_dataset.py`.

### Raw event stream

`Event/events.raw` is the Prophesee event stream (asynchronous events with
`(t, x, y, polarity)` tuples). We **do not currently use it** — decoding
requires the Prophesee Metavision SDK which isn't pip-installable and would
bloat the Docker image. The pre-rendered `Event/Frames/` PNGs are used
throughout instead. Per the project description, working from event frames
is an explicitly allowed choice.

---

## 2. Web app input format

The FastAPI demo at `app/webapp.py` accepts **two synchronised MP4 video
files** uploaded together: one RGB, one Event.

### Required properties

| Property | Requirement |
|----------|------------|
| Container | `.mp4` (any codec — re-encoded to H.264 in place after upload) |
| RGB content | Standard 3-channel colour video |
| Event content | Pre-rendered event frames as a video (drone motion shows as bright pixels on dark background) |
| FPS | Both files must have the **same fps** |
| Frame count | Both files must have the **same frame count** |
| Time axis | Frame *i* in `RGB.mp4` must correspond to frame *i* in `Event.mp4` at the *same absolute moment* in the recording |
| Resolution | Any — internally resized to 640 px wide; aspect ratio preserved |
| Duration | Any |

### Why H.264 re-encoding

Browsers (Chrome, Edge, Firefox) only reliably play H.264 (`avc1`) inside an
MP4 container. OpenCV's default `cv2.VideoWriter_fourcc(*"mp4v")` produces
MPEG-4 Part 2 streams that browsers refuse to play. The web app calls
`ffmpeg -c:v libx264 -pix_fmt yuv420p -movflags +faststart` on every uploaded
input and on the detection output before serving them — see
`src/utils/video_encoder.py`.

### How to build a compliant pair from a FRED sequence

```bash
.venv/Scripts/python.exe scripts/make_paired_videos.py --seq 101 --fps 15 --width 640
```

Writes `docs/demo_inputs/RGB_seq101.mp4` and `docs/demo_inputs/Event_seq101.mp4`.
Both videos have identical frame count, identical fps, and identical time
axis — frame *i* in either is the same physical moment.

These two files are baked into the Docker image and listed as
*"Pre-built demo videos"* on the web UI homepage.

### What if my videos don't match length?

The web app processes only the first `min(N_rgb, N_event)` frames and ignores
the rest. Detection still runs, but synchronisation will drift toward the
end if the two streams weren't time-aligned to begin with.

### Detection output format

The web app returns:
- The two re-encoded input videos (RGB, Event).
- A third **detection output** video — the chosen modality's frames with
  drawn bounding boxes (red = RGB-model boxes, cyan = event-model boxes,
  green = late-fusion boxes; the colour depends on the selected mode).
- A processing summary (frame count, elapsed time, detection counts per
  model, job id for debugging).

All three videos share the same fps and frame count, so the UI's
synchronised playback can keep them aligned.
