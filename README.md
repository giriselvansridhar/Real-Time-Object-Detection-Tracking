# Real-Time Object Detection & Tracking

A small real-time computer vision demo: it reads your webcam, detects objects in
every frame with a pretrained **YOLOv8** model, and follows each object across
frames with **ByteTrack** so it keeps a stable ID for as long as it is visible.

On top of that baseline it adds two things:

- **Trajectory trails** — the centre of every tracked object is remembered
  frame by frame and drawn as a line trailing behind it, so you can see the
  path an object took, not just where it is right now.
- **CSV logging** — every tracked box is appended to `detections.csv`
  (`timestamp, frame, track_id, class_name, confidence, x1, y1, x2, y2`), so a
  session can be analysed afterwards: how long an object was present, how it
  moved, how many distinct objects appeared.

No training is involved. The model is pretrained on COCO and the weights are
downloaded automatically the first time you run it.

---

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
python main.py
```

The first run also downloads `yolov8n.pt` (~6 MB). A window opens showing the
webcam with boxes, labels, IDs and trails.

- `q` or `Esc` — quit
- `t` — toggle the trails on/off

When it exits, the log is in `detections.csv`.

No webcam handy? Point it at a video file instead:

```bash
python main.py --source clip.mp4
```

---

## How it works

The pipeline has two distinct stages, and the difference between them is the
interesting part.

### 1. Detection (per frame, stateless)

Each frame is passed to YOLOv8, a single-stage detector: one forward pass over
the image produces every bounding box at once, with a class label and a
confidence score for each. `yolov8n` ("nano") is the smallest variant of the
family, which is what makes real-time CPU inference on a laptop feasible.

Detection has **no memory**. Run it on two consecutive frames of the same scene
and you get two independent lists of boxes. Nothing in the output says that box
#2 in this frame is the same car as box #5 in the last one.

### 2. Tracking (across frames, stateful)

That association is what ByteTrack adds. For every frame:

1. **Predict.** Each existing track carries a Kalman filter modelling its box's
   position and velocity. It predicts where that object *should* be in this
   frame based on how it has been moving.
2. **Match.** The new detections are matched against those predictions using
   IoU (how much the boxes overlap) as a similarity score, solved as a
   linear-assignment problem so the overall matching is optimal rather than
   greedy.
3. **Match again — the ByteTrack trick.** Most trackers throw away
   low-confidence detections. ByteTrack keeps them for a *second* matching pass
   against the tracks that went unmatched in the first pass. An object that is
   partially occluded or motion-blurred usually still produces a weak detection,
   and this second pass recovers it instead of ending the track. That is
   essentially ByteTrack's whole contribution, and it is why it holds IDs
   through brief occlusions.
4. **Birth and death.** Detections that matched nothing become new tracks with
   new IDs. Tracks that matched nothing are kept alive for a few frames (in case
   the object reappears) and then retired.

In this project both stages happen in one call:

```python
results = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=0.4)
```

`persist=True` is the load-bearing argument: it tells Ultralytics that this
frame continues the previous one, so the tracker's state — the Kalman filters
and the ID counter — survives between calls. Without it, every call builds a
fresh tracker and every object gets a brand new ID on every frame.

### 3. The extra layer this project adds

- `trails` is a `dict` of track ID → `deque(maxlen=64)` of centre points. A
  bounded deque drops its oldest point automatically, so each trail stays
  fixed-length for free. IDs not seen for 30 frames are dropped from the dict so
  memory does not grow over a long run.
- Each ID gets a deterministic colour derived from the ID itself (mapped onto
  the HSV hue circle), so an object's colour is stable for its whole life
  instead of flickering frame to frame.
- The CSV writer flushes every 30 frames, so the file is readable by another
  program while the script is still running.

---

## Options

| Flag | Default | What it does |
| --- | --- | --- |
| `--source` | `0` | Webcam device index, or a path to a video file |
| `--model` | `yolov8n.pt` | Any YOLOv8 weights; `yolov8s.pt` is more accurate, slower |
| `--conf` | `0.4` | Minimum detection confidence to report |
| `--csv` | `detections.csv` | Where to write the log |
| `--trail` | `64` | Number of past centre points kept per track |
| `--no-display` | off | Run headless (batch-process a video into a CSV) |
| `--max-frames` | `0` | Stop after N frames; `0` means no limit |

---

## Tech stack

| Piece | Used for |
| --- | --- |
| [Ultralytics](https://docs.ultralytics.com/) YOLOv8 (`yolov8n.pt`) | Object detection, pretrained on COCO (80 classes) |
| ByteTrack (bundled with Ultralytics) | Multi-object tracking, persistent IDs |
| OpenCV | Webcam capture, drawing, the display window |
| NumPy | Array handling for boxes and colours |
| PyTorch | Inference backend, pulled in by Ultralytics |

## Project structure

```
.
├── main.py           # the whole application
├── requirements.txt
├── README.md
└── .gitignore
```

## Known limitations

- **ID switches.** If an object is occluded for longer than the tracker's
  buffer, or two similar objects cross, IDs can swap. ByteTrack matches on
  motion and overlap only — it has no appearance model.
- **Speed.** `yolov8n` on CPU typically runs at a few frames per second up to
  ~15 FPS depending on the machine and frame size. A CUDA GPU is used
  automatically if PyTorch finds one.
- **Fixed vocabulary.** COCO's 80 classes only (person, car, dog, bottle, …).
  Anything outside that list is simply not detected.
- The CSV is overwritten on each run; rename or move it if you want to keep one.

## Troubleshooting

**`OSError: [WinError 126] ... Error loading "c10.dll" or one of its dependencies`**
(often printed alongside *"Microsoft Visual C++ Redistributable is not installed"*)

PyTorch needs the Microsoft Visual C++ runtime (`vcruntime140.dll`, `msvcp140.dll`),
which is not part of a stock Windows install. Two fixes:

1. **Proper fix** — install the official redistributable once, machine-wide:
   <https://aka.ms/vs/17/release/vc_redist.x64.exe>
2. **No-admin fix** — ship the DLLs inside the virtual environment:
   ```bash
   pip install msvc-runtime
   ```
   This drops them next to `.venv\Scripts\python.exe`. It only works when the
   venv is **activated** (`.venv\Scripts\activate`), because activation puts
   that directory on `PATH` where Windows will find them. Calling
   `.venv\Scripts\python.exe main.py` by full path without activating will
   still fail.

**The webcam window never opens / "Could not open video source '0'"**
Another application is holding the camera, or the device index is wrong. Close
Teams/Zoom/the Camera app, or try `--source 1`.
