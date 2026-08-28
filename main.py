"""
Real-Time Object Detection & Tracking
=====================================

A small webcam demo that answers two different questions every frame:

    1. "What objects are in this image, and where?"   -> YOLOv8   (detection)
    2. "Which of those are the SAME objects I saw     -> ByteTrack (tracking)
        in the previous frame?"

Detection is stateless: YOLO looks at one frame and returns boxes, with no
memory of anything that came before it. Tracking is the layer that adds
identity, giving every object a stable integer ID that follows it across
frames.

On top of that baseline this script adds two things:

    * trajectory trails -- the centre point of each track is remembered and
      drawn as a line trailing behind it, so you can literally see where an
      object has been.
    * CSV logging -- every tracked box is appended to a CSV file
      (timestamp, frame, track id, class, confidence, box) so a run can be
      analysed afterwards instead of only watched live.

Run `python main.py --help` for the options.
"""

import argparse
import csv
import time
from collections import defaultdict, deque
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# 1. Command line interface
# ---------------------------------------------------------------------------
# Every option has a default that "just works", so a bare `python main.py`
# opens the webcam and starts tracking with no arguments at all.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time object detection and tracking with YOLOv8 + ByteTrack.",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam device index (default: 0) or a path to a video file.",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Pretrained YOLOv8 weights. 'n' (nano) is the smallest and fastest; "
             "yolov8s.pt is more accurate but slower on CPU.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="Minimum detection confidence to report (default: 0.4).",
    )
    parser.add_argument(
        "--csv",
        default="detections.csv",
        help="Where to log detections (default: detections.csv).",
    )
    parser.add_argument(
        "--trail",
        type=int,
        default=64,
        help="How many past centre points to keep per track (default: 64). "
             "Larger means longer trails.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without a window. Useful on a headless machine, or for "
             "batch-processing a video file into a CSV.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N frames (0 = run until the source ends or you quit).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# 2. Small helpers
# ---------------------------------------------------------------------------

# How many frames a track may go unseen before we forget its trail. Without
# this the trail dictionary would grow forever on a long run: every ID that
# ever existed would stay in memory.
TRAIL_TTL_FRAMES = 30


def open_source(source: str) -> cv2.VideoCapture:
    """Open a webcam index or a video file, whichever `source` looks like."""
    # A purely numeric string means "device index"; anything else is a path.
    if source.isdigit():
        # CAP_DSHOW selects the DirectShow backend. On Windows it opens the
        # webcam noticeably faster than the default MSMF backend, and we fall
        # back to the default if it does not work.
        cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise SystemExit(
            f"Could not open video source {source!r}. "
            "If this is a webcam, check that no other app is using it."
        )
    return cap


def color_for_id(track_id: int) -> tuple[int, int, int]:
    """Return a stable, distinct BGR colour for a track ID.

    The colour is derived from the ID itself rather than picked at random, so
    an object keeps one colour for its whole life and boxes never flicker
    between frames. Spreading the ID over the HSV hue circle (0-179 in OpenCV)
    at high saturation keeps the colours bright and well separated.
    """
    hue = int(track_id * 47) % 180  # 47 is coprime with 180 -> adjacent IDs look different
    hsv = np.uint8([[[hue, 200, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return int(b), int(g), int(r)


def draw_label(frame, text: str, x: int, y: int, color) -> None:
    """Draw `text` inside a filled strip sitting just above the point (x, y)."""
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    # Measure the text first so the strip is exactly the size it needs to be.
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

    # Clamp to the top edge, otherwise the label is drawn off-screen when the
    # box touches the top of the frame.
    top = max(y - th - baseline - 4, 0)
    cv2.rectangle(frame, (x, top), (x + tw + 6, top + th + baseline + 4), color, -1)
    cv2.putText(
        frame, text, (x + 3, top + th + 2), font, scale, (0, 0, 0), thickness, cv2.LINE_AA
    )


def draw_trail(frame, points: deque, color) -> None:
    """Draw an object's past centre points as a line that thickens over time.

    `points` is ordered oldest -> newest, so tapering the thickness as we walk
    forward makes the most recent motion the most prominent part of the trail.
    """
    if len(points) < 2:
        return
    pts = list(points)
    for i in range(1, len(pts)):
        # 1 px at the tail of the trail, up to 3 px at the head.
        thickness = int(np.ceil((i / len(pts)) * 3))
        cv2.line(frame, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# 3. Main loop
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()

    # Loading the model is the expensive part, so it happens once, outside the
    # loop. The weights file is downloaded automatically on first use (~6 MB
    # for yolov8n) and cached next to the script afterwards.
    print(f"[init] loading {args.model} ...")
    model = YOLO(args.model)

    cap = open_source(args.source)
    print(f"[init] source {args.source!r} opened. Press 'q' to quit, 't' to toggle trails.")

    # --- state carried across frames ---------------------------------------
    # trails: track id -> the last N centre points of that object.
    # A deque with maxlen drops its oldest item automatically once it is full,
    # so the history stays fixed-size with no manual trimming.
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=args.trail))
    last_seen: dict[int, int] = {}   # track id -> frame index, used to expire trails
    show_trails = True
    frame_idx = 0
    fps = 0.0                        # smoothed frames per second, for the HUD

    # newline="" is the documented way to open a file for the csv module; it
    # stops Windows from turning every row ending into a blank line.
    csv_file = open(args.csv, "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    writer.writerow(
        ["timestamp", "frame", "track_id", "class_name", "confidence", "x1", "y1", "x2", "y2"]
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break  # webcam unplugged, or the end of a video file
            frame_idx += 1
            t_start = time.perf_counter()

            # ---------------------------------------------------------------
            # DETECT + TRACK, in one call.
            #
            # .track() runs the detector on this frame and then hands the boxes
            # to the tracker, which associates them with the tracks it already
            # knows about and returns the same boxes plus an ID column.
            #
            # persist=True is the flag that makes this a *tracker* rather than
            # a detector called in a loop: it tells ultralytics that this frame
            # continues the previous one, so the tracker's state (its Kalman
            # filters and its ID counter) survives between calls. Drop it and
            # every frame starts a brand new tracker, so every object is given
            # a fresh ID each frame and nothing is ever "the same object".
            #
            # tracker="bytetrack.yaml" selects ByteTrack and its default
            # thresholds; verbose=False silences the per-frame line ultralytics
            # prints by default, which would otherwise flood the terminal.
            # ---------------------------------------------------------------
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=args.conf,
                verbose=False,
            )

            boxes = results[0].boxes
            timestamp = datetime.now().isoformat(timespec="milliseconds")
            active = 0

            # boxes.id is None when the tracker has no confirmed tracks -- an
            # empty scene, or the very first frames. Guarding here is what
            # keeps the script from crashing when you point it at a blank wall.
            if boxes is not None and boxes.id is not None:
                # .cpu() moves the tensors off the GPU if one was used;
                # .numpy() turns them into plain arrays we can iterate over.
                xyxy = boxes.xyxy.cpu().numpy()           # box corners, in pixels
                ids = boxes.id.cpu().numpy().astype(int)  # persistent track IDs
                classes = boxes.cls.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy()
                active = len(ids)

                for (x1, y1, x2, y2), track_id, cls_idx, conf in zip(xyxy, ids, classes, confs):
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    # model.names maps COCO class indices -> readable names.
                    name = model.names[int(cls_idx)]
                    color = color_for_id(track_id)

                    # --- original feature A: remember where this object has been
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    trails[track_id].append((cx, cy))
                    last_seen[track_id] = frame_idx

                    # --- original feature B: log the detection ---------------
                    writer.writerow(
                        [timestamp, frame_idx, int(track_id), name, f"{conf:.3f}",
                         x1, y1, x2, y2]
                    )

                    # --- draw ------------------------------------------------
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    draw_label(frame, f"{name} {conf:.2f} ID:{track_id}", x1, y1, color)
                    if show_trails:
                        draw_trail(frame, trails[track_id], color)

            # Forget objects that have been gone for a while, so `trails` does
            # not grow without bound during a long session.
            stale_ids = [i for i, seen in last_seen.items()
                         if frame_idx - seen > TRAIL_TTL_FRAMES]
            for stale in stale_ids:
                trails.pop(stale, None)
                last_seen.pop(stale, None)

            # An exponential moving average smooths the FPS readout; the raw
            # per-frame value jitters far too much to read.
            inst_fps = 1.0 / max(time.perf_counter() - t_start, 1e-6)
            fps = inst_fps if frame_idx == 1 else (0.9 * fps + 0.1 * inst_fps)

            # Flush every 30 frames (~1 second) so the CSV can be read by
            # another program while this one is still running, without paying
            # for a disk write on every single frame.
            if frame_idx % 30 == 0:
                csv_file.flush()

            if not args.no_display:
                cv2.putText(
                    frame,
                    f"FPS: {fps:4.1f} | tracks: {active} | frame: {frame_idx}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA,
                )
                cv2.imshow("Real-Time Object Detection & Tracking", frame)

                # waitKey is what actually lets the OS paint the window -- with
                # no waitKey call, nothing is ever drawn. The 1 ms wait also
                # gives us the keyboard input.
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):   # q or Esc
                    break
                if key == ord("t"):
                    show_trails = not show_trails

            if args.max_frames and frame_idx >= args.max_frames:
                break

    except KeyboardInterrupt:
        print("\n[exit] interrupted by user")
    finally:
        # finally: so the camera is released and the CSV closed properly even
        # on Ctrl-C or an unexpected error. A webcam that is never released
        # stays locked and other applications cannot open it.
        cap.release()
        csv_file.close()
        cv2.destroyAllWindows()
        print(f"[exit] {frame_idx} frames processed, log written to {args.csv}")


if __name__ == "__main__":
    main()
