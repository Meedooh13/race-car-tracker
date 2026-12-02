"""
Race Car Tracking & Lap Timer
=============================
YOLOv8 + ByteTrack, one fixed camera.

What it does:
  1. YOLO detects cars in every frame.
  2. ByteTrack gives each car a persistent ID (so Car 3 stays Car 3).
  3. A virtual finish line counts a lap when a car crosses it
     in the race direction (see lap_timer.py).
  4. A live timing tower is drawn on the video:
     position | car | laps | last lap | best lap | gap

Run it:
  pip install -r requirements.txt
  python main.py --source race.mp4
  python main.py --source 0                    # webcam
  python main.py --source race.mp4 --output out.mp4 --save-csv results.csv

Notes for the discussion:
  * Start with the pretrained model (yolov8n.pt). It already knows
    the COCO class "car" (class 2), so you get a working demo on
    Day 1 with zero training.
  * If you fine-tune on the Roboflow F1 dataset, pass your own
    --model best.pt. Its class names are the team names
    (Ferrari / Mercedes / Red Bull / McLaren) and they will show
    up in the tower automatically.
  * Speed in km/h is ONLY shown when you pass --pixels-per-meter
    (measure a known distance on your own toy track, in pixels
    and in metres). Never claim km/h from uncalibrated broadcast
    footage - the camera is moving and the scale is unknown.
"""

from __future__ import annotations

import argparse
import collections
import csv
import sys
import time

import cv2
import numpy as np

from lap_timer import LapTimer

def _close_windows():
    """cv2.destroyAllWindows() crashes on headless OpenCV builds - ignore it."""
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass

# YOLO is imported lazily, only for --detector yolo. Motion mode needs
# only OpenCV, so it runs with no Torch / ultralytics install at all.


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def draw_leaderboard(frame, board, labels, speeds, race_mode=False):
    """Draw the timing tower in the top-left corner.
    Race mode: only finished cars are listed, as 'P1  Car1  Finished 2.34s'.
    No Laps / Last / Best columns in race mode."""
    h, w = frame.shape[:2]
    # Semi-transparent dark panel
    panel_w = 430
    panel_h = 34 + 28 * max(1, len(board))
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cv2.putText(frame, "RACE  |  LAP TIMER", (22, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    y = 66
    if not board:
        msg = "Waiting for first finish..." if race_mode else "No cars detected yet"
        cv2.putText(frame, msg, (22, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    for row in board:
        tid = row["track_id"]
        name = labels.get(tid, f"Car{tid}")
        last = f"{row['last_lap']:.2f}s" if row["last_lap"] is not None else "--"
        best = f"{row['best_lap']:.2f}s" if row["best_lap"] is not None else "--"
        speed = speeds.get(tid)
        speed_txt = f"{speed:.0f} km/h" if speed is not None else ""
        gap = ""
        if row["position"] > 1 and row["gap"] is not None:
            gap = f" +{row['gap']:.1f}s" if row["gap"] < 1000 else f" +{int(row['gap'] // 1000)} lap(s)"
        # Race mode: crossing order IS the result, show finish time.
        if row.get("finish_position") is not None:
            text = f"P{row['position']}  {name:<14} Finished {row['finish_time']:.2f}s{gap}  {speed_txt}"
        else:
            text = f"P{row['position']}  {name:<14} Laps:{row['laps']}  Last:{last}  Best:{best}{gap}  {speed_txt}"
        colour = (0, 255, 0) if row["position"] == 1 else (255, 255, 255)
        cv2.putText(frame, text, (22, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
        y += 28
    return frame


def detect_motion_boxes(frame, bg, kernel, min_area=800):
    """Background-subtraction detection for a fixed camera.
    Returns [(x1, y1, x2, y2), ...] for every moving blob.
    Works on ANY car - F1 open-wheel, toy, RC - even when YOLO
    does not recognise it as a COCO 'car'. Only works if the
    camera does not move."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    mask = bg.apply(gray)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w < 40 or h < 25:
            continue
        boxes.append((x, y, x + w, y + h))
    # Keep the biggest boxes first, drop ones mostly overlapping a kept box.
    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    kept = []
    for b in boxes:
        overlap = False
        for k in kept:
            ix = max(0, min(b[2], k[2]) - max(b[0], k[0]))
            iy = max(0, min(b[3], k[3]) - max(b[1], k[1]))
            if ix * iy > 0.5 * (b[2] - b[0]) * (b[3] - b[1]):
                overlap = True
                break
        if not overlap:
            kept.append(b)
    return kept


def draw_finish_line(frame, orientation, line_pos, line_points=None):
    h, w = frame.shape[:2]
    # Diagonal line: line_points = (x1, y1, x2, y2) in pixels, e.g. the
    # real checkered line in an F1 finish-line clip.
    if orientation == "diagonal" and line_points:
        x1, y1, x2, y2 = [int(v) for v in line_points]
        cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 8)
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 4)
        mx, my = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.putText(frame, "FINISH", (mx - 60, my - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        return frame
    # White outline underneath so the green line is visible even on grass.
    if orientation == "horizontal":
        cv2.line(frame, (0, int(line_pos)), (w, int(line_pos)), (255, 255, 255), 8)
        cv2.line(frame, (0, int(line_pos)), (w, int(line_pos)), (0, 255, 0), 4)
        cv2.putText(frame, "FINISH", (12, int(line_pos) - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    else:
        cv2.line(frame, (int(line_pos), 0), (int(line_pos), h), (255, 255, 255), 8)
        cv2.line(frame, (int(line_pos), 0), (int(line_pos), h), (0, 255, 0), 4)
        cv2.putText(frame, "FINISH", (int(line_pos) + 12, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return frame


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Race Car Tracking & Lap Timer (YOLOv8 + ByteTrack)")
    p.add_argument("--source", required=True,
                   help="Video file, 0 for webcam, or stream URL. Example: race.mp4")
    p.add_argument("--model", default="yolov8n.pt",
                   help="YOLO weights. Default yolov8n.pt (pretrained, COCO car). Use best.pt for your fine-tuned F1 model.")
    p.add_argument("--conf", type=float, default=0.3, help="Detection confidence threshold (default 0.3 - lower finds fast/blurry cars, higher avoids false boxes)")
    p.add_argument("--classes", type=int, nargs="*", default=[2],
                   help="COCO class IDs to keep. 2 = car. Omit with --all-classes. For a fine-tuned F1 model use --all-classes.")
    p.add_argument("--all-classes", action="store_true", help="Detect all classes in the model (for fine-tuned F1 models).")
    p.add_argument("--line-frac", type=float, default=0.5,
                   help="Finish line position as a fraction of frame height (horizontal) or width (vertical). Default 0.5 = middle.")
    p.add_argument("--orientation", choices=["horizontal", "vertical", "diagonal"], default="horizontal",
                   help="Finish line orientation. Default horizontal (cars cross top -> bottom). Use diagonal for a slanted real finish line.")
    p.add_argument("--line-points", type=float, nargs=4, default=None, metavar=("X1", "Y1", "X2", "Y2"),
                   help="Diagonal finish line endpoints as fractions of frame size, e.g. 0.05 0.82 1.0 0.35")
    p.add_argument("--race-mode", action="store_true",
                   help="First crossing counts as a FINISH (P1, P2... in crossing order) instead of starting a lap clock. Use for a clip where each car crosses only once.")
    p.add_argument("--preset", choices=["f1-finish"], default=None,
                   help="Preset for the F1 finish-line clip: diagonal line matching its checkered line + race mode.")
    p.add_argument("--detector", choices=["yolo", "motion"], default="yolo",
                   help="Detector: yolo (YOLOv8 + ByteTrack, needs ultralytics) or motion (background subtraction, OpenCV only, fixed camera only). Use motion when YOLO misses F1 / toy cars - it boxes ANY moving car.")
    p.add_argument("--min-area", type=int, default=800,
                   help="Motion detector only: smallest moving blob area in pixels (default 800). Lower it if far cars are missed, raise it if noise is boxed.")
    p.add_argument("--cooldown", type=float, default=4.0,
                   help="Seconds to ignore re-crossings after a lap (debounce). Default 4.0")
    p.add_argument("--output", default=None, help="Save annotated video to this path, e.g. out.mp4")
    p.add_argument("--save-csv", default=None, help="Save final results to this CSV, e.g. results.csv")
    p.add_argument("--no-show", action="store_true", help="Do not open a preview window (use for headless runs).")
    p.add_argument("--pixels-per-meter", type=float, default=None,
                   help="Calibration for speed: pixels per metre on YOUR track. Only set this if you measured it. Without it, no km/h is shown.")
    p.add_argument("--fps", type=float, default=None, help="Override video FPS if the file reports it wrong.")
    p.add_argument("--imgsz", type=int, default=960,
                   help="Inference image size. Default 960 - compromise: 1280 finds small karts but is ~3 fps on CPU, 640 is fast but misses them.")
    return p.parse_args()


def run_motion(args, timer, line_pos, line_points_px, width, height, fps, cap, writer):
    """Motion-detector loop: boxes ANY moving car, no YOLO needed.
    Simple centroid tracker: a box near the last seen centroid keeps
    the same Car number, a box far away gets a new one."""
    from lap_timer import LapTimer  # already imported at top, kept for clarity
    bg = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=25, detectShadows=False)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    labels = {}
    tracks = {}  # track_id -> (cx, cy, last_frame)
    next_id = 1
    frame_no = 0
    start_wall = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1
            timestamp = frame_no / fps
            # Warm-up: MOG2 thinks the whole first frame is moving.
            boxes = []
            if frame_no > 15:
                boxes = detect_motion_boxes(frame, bg, kernel, min_area=args.min_area)
            else:
                # Still feed the background model during warm-up.
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                bg.apply(cv2.GaussianBlur(gray, (5, 5), 0))
            # Assign Car numbers by nearest centroid (within 300 px -
            # close F1 cars move >150 px per frame, so 150 splits one car
            # into two IDs and it "finishes" twice).
            used = set()
            for (x1, y1, x2, y2) in boxes:
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                best_id, best_d = None, 300.0
                for tid, (px, py, _lf) in tracks.items():
                    if tid in used:
                        continue
                    d = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
                    if d < best_d:
                        best_id, best_d = tid, d
                if best_id is None:
                    best_id = next_id
                    next_id += 1
                used.add(best_id)
                tracks[best_id] = (cx, cy, frame_no)
                labels[best_id] = f"Car{best_id}"
                # Crossing: front of car (bottom of box) for diagonal/horizontal.
                if args.orientation == "diagonal":
                    centre = (float(cx), float(y2))
                elif args.orientation == "horizontal":
                    centre = float(y2)
                else:
                    centre = float(cx)
                res = timer.update(best_id, centre, float(timestamp))
                if res and "finish_position" in res:
                    print(f"[FINISH] P{res['finish_position']} Car{best_id} crossed at {res['finish_time']:.2f}s")
                elif res:
                    print(f"[LAP] Car{best_id} finished lap {res['lap']} in {res['lap_time']:.2f}s")
                car = timer.get_car(best_id)
                pos_txt = f"  P{car.finish_position}" if (car and car.finish_position) else ""
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
                label_y = int(y1) - 8 if int(y1) > 30 else int(y1) + 22
                cv2.putText(frame, f"Car{best_id}{pos_txt}", (int(x1), label_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            # Drop tracks not seen for 15 frames.
            tracks = {k: v for k, v in tracks.items() if frame_no - v[2] <= 15}
            frame = draw_finish_line(frame, args.orientation, line_pos, line_points_px)
            frame = draw_leaderboard(frame, timer.leaderboard(), labels, {}, race_mode=args.race_mode)
            if writer is not None:
                writer.write(frame)
            if not args.no_show:
                display_frame = frame
                if frame.shape[1] > 1280:
                    display_frame = cv2.resize(frame, (1280, int(frame.shape[0] * 1280 / frame.shape[1])))
                cv2.imshow("Race Car Tracking & Lap Timer  (Q to quit)", display_frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    print("[INFO] Stopped by user (Q).")
                    break
    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user (Ctrl+C).")
    print(f"[INFO] Processed {frame_no} frames in {time.time() - start_wall:.1f}s")
    return frame_no, labels


def main():
    args = parse_args()

    # -- source: "0" means webcam 0 --------------------------------------
    source = 0 if str(args.source) == "0" else args.source

    # Preset first - it changes orientation / race mode / classes.
    if args.preset == "f1-finish":
        args.orientation = "diagonal"
        args.line_points = [0.05, 0.82, 1.0, 0.35]
        args.race_mode = True
        args.all_classes = True

    if args.detector == "motion":
        print("[INFO] Motion detector: OpenCV only, no YOLO / Torch needed.")
        print("[INFO] Works on any moving car, fixed camera only.")
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"[ERROR] Could not open source: {args.source}")
            sys.exit(1)
        fps = args.fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
        if fps <= 0:
            fps = 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        print(f"[INFO] Video {width}x{height} @ {fps:.1f} fps")
        line_pos = args.line_frac * (height if args.orientation == "horizontal" else width)
        line_points_px = None
        if args.orientation == "diagonal":
            pts = args.line_points or [0.05, 0.82, 1.0, 0.35]
            line_points_px = (pts[0] * width, pts[1] * height, pts[2] * width, pts[3] * height)
        timer = LapTimer(line_position=line_pos, orientation=args.orientation,
                         cooldown_seconds=args.cooldown,
                         line_points=line_points_px, race_mode=args.race_mode)
        writer = None
        if args.output:
            writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            print(f"[INFO] Saving annotated video to {args.output}")
        try:
            frame_no, labels = run_motion(args, timer, line_pos, line_points_px, width, height, fps, cap, writer)
        finally:
            if writer is not None:
                writer.release()
            cap.release()
            _close_windows()
        print("\n===== FINAL LEADERBOARD =====")
        board = timer.leaderboard()
        if not board:
            print("No cars finished. They were tracked but never crossed the finish line.")
        for row in board:
            name = labels.get(row["track_id"], f"Car{row['track_id']}")
            if row.get("finish_position") is not None:
                print(f"P{row['position']}  {name:<14} Finished at {row['finish_time']:.2f}s")
            else:
                print(f"P{row['position']}  {name:<14} Laps: {row['laps']}")
        if args.save_csv:
            timer.to_csv(args.save_csv)
            print(f"[INFO] Results saved to {args.save_csv}")
        return

    print(f"[INFO] Loading model: {args.model}")
    try:
        from ultralytics import YOLO
        model = YOLO(args.model)
    except Exception as e:
        print(f"[ERROR] Could not load model '{args.model}': {e}")
        print("        Run once with internet so yolov8n.pt can download, or pass --model best.pt")
        sys.exit(1)

    class_names = getattr(model, "names", {}) or {}
    print(f"[INFO] Model classes: {class_names}")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open source: {args.source}")
        sys.exit(1)

    fps = args.fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    print(f"[INFO] Video {width}x{height} @ {fps:.1f} fps")

    # Preset was already applied at the top of main().
    # Finish line in pixels
    line_pos = args.line_frac * (height if args.orientation == "horizontal" else width)
    line_points_px = None
    if args.orientation == "diagonal":
        pts = args.line_points or [0.05, 0.82, 1.0, 0.35]
        line_points_px = (pts[0] * width, pts[1] * height, pts[2] * width, pts[3] * height)
    timer = LapTimer(line_position=line_pos, orientation=args.orientation,
                     cooldown_seconds=args.cooldown,
                     line_points=line_points_px, race_mode=args.race_mode)
    if args.race_mode:
        print("[INFO] Race mode: first crossing = FINISH, leaderboard is crossing order (P1, P2...)")

    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
        print(f"[INFO] Saving annotated video to {args.output}")

    # Speed smoothing: track_id -> deque of (timestamp, centre-x, centre-y)
    history = collections.defaultdict(lambda: collections.deque(maxlen=5))
    speeds = {}   # track_id -> km/h (only if calibrated)
    labels = {}   # track_id -> display name, e.g. Car1, Car2...
    car_numbers = {}  # track_id -> sequential car number (1st seen = Car1)

    frame_no = 0
    start_wall = time.time()

    # YOLO track() in stream mode yields one result per frame.
    # We use it instead of cap.read() so detection + tracking stay in sync.
    results = model.track(
        source=source,
        persist=True,
        tracker="bytetrack.yaml",
        conf=args.conf,
        classes=None if args.all_classes else args.classes,
        imgsz=args.imgsz,
        verbose=False,
        stream=True,
    )

    if args.no_show:
        print("[INFO] Running headless (--no-show, no preview window) - press Ctrl+C to stop, output saves to file.")
    else:
        print("[INFO] Running - press Q in the preview window to stop (or Ctrl+C).")
    try:
        for result in results:
            frame = result.orig_img
            if frame is None:
                continue
            frame_no += 1
            timestamp = frame_no / fps
            if frame_no % 300 == 0:
                print(f"[INFO] frame {frame_no}, tracked so far: {len(timer.cars)} car(s)")

            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                ids = boxes.id.cpu().numpy().astype(int)
                xyxy = boxes.xyxy.cpu().numpy()
                cls = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else [0] * len(ids)
                confs = boxes.conf.cpu().numpy() if boxes.conf is not None else [0] * len(ids)

                for track_id, box, c, conf in zip(ids, xyxy, cls, confs):
                    x1, y1, x2, y2 = box
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

                    # Display name: Car1, Car2... in order first seen.
                    # (Track IDs from ByteTrack are arbitrary, so don't use them as names.)
                    # Only a fine-tuned F1 model gets team names; a COCO model
                    # may call an F1 car a truck / motorcycle, so always use CarN
                    # for COCO classes - otherwise the tower would say "truck".
                    if int(track_id) not in car_numbers:
                        car_numbers[int(track_id)] = len(car_numbers) + 1
                    team = class_names.get(int(c), "")
                    if team in ("Ferrari", "McLaren", "Mercedes", "Red Bull"):
                        labels[int(track_id)] = team
                    else:
                        labels[int(track_id)] = f"Car{car_numbers[int(track_id)]}"

                    # Lap timing: use the FRONT of the car, not its centre.
                    # For the F1 finish clip the car moves top-left -> bottom-right,
                    # so the front is the bottom of the box (cx, y2). With the
                    # centre, a car sitting on the line like in your screenshot
                    # still counts as "not crossed yet" - its centre is still above.
                    if args.orientation == "diagonal":
                        centre = (float(cx), float(y2))
                    elif args.orientation == "horizontal":
                        centre = float(y2)
                    else:
                        centre = float(cx)
                    lap = timer.update(int(track_id), centre, float(timestamp))
                    if lap:
                        if "finish_position" in lap:
                            print(f"[FINISH] P{lap['finish_position']} {labels[int(track_id)]} crossed at {lap['finish_time']:.2f}s")
                        else:
                            print(f"[LAP] {labels[int(track_id)]} finished lap {lap['lap']} in {lap['lap_time']:.2f}s")

                    # Speed (only if calibrated)
                    if args.pixels_per_meter:
                        hist = history[int(track_id)]
                        hist.append((timestamp, cx, cy))
                        if len(hist) >= 2:
                            (t0, x0, y0), (t1, x1_, y1_) = hist[0], hist[-1]
                            dt = t1 - t0
                            if dt > 0:
                                px_per_sec = ((x1_ - x0) ** 2 + (y1_ - y0) ** 2) ** 0.5 / dt
                                speeds[int(track_id)] = px_per_sec / args.pixels_per_meter * 3.6

                    # Draw the box + label
                    car = timer.get_car(int(track_id))
                    laps = car.laps if car else 0
                    car_state = timer.get_car(int(track_id))
                    pos_txt = f"  P{car_state.finish_position}" if (car_state and car_state.finish_position) else ""
                    label = f"{labels[int(track_id)]}{pos_txt}  Laps:{laps}  {conf:.2f}"
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
                    cv2.putText(frame, label, (int(x1), int(y1) - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

            # Overlay: finish line + timing tower
            frame = draw_finish_line(frame, args.orientation, line_pos, line_points_px)
            frame = draw_leaderboard(frame, timer.leaderboard(), labels, speeds, race_mode=args.race_mode)

            if writer is not None:
                writer.write(frame)
            if not args.no_show:
                # Shrink the preview to fit the screen - the video itself
                # can be 4K / very wide, which makes the window too big
                # to see whole. The saved --output video stays full size.
                display_frame = frame
                if frame.shape[1] > 1280:
                    new_h = int(frame.shape[0] * 1280 / frame.shape[1])
                    display_frame = cv2.resize(frame, (1280, new_h))
                cv2.imshow("Race Car Tracking & Lap Timer  (Q to quit)", display_frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    print("[INFO] Stopped by user (Q).")
                    break

    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user (Ctrl+C).")
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        _close_windows()

    # -- final results ------------------------------------------------------
    print("\n===== FINAL LEADERBOARD =====")
    board = timer.leaderboard()
    if not board:
        if args.race_mode:
            print("No cars finished. They were tracked but never crossed the finish line - check the line position / direction.")
        else:
            print("No cars were tracked. Check --source, --conf, and that cars are visible.")
    for row in board:
        name = labels.get(row["track_id"], f"Car{row['track_id']}")
        if row.get("finish_position") is not None:
            print(f"P{row['position']}  {name:<14} Finished at {row['finish_time']:.2f}s")
            continue
        last = f"{row['last_lap']:.2f}s" if row["last_lap"] is not None else "--"
        best = f"{row['best_lap']:.2f}s" if row["best_lap"] is not None else "--"
        print(f"P{row['position']}  {name:<14} Laps: {row['laps']}  Last: {last}  Best: {best}")

    if args.save_csv:
        timer.to_csv(args.save_csv)
        print(f"[INFO] Results saved to {args.save_csv}")
    print(f"[INFO] Processed {frame_no} frames in {time.time() - start_wall:.1f}s")


if __name__ == "__main__":
    main()
