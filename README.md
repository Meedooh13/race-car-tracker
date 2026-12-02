# Race Car Tracking & Lap Timer

YOLOv8 + ByteTrack. One fixed camera replaces transponders: detect cars,
keep their IDs across frames, count laps when they cross a virtual
finish line, and show a live timing tower.

Computer Vision course project — discussion 12–14 December 2026.

## Files

| File | What it is |
|---|---|
| `main.py` | Full pipeline: YOLO detection + ByteTrack + lap timing + video overlay + CSV export |
| `lap_timer.py` | Lap logic only (no YOLO/OpenCV). Pure Python, fully testable |
| `test_lap_timer.py` | 5 tests for the lap logic — run without any video or model |
| `make_synthetic_video.py` | Makes a test video with moving cars, so you can check the overlay without a real race clip |
| `requirements.txt` | `ultralytics`, `opencv-python`, `numpy` |

## Setup (Windows / Mac / Linux — same commands)

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac / Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

First run downloads `yolov8n.pt` automatically (~6 MB). That is the
pretrained model — it already knows COCO class `car` (class 2), so
you get a working demo with **zero training**.

## Run it

```bash
# 1. Any race video (F1 clip, phone video of toy/RC cars, webcam)
python main.py --source race.mp4

# 2. Webcam
python main.py --source 0

# 3. Save the annotated video + results
python main.py --source race.mp4 --output out.mp4 --save-csv results.csv

# 4. No preview window (headless / server)
python main.py --source race.mp4 --output out.mp4 --no-show

# 5. Your fine-tuned F1 model (teams as classes)
python main.py --source race.mp4 --model best.pt --all-classes

# 6. Speed in km/h — ONLY on your own calibrated track
#    Measure a known distance: e.g. 2 metres = 400 px -> 200 px/m
python main.py --source toy_race.mp4 --pixels-per-meter 200
```

Press **Q** in the preview window to stop. Results print at the end
and go to CSV if you asked for one.

## How lap counting works

1. Draw a virtual finish line — default: horizontal line at the
   middle of the frame (`--line-frac 0.5`). Use `--orientation vertical`
   if cars cross left-to-right instead of top-to-bottom.
2. For each tracked car, remember which side of the line its centre
   was on last frame.
3. A lap counts **only** on a forward crossing (top → bottom,
   or left → right). Crossing backwards does not count.
4. After a crossing, crossings are ignored for `--cooldown` seconds
   (default 4s) — this stops box jitter making phantom laps.
5. First crossing starts the clock. Every later forward crossing
   finishes a lap: `lap_time = now - lap_start`.

See `lap_timer.py` for the exact code, and `test_lap_timer.py`
for the 5 cases that prove it.

## Demo that will not fail in the discussion

Do it in this order:

1. **Primary — recorded clip, processed live.** A continuous,
   fixed-camera shot (no cuts). Run `main.py` on it in front of
   them. This is the real system.
2. **Wow factor — toy / RC cars overhead.** Phone on a tripod
   looking straight down at a table track. Same code, same line.
3. **Insurance — backup video.** Record a perfect run once,
   save `out.mp4`, and keep it on a USB. If the live run glitches,
   play the backup. Everything is local — no Wi-Fi needed.

## Speed — read this before the discussion

Do **not** claim km/h from broadcast F1 footage. The camera moves,
zooms, and cuts, so pixels do not map to metres.

Only show km/h when you calibrated your own track with
`--pixels-per-meter`. Without it the tower shows laps and times
only, which is honest and correct.

## YOLO on F1 cars — read this, it matters for the discussion

The pretrained COCO model (`yolov8n.pt`) knows normal road "car"s.
F1 open-wheel cars are a different shape, often blurry and fast,
so COCO misses most of them in a finish-line clip. That is not a
bug in `main.py` — it is a model / data mismatch, and the fix is
fine-tuning. This is the YOLO part of the project, and the course
requires YOLO / MediaPipe / SIFT — so the demo must use YOLO,
not motion detection alone.

**Option A — ready-made fine-tuned F1 model (fastest, no training):**

- Hugging Face: `budijuarto/f1-team-detector-yolov9s`
  https://huggingface.co/budijuarto/f1-team-detector-yolov9s
- Detects Ferrari / McLaren / Mercedes / Red Bull.
  Reported precision 0.927, AP@0.5 0.94–0.97 per team, trained on
  the Roboflow F1 dataset, 50 epochs.
- Download `best.pt` from that page, put it next to `main.py`, run:
  ```bash
  python main.py --source finish.mp4 --preset f1-finish --model best.pt --all-classes --conf 0.25 --output out.mp4 --save-csv results.csv
  ```
  Team names will show in the tower automatically.
- Limitation: only 4 teams. Cars from other teams may be missed —
  say that in the discussion.

**Option B — train your own (see `train_f1.py`, ~30 min on Colab T4 GPU):**

- Roboflow Universe — "Detection F1 Cars": 3,321 images, classes
  Ferrari / McLaren / Mercedes / Red Bull, YOLOv8 download available.
  https://universe.roboflow.com/tarik-yilmaz-kanzileri/detection-f1-cars/dataset/12
- Roboflow Universe — "F1": 1,934 images, class `Car`.
  https://universe.roboflow.com/pooriya-sanaie/f1-q5ove/dataset/1
- Run `train_f1.py` on Google Colab (free GPU), download
  `runs/detect/f1-yolov8s/weights/best.pt`, then run the same
  command as Option A with your own `best.pt`.

**Motion detector (`--detector motion`) is a fallback only.**
It boxes any moving car with background subtraction, no YOLO,
and it works on this fixed-camera clip — but it does not satisfy
the course requirement on its own. Use it to prove the lap /
leaderboard logic works, then demo with YOLO + `best.pt`.
Keep `yolov8n.pt` as fallback — if the fine-tuned model is worse,
demo with the pretrained one.

## Troubleshooting

| Problem | Fix |
|---|---|
| No cars detected | Lower `--conf` to 0.3, check cars are large/clear in frame, try `--model yolov8s.pt` |
| IDs keep swapping | Car was occluded / left frame. That is expected — mention it as a limitation, with ByteTrack re-ID as future work |
| Laps counted twice | Increase `--cooldown` to 6–8s, or move the line away from a corner where cars slow down |
| Video is too slow | Use `yolov8n.pt` (nano, fastest), add `--no-show`, or process at lower resolution |
| `Could not open source` | Check the path, use quotes if it has spaces, use `0` for webcam |
| Lap line in the wrong place | Change `--line-frac` (0.0 = top/left, 1.0 = bottom/right) or `--orientation vertical` |

## Team split (suggestion)

- **Member 1:** YOLO + tracking (`main.py` detection loop)
- **Member 2:** Lap logic + leaderboard (`lap_timer.py`, tests)
- **Member 3:** Demo video + presentation + discussion Q&A prep
