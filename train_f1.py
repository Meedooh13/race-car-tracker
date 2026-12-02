"""
Fine-tune YOLOv8 on F1 cars - run this on Google Colab (free GPU).

Why this is needed
------------------
The pretrained COCO model (yolov8n.pt) knows normal road "car"s.
F1 open-wheel cars are a different shape, often blurry and fast,
so COCO misses most of them in a finish-line clip. Fine-tuning on
F1 images fixes that - this is the YOLO part of the project.

Two options (pick ONE):
  A) Use a ready-made fine-tuned F1 model (fastest, no training):
     Hugging Face: budijuarto/f1-team-detector-yolov9s
     - Detects Ferrari / McLaren / Mercedes / Red Bull
     - Reported precision 0.927, AP@0.5 0.94-0.97 per team
     - Download best.pt from that page, put it next to main.py, run:
         python main.py --source finish.mp4 --preset f1-finish --model best.pt --all-classes
     - main.py already shows team names when the model returns them.
     - NOTE: only 4 teams. Cars from other teams may be missed.
       That is a known limitation - say it in the discussion.

  B) Train your own (this script, ~30 min on Colab T4 GPU):
     Dataset: Roboflow Universe "Detection F1 Cars"
     https://universe.roboflow.com/tarik-yilmaz-kanzileri/detection-f1-cars/dataset/12
     3,321 images, classes Ferrari / McLaren / Mercedes / Red Bull, CC BY 4.0.

How to run B on Colab
----------------------
1. Go to colab.research.google.com, new notebook, Runtime > Change
   runtime type > GPU (T4).
2. Upload this file, or paste it into a cell.
3. Get a free Roboflow API key: roboflow.com > Settings > API.
   Paste it below where it says YOUR_ROBOFLOW_API_KEY.
   (Do NOT commit the key to GitHub.)
4. Run it. It downloads the dataset, trains yolov8s for 50 epochs,
   and saves runs/detect/train/weights/best.pt
5. Download best.pt (Files panel, right-click > Download),
   put it next to main.py, and run the command in option A.

If Colab disconnects, lower epochs to 30 - it will still be
much better than COCO on F1 cars.
"""

# --- Colab only: install ultralytics + roboflow (skip if already installed) ---
# !pip install -q ultralytics roboflow

from roboflow import Roboflow

# TODO: paste your own free Roboflow API key here.
ROBOFLOW_API_KEY = "YOUR_ROBOFLOW_API_KEY"

rf = Roboflow(api_key=ROBOFLOW_API_KEY)
project = rf.workspace("tarik-yilmaz-kanzileri").project("detection-f1-cars")
dataset = project.version(12).download("yolov8")
print("Dataset downloaded to:", dataset.location)

# --- Train ---
# yolov8s (small) is a good balance: better than nano on small/blurry
# F1 cars, still fast enough on a laptop CPU for the demo.
from ultralytics import YOLO

model = YOLO("yolov8s.pt")
model.train(
    data=f"{dataset.location}/data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    name="f1-yolov8s",
)
print("Done. Best weights: runs/detect/f1-yolov8s/weights/best.pt")
print("Validate with: yolo detect val data=<dataset>/data.yaml model=runs/detect/f1-yolov8s/weights/best.pt")
