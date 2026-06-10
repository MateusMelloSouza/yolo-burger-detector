# 🍔 YOLO Burger Detector

Detection of a single **inédita** class — **`burger`** — with **YOLOv8**.
`burger` is **not** one of the 80 standard COCO classes, satisfying the
"novel class" requirement of the project.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MateusMelloSouza/yolo-burger-detector/blob/main/notebook.ipynb)

---

## Team

- Mateus Mello Souza

---

## Dataset

| Property | Value |
|----------|-------|
| Source | [Roboflow Universe — complete-food](https://universe.roboflow.com/food-becxj/complete-food) (workspace `food-becxj`) |
| Type | Object **detection** (real bounding boxes), multi-class food |
| Preparation | Filtered to images containing a hamburger; all other classes dropped; burger boxes remapped to class id `0` |
| Final class | `burger` (1 class) |
| Train / Valid / Test | 182 / 32 / 176 images (≈390 total, 218 test instances) |

The raw dataset is **not** stored in this repo. The notebook downloads it from
Roboflow and builds the single-class `burger-only/` set automatically
(**Section 2**).

---

## Model

| Property | Value |
|----------|-------|
| Architecture | YOLOv8s (pretrained, fine-tuned) |
| Epochs | 100 (early stopping, patience = 20 → stopped ≈ epoch 84) |
| Image size | 640 × 640 |
| Batch size | 8 |
| Learning rate | 0.01 |
| Seed | 42 |
| Hardware | NVIDIA RTX 5060 (local) — reproducible on a Colab T4 GPU |

---

## Results (held-out test set — 176 images)

| Metric | Value |
|--------|-------|
| mAP@0.5 | **0.762** |
| mAP@0.5:0.95 | **0.475** |
| Precision | **0.796** |
| Recall | **0.638** |

### Training curves
![Training Curves](plots/training_curves.png)

### Confusion matrix
![Confusion Matrix](plots/confusion_matrix.png)

### Precision–Recall curve
![PR Curve](plots/PR_curve.png)

### Test-set predictions
![Test Inference](plots/test_inference.png)

---

## Demo — real photo taken by the team

| Original | Predicted |
|----------|-----------|
| ![Original](demo/team_photo.jpg) | ![Predicted](demo/predicted_team_photo.jpg) |

---

## How to run

### Option A — Google Colab (recommended)

1. Click the **Open in Colab** badge above.
2. **Runtime → Change runtime type → GPU (T4)**.
3. Add your free [Roboflow](https://roboflow.com) API key as a Colab **Secret**
   named `ROBOFLOW_API_KEY` (🔑 icon in the sidebar) — or run the dataset cell
   and paste it when prompted.
4. **Runtime → Run all.**

The first cell installs dependencies and clones this repo so the `demo/`,
`data/` and `weights/` assets are available.

### Option B — Local

```bash
pip install -r requirements.txt
# put your key in a .env file:  ROBOFLOW_API_KEY=xxxxxxxx
jupyter notebook notebook.ipynb
```

### Quick inference with the trained weights

```python
from ultralytics import YOLO

model = YOLO("weights/best.pt")
results = model("your_image.jpg", conf=0.25)
results[0].show()
```

### Real-time webcam detection

```bash
python webcam_detect.py --weights weights/best.pt
```

Press `q` to quit, `s` to save a snapshot.

---

## Project structure

```
yolo-burger-detector/
├── notebook.ipynb        # Training + evaluation (Colab-ready)
├── webcam_detect.py      # Real-time webcam detection
├── requirements.txt
├── data/
│   └── data.yaml         # Dataset config (images downloaded by the notebook)
├── demo/                 # Real-world photo + prediction
├── plots/                # Curves, confusion matrix, sample predictions
└── weights/
    └── best.pt           # Trained YOLOv8s weights
```

---

## References

1. Jocher, G. et al. (2023). *Ultralytics YOLOv8.* https://docs.ultralytics.com
2. Redmon, J. et al. (2016). *You Only Look Once: Unified, Real-Time Object Detection.* CVPR.
3. *complete-food* dataset. Roboflow Universe, workspace `food-becxj`.
