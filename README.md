# Query-Based Object Presence Detection in Video

## Problem Definition

Given:
- **One query image** of an object instance
- **One video**

Detect:
- **All frames** where the object appears (frame-level presence vector)
- **All temporal segments** where the object appears (start-end timestamps)

**Hard rule:** Missing an occurrence = failure

---

## Project Structure

```
proj4/
├── data/
│   ├── videos/           # Source videos (video_01.mp4, ...)
│   ├── queries/          # Query images (video_01.jpg, ...)
│   ├── labels/           # Ground truth (video_01.npy, ...)
│   └── frames/           # Extracted frames cache
│
├── src/
│   ├── data/             # Dataset, transforms, frame extraction
│   ├── models/           # Backbone, matcher, temporal, full model
│   ├── training/         # Loss, optimizer, trainer
│   ├── inference/        # Inference pipeline, postprocessing
│   └── utils/            # Config, metrics, visualization
│
├── configs/
│   └── default.yaml      # Training configuration
│
├── checkpoints/          # Saved model weights
├── outputs/              # Inference outputs
│
├── train.py              # Training entry point
├── infer.py              # Inference entry point
├── evaluate.py           # Evaluation entry point
└── requirements.txt
```

---

## Model Architecture

### Phase 3: Core Model
1. **Backbone** (ResNet18, no GAP/FC) → C×H×W feature maps
2. **Shared encoder** for query and frames
3. **Spatial matching**: Query pooled → dot product at each frame location → heatmap
4. **Frame-level presence**: max(heatmap)

### Phase 4: Temporal Refinement
- BiLSTM over frame-level presence scores
- Recovers weak frames, prevents flicker

### Loss Function
- Weighted Binary Cross-Entropy
- Heavy penalty on false negatives (`pos_weight=5.0`)

---

## Outputs (Phase 8)

1. `frame_presence.npy` - Binary presence vector (0/1 per frame)
2. `motion_segments.json` - List of (start, end) frame indices
3. `frames_with_object.mp4` - Video of positive frames
4. `motion_video.mp4` - Video of motion segments

---

## Quick Start

### 1. Setup

```bash
pip install -r requirements.txt
```

### 2. Data Preparation

Organize your data:
```
data/
├── videos/video_01.mp4
├── queries/video_01.jpg
└── labels/video_01.npy
```

Extract frames (optional, done automatically):
```python
from src.data.frame_extractor import extract_frames
extract_frames("data/videos/video_01.mp4", "data/frames/video_01", target_fps=5)
```

### 3. Training (Staged)

```bash
# Full training (Stage 1 + Stage 2)
python train.py --config configs/default.yaml

# Stage 1 only (frozen backbone)
python train.py --stage 1

# Stage 2 only (fine-tune, requires Stage 1 checkpoint)
python train.py --stage 2 --resume checkpoints/stage1_best.pt
```

### 4. Inference

```bash
python infer.py --video video_01 --model checkpoints/model_final.pt
```

### 5. Evaluation

```bash
# Single video
python evaluate.py --video video_01

# Multiple videos
python evaluate.py --video video_01 video_02 video_03

# All videos with predictions
python evaluate.py --all
```

---

## Metrics (Phase 7)

| Metric | Description | Priority |
|--------|-------------|----------|
| **Recall** | % of GT positives detected | **PRIMARY** |
| Precision | % of predictions correct | Secondary |
| F1 | Harmonic mean | Secondary |
| Segment Recall | % of GT segments hit | Secondary |

**Target: Recall ≥ 0.9** (missing occurrences is failure)

---

## Training Stages (Phase 5.1)

| Stage | Backbone | Learning Rate | Purpose |
|-------|----------|---------------|---------|
| 1 | Frozen | 1e-3 | Train matching + temporal |
| 2 | Top layers unfrozen | 1e-4 | Fine-tune end-to-end |

---

## Configuration

Edit `configs/default.yaml`:

```yaml
training:
  stage1:
    epochs: 15
    lr: 1e-3
  stage2:
    epochs: 10
    lr: 1e-4
  pos_weight: 5.0  # FN penalty

data:
  seq_length: 32   # Frames per sequence
  target_fps: 5
```

---

## License

MIT
