# Google Colab Setup Guide

## Complete Step-by-Step Instructions

---

## STEP 1: Prepare Files

### On your local machine:
1. Make sure `proj4` folder has this structure:
   ```
   proj4/
   ├── data/
   │   ├── videos/      (qv_1.mp4, qv_2.mp4, ...)
   │   ├── queries/     (qi_1.png, qi_2.png, ...)
   │   └── labels/      (can be empty - we'll generate new ones)
   ├── src/             (all source code)
   ├── configs/
   ├── train.py
   ├── infer.py
   ├── evaluate.py
   └── colab_pipeline.ipynb
   ```

2. Upload entire `proj4` folder to Google Drive
   - Recommended location: `My Drive/proj4`

---

## STEP 2: Open Colab

1. Go to: https://colab.research.google.com
2. Click **File → Upload notebook**
3. Upload `colab_pipeline.ipynb` from your `proj4` folder

---

## STEP 3: Enable GPU

1. Click **Runtime** → **Change runtime type**
2. Select **T4 GPU**
3. Click **Save**

---

## STEP 4: Run the Notebook

Run cells in order:

### Cell 1-2: Setup
- Checks GPU availability
- Mounts Google Drive

### Cell 3-4: Configure Paths
- **IMPORTANT**: Edit `PROJECT_PATH` to match your Drive location
- Example: `/content/drive/MyDrive/proj4`

### Cell 5-6: Install Requirements
- Installs all needed packages

### Cell 7: Check Data
- Verifies your videos and queries are found

---

## STEP 5: Prepare Data (Run Once)

### Cell 8-9: Data Preparation
- Extracts frames at 5 FPS
- Generates recall-biased labels
- This takes ~5-10 minutes for 10 videos

**After this step, you'll have:**
- `data/frames/video_01/`, `video_02/`, etc.
- `data/labels/video_01.npy`, etc.
- `data/queries/video_01.jpg`, etc.

---

## STEP 6: Train Model

### Cell 10-12: Training
- Updates config file
- Runs 2-stage training:
  - Stage 1: ~15 epochs, frozen backbone
  - Stage 2: ~10 epochs, fine-tuning
- Takes ~30-60 minutes on T4 GPU

**After training:**
- `checkpoints/stage1_best.pt`
- `checkpoints/stage2_best.pt`
- `checkpoints/model_final.pt`

---

## STEP 7: Run Inference

### Cell 13-14: Inference
- Select model (usually `model_final.pt`)
- Adjust threshold (0.4 recommended for recall)
- Runs on all videos

**Outputs per video:**
- `frame_presence.npy` - Binary presence vector
- `motion_segments.json` - Segment timestamps
- `frames_with_object.mp4` - Video of positive frames
- `motion_video.mp4` - Video of motion segments

---

## STEP 8: Evaluate & View Results

### Cell 15: Evaluation
- Shows recall, precision, F1 for each video
- Highlights false negatives

### Cell 16-18: View Results
- Display output videos inline
- Plot predictions vs ground truth

---

## STEP 9: Download Results

Results are automatically saved to Google Drive.

Or use the download cell to get zip files.

---

## Troubleshooting

### Session Disconnected During Training
1. **Reconnect** to Colab (click Reconnect button)
2. **Re-mount Drive**: Run Cell 2 (Mount Google Drive)
3. **Set paths**: Run Cells 3-4 (Configure paths)
4. **Check checkpoints**: Run this in a new cell:
   ```python
   import os
   checkpoint_dir = "/content/drive/MyDrive/proj4/checkpoints"
   print("Checkpoints:", os.listdir(checkpoint_dir) if os.path.exists(checkpoint_dir) else "None")
   ```
5. **Resume training**: The training cell auto-detects checkpoints and resumes!

### Prevent Disconnection
**IMPORTANT**: Run the "🛡️ Keep Colab Alive" cell BEFORE training!
This keeps the session active even if your screen turns off.

### "Path not found" error
- Check that `PROJECT_PATH` exactly matches your Drive folder
- Make sure you mounted Drive (Step 4)

### Out of memory
- Reduce batch_size in config (e.g., 2 instead of 4)
- Restart runtime and try again

### Training very slow
- Verify GPU is enabled (Runtime → Change runtime type)
- Check `nvidia-smi` shows GPU

### Low recall
- Lower the threshold (e.g., 0.3 instead of 0.5)
- Increase `recall_bias` in data preparation (e.g., 0.8)

---

## Quick Commands (Alternative to Notebook)

If you prefer terminal commands:

```bash
# Change to project directory
cd /content/drive/MyDrive/proj4

# Install requirements
pip install torch torchvision numpy opencv-python PyYAML tabulate tqdm

# Prepare data (generates labels and frames)
python process_existing_videos.py

# Train
python train.py --config configs/default.yaml

# Inference on one video
python infer.py --video video_01 --model checkpoints/model_final.pt --threshold 0.4

# Evaluate
python evaluate.py --all
```

---

## Expected Results

With 10 training videos, you should achieve:
- **Recall**: 0.85 - 0.95 (primary metric)
- **Precision**: 0.70 - 0.90
- **F1**: 0.75 - 0.90

If recall is below 0.8, try:
1. Lower inference threshold
2. Increase `pos_weight` in training
3. Increase `recall_bias` in label generation
