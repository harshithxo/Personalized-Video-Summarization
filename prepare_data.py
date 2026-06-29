"""
Data Preparation Script for Query-Based Object Presence Detection

This script:
1. Extracts frames from video at target FPS (aligned with training)
2. Generates recall-biased labels using similarity threshold
3. Saves everything in correct directory structure

Usage:
    python prepare_data.py --video path/to/video.mp4 --query path/to/query.jpg --name video_01
    python prepare_data.py --video video.mp4 --query query.jpg --name video_01 --target-fps 5

Output structure:
    data/
    ├── frames/video_01/frame_000000.jpg, frame_000001.jpg, ...
    ├── queries/video_01.jpg
    └── labels/video_01.npy
"""

import cv2
import torch
import numpy as np
import argparse
import os
import shutil
from torchvision import models, transforms
from PIL import Image
from torch.nn.functional import cosine_similarity

# -------------------------
# CONFIG
# -------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------
# MODEL (Frozen ResNet for label generation)
# -------------------------
def load_model():
    """Load pretrained ResNet50 for feature extraction."""
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    model.eval()
    model.to(DEVICE)
    return model

# -------------------------
# TRANSFORM
# -------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def extract_embedding(model, img):
    """Extract embedding from PIL image."""
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        emb = model(img_tensor)
    return emb.squeeze(0)


def prepare_video_data(
    video_path: str,
    query_path: str,
    video_name: str,
    output_root: str = "data",
    target_fps: int = 5,
    recall_bias: float = 0.7,  # Bias toward recall (lower = more positives)
    min_positive_ratio: float = 0.05,  # At least 5% should be positive
):
    """
    Prepare training data for one video.
    
    Args:
        video_path: Path to source video
        query_path: Path to query image
        video_name: Name for this video (e.g., "video_01")
        output_root: Root output directory
        target_fps: Frame extraction rate (MUST match proj4 config)
        recall_bias: How much to bias threshold toward recall (0-1)
                     0.5 = balanced, 0.7 = favor recall, 0.9 = strongly favor recall
        min_positive_ratio: Minimum fraction of frames that should be positive
    """
    print(f"=" * 60)
    print(f"Preparing data for: {video_name}")
    print(f"=" * 60)
    print(f"Video: {video_path}")
    print(f"Query: {query_path}")
    print(f"Target FPS: {target_fps}")
    print(f"Device: {DEVICE}")
    print()
    
    # Create output directories
    frames_dir = os.path.join(output_root, "frames", video_name)
    queries_dir = os.path.join(output_root, "queries")
    labels_dir = os.path.join(output_root, "labels")
    
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(queries_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)
    
    # Load model
    print("Loading model...")
    model = load_model()
    
    # Load and save query image
    print("Processing query image...")
    query_img = Image.open(query_path).convert("RGB")
    query_emb = extract_embedding(model, query_img)
    
    query_output_path = os.path.join(queries_dir, f"{video_name}.jpg")
    query_img.save(query_output_path, quality=95)
    print(f"  Saved query to: {query_output_path}")
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, int(round(original_fps / target_fps)))
    
    print(f"\nVideo info:")
    print(f"  Original FPS: {original_fps:.2f}")
    print(f"  Total frames: {total_frames}")
    print(f"  Frame interval: {frame_interval} (every {frame_interval}th frame)")
    print(f"  Expected extracted frames: ~{total_frames // frame_interval}")
    print()
    
    # Extract frames and compute similarities
    print("Extracting frames and computing similarities...")
    similarities = []
    frame_idx = 0
    saved_idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_idx % frame_interval == 0:
            # Save frame
            frame_path = os.path.join(frames_dir, f"frame_{saved_idx:06d}.jpg")
            cv2.imwrite(frame_path, frame)
            
            # Compute similarity
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(frame_rgb)
            frame_emb = extract_embedding(model, frame_pil)
            
            sim = cosine_similarity(query_emb, frame_emb, dim=0).item()
            similarities.append(sim)
            
            saved_idx += 1
            
            if saved_idx % 100 == 0:
                print(f"  Processed {saved_idx} frames...")
        
        frame_idx += 1
    
    cap.release()
    
    similarities = np.array(similarities)
    print(f"\nExtracted {saved_idx} frames")
    print(f"Similarity stats: min={similarities.min():.3f}, max={similarities.max():.3f}, mean={similarities.mean():.3f}")
    
    # -------------------------
    # RECALL-BIASED THRESHOLDING
    # -------------------------
    # Instead of K-Means (which balances FP/FN), we use a threshold
    # that is biased toward recall (lower threshold = more positives = fewer FN)
    
    print(f"\nComputing recall-biased threshold (bias={recall_bias})...")
    
    # Method: Use percentile-based threshold with recall bias
    # Higher recall_bias → lower threshold → more frames labeled positive
    
    sim_sorted = np.sort(similarities)
    
    # Find natural gap in similarities (if exists)
    diffs = np.diff(sim_sorted)
    gap_idx = np.argmax(diffs)
    gap_threshold = (sim_sorted[gap_idx] + sim_sorted[gap_idx + 1]) / 2
    
    # Compute percentile-based threshold
    # recall_bias=0.7 means: threshold at 30th percentile (70% will be positive)
    percentile_threshold = np.percentile(similarities, (1 - recall_bias) * 100)
    
    # Use the LOWER of gap threshold and percentile threshold
    # This ensures we don't miss objects (biased toward recall)
    threshold = min(gap_threshold, percentile_threshold)
    
    # Ensure minimum positive ratio
    min_threshold = np.percentile(similarities, (1 - min_positive_ratio) * 100)
    if (similarities >= threshold).mean() < min_positive_ratio:
        threshold = min_threshold
        print(f"  Adjusted threshold to ensure minimum positive ratio")
    
    print(f"  Gap threshold: {gap_threshold:.3f}")
    print(f"  Percentile threshold: {percentile_threshold:.3f}")
    print(f"  Final threshold: {threshold:.3f}")
    
    # Generate labels
    labels = (similarities >= threshold).astype(np.uint8)
    
    positive_count = labels.sum()
    positive_ratio = positive_count / len(labels)
    
    print(f"\nLabel statistics:")
    print(f"  Positive frames: {positive_count} / {len(labels)} ({positive_ratio*100:.1f}%)")
    print(f"  Negative frames: {len(labels) - positive_count}")
    
    # Save labels
    labels_path = os.path.join(labels_dir, f"{video_name}.npy")
    np.save(labels_path, labels)
    print(f"\nSaved labels to: {labels_path}")
    
    # Save metadata for debugging
    metadata = {
        'video_name': video_name,
        'video_path': video_path,
        'query_path': query_path,
        'original_fps': original_fps,
        'target_fps': target_fps,
        'frame_interval': frame_interval,
        'total_source_frames': total_frames,
        'extracted_frames': saved_idx,
        'threshold': float(threshold),
        'gap_threshold': float(gap_threshold),
        'percentile_threshold': float(percentile_threshold),
        'recall_bias': recall_bias,
        'positive_count': int(positive_count),
        'positive_ratio': float(positive_ratio),
        'similarity_min': float(similarities.min()),
        'similarity_max': float(similarities.max()),
        'similarity_mean': float(similarities.mean()),
    }
    
    import json
    metadata_path = os.path.join(output_root, "labels", f"{video_name}_metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to: {metadata_path}")
    
    # Also save raw similarities for analysis
    sim_path = os.path.join(output_root, "labels", f"{video_name}_similarities.npy")
    np.save(sim_path, similarities)
    
    print(f"\n{'=' * 60}")
    print("DATA PREPARATION COMPLETE")
    print(f"{'=' * 60}")
    print(f"Frames: {frames_dir}/")
    print(f"Query:  {query_output_path}")
    print(f"Labels: {labels_path}")
    print()
    
    return {
        'frames_dir': frames_dir,
        'query_path': query_output_path,
        'labels_path': labels_path,
        'num_frames': saved_idx,
        'positive_count': positive_count,
        'threshold': threshold,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Prepare training data for query-based object detection"
    )
    parser.add_argument('--video', type=str, required=True,
                        help='Path to video file')
    parser.add_argument('--query', type=str, required=True,
                        help='Path to query image')
    parser.add_argument('--name', type=str, required=True,
                        help='Name for this video (e.g., video_01)')
    parser.add_argument('--output', type=str, default='data',
                        help='Output root directory')
    parser.add_argument('--target-fps', type=int, default=5,
                        help='Target FPS for frame extraction (default: 5)')
    parser.add_argument('--recall-bias', type=float, default=0.7,
                        help='Recall bias 0-1 (higher = more recall, default: 0.7)')
    
    args = parser.parse_args()
    
    prepare_video_data(
        video_path=args.video,
        query_path=args.query,
        video_name=args.name,
        output_root=args.output,
        target_fps=args.target_fps,
        recall_bias=args.recall_bias,
    )


if __name__ == "__main__":
    main()
