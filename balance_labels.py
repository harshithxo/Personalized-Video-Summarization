"""
Balance labels to 50/50 positive/negative ratio.

WARNING: This will DISCARD some positive frames to achieve balance.
Only use if training keeps failing with imbalanced data.

Usage:
    python balance_labels.py
    python balance_labels.py --target-ratio 0.5
"""

import os
import numpy as np
import json
from pathlib import Path


def balance_labels(labels_dir="data/labels", target_ratio=0.5):
    """
    Adjust labels to achieve target positive ratio.
    
    Args:
        labels_dir: Directory with .npy label files
        target_ratio: Target ratio of positive frames (0.5 = balanced)
    """
    
    label_files = [f for f in os.listdir(labels_dir) if f.endswith('.npy') and not f.endswith('_original.npy')]
    
    print(f"Found {len(label_files)} label files")
    print(f"Target positive ratio: {target_ratio:.1%}")
    print("="*60)
    
    for label_file in sorted(label_files):
        label_path = os.path.join(labels_dir, label_file)
        labels = np.load(label_path)
        
        video_name = label_file.replace('.npy', '')
        
        # Current stats
        num_frames = len(labels)
        num_pos = labels.sum()
        current_ratio = num_pos / num_frames
        
        print(f"\n{video_name}:")
        print(f"  Current: {num_pos}/{num_frames} positive ({current_ratio:.1%})")
        
        if current_ratio <= target_ratio:
            print(f"  Already at or below target ratio, skipping")
            continue
        
        # Backup original
        backup_path = os.path.join(labels_dir, f"{video_name}_original.npy")
        if not os.path.exists(backup_path):
            np.save(backup_path, labels)
            print(f"  Backed up original to: {video_name}_original.npy")
        
        # Calculate how many positives to keep
        # target_ratio = new_pos / num_frames
        # new_pos = target_ratio * num_frames
        target_pos = int(target_ratio * num_frames)
        
        # Find positive indices
        pos_indices = np.where(labels == 1)[0]
        
        # Strategy: Keep positives that are more "central" (not isolated)
        # Calculate local density for each positive
        densities = []
        window = 10  # Look at 10 frames on each side
        
        for idx in pos_indices:
            start = max(0, idx - window)
            end = min(num_frames, idx + window + 1)
            local_density = labels[start:end].mean()
            densities.append(local_density)
        
        densities = np.array(densities)
        
        # Keep positives with highest local density (most confident)
        keep_count = min(target_pos, len(pos_indices))
        keep_indices_order = np.argsort(densities)[::-1][:keep_count]  # Highest density first
        keep_pos_indices = pos_indices[keep_indices_order]
        
        # Create new balanced labels
        new_labels = np.zeros_like(labels)
        new_labels[keep_pos_indices] = 1
        
        # Save
        np.save(label_path, new_labels)
        
        new_pos = new_labels.sum()
        new_ratio = new_pos / num_frames
        removed = num_pos - new_pos
        
        print(f"  New:     {new_pos}/{num_frames} positive ({new_ratio:.1%})")
        print(f"  Removed: {removed} positive frames")
        
        # Update metadata
        meta_path = os.path.join(labels_dir, f"{video_name}_metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            meta['positive_count_original'] = int(num_pos)
            meta['positive_count'] = int(new_pos)
            meta['positive_ratio'] = float(new_ratio)
            meta['balancing_applied'] = True
            with open(meta_path, 'w') as f:
                json.dump(meta, f, indent=2)
    
    # Summary
    print("\n" + "="*60)
    print("BALANCING COMPLETE")
    print("="*60)
    print("\nTo restore originals, run:")
    print("  python balance_labels.py --restore")


def restore_labels(labels_dir="data/labels"):
    """Restore original labels from backups."""
    
    backup_files = [f for f in os.listdir(labels_dir) if f.endswith('_original.npy')]
    
    for backup_file in backup_files:
        video_name = backup_file.replace('_original.npy', '')
        backup_path = os.path.join(labels_dir, backup_file)
        label_path = os.path.join(labels_dir, f"{video_name}.npy")
        
        original = np.load(backup_path)
        np.save(label_path, original)
        print(f"Restored: {video_name}")
    
    print(f"\nRestored {len(backup_files)} label files")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--labels-dir', default='data/labels')
    parser.add_argument('--target-ratio', type=float, default=0.5)
    parser.add_argument('--restore', action='store_true', help='Restore original labels')
    args = parser.parse_args()
    
    if args.restore:
        restore_labels(args.labels_dir)
    else:
        balance_labels(args.labels_dir, args.target_ratio)
