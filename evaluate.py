"""
Evaluation script for Query-Based Object Presence Detection.

Metrics:
- Frame-level recall
- Frame-level precision  
- Frame-level F1
- Segment-level recall

Target: 90% recall, 90% precision, 90% F1

Usage:
    python evaluate.py --video video_01
    python evaluate.py --video video_01 video_02 video_03
    python evaluate.py --all
"""

import argparse
import numpy as np
import json
import os
from tabulate import tabulate

from src.utils.metrics import frame_metrics, segment_recall
from src.inference.postprocess import extract_segments


def evaluate_video(video_name, data_root="data", output_dir="outputs"):
    """Evaluate predictions for a single video."""
    
    # Load ground truth - prefer _original.npy (balanced labels)
    gt_path = os.path.join(data_root, "labels", f"{video_name}_original.npy")
    if not os.path.exists(gt_path):
        gt_path = os.path.join(data_root, "labels", f"{video_name}.npy")
    if not os.path.exists(gt_path):
        print(f"Warning: Ground truth not found for {video_name}")
        return None
    
    print(f"Using ground truth: {os.path.basename(gt_path)}")
    gt = np.load(gt_path)
    
    # Load predictions
    pred_path = os.path.join(output_dir, video_name, "frame_presence.npy")
    if not os.path.exists(pred_path):
        print(f"Warning: Predictions not found: {pred_path}")
        return None
    
    pred = np.load(pred_path)
    
    # Ensure same length
    min_len = min(len(gt), len(pred))
    gt = gt[:min_len]
    pred = pred[:min_len]
    
    # Frame-level metrics
    metrics = frame_metrics(pred, gt)
    
    # Segment-level metrics
    gt_segments = extract_segments(gt.tolist())
    
    pred_seg_path = os.path.join(output_dir, video_name, "motion_segments.json")
    if os.path.exists(pred_seg_path):
        with open(pred_seg_path) as f:
            pred_segments = json.load(f)
    else:
        pred_segments = extract_segments(pred.tolist())
    
    seg_rec = segment_recall(pred_segments, gt_segments)
    
    metrics['segment_recall'] = seg_rec
    metrics['video_name'] = video_name
    metrics['num_frames'] = len(gt)
    metrics['gt_positives'] = int(gt.sum())
    metrics['pred_positives'] = int(pred.sum())
    metrics['gt_segments'] = len(gt_segments)
    metrics['pred_segments'] = len(pred_segments)
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate model predictions")
    parser.add_argument('--video', type=str, nargs='+', default=None,
                        help='Video name(s) to evaluate')
    parser.add_argument('--all', action='store_true',
                        help='Evaluate all videos with predictions')
    parser.add_argument('--data-root', type=str, default='data',
                        help='Data root directory')
    parser.add_argument('--output-dir', type=str, default='outputs',
                        help='Output directory with predictions')
    parser.add_argument('--save', type=str, default=None,
                        help='Save results to JSON file')
    args = parser.parse_args()
    
    # Determine videos to evaluate
    if args.video:
        videos = args.video
    elif args.all:
        if os.path.exists(args.output_dir):
            videos = [d for d in os.listdir(args.output_dir) 
                     if os.path.isdir(os.path.join(args.output_dir, d))]
        else:
            print(f"No output directory found: {args.output_dir}")
            return
    else:
        # Default: evaluate all in labels folder
        labels_dir = os.path.join(args.data_root, "labels")
        if os.path.exists(labels_dir):
            videos = [f.replace('.npy', '') for f in os.listdir(labels_dir) if f.endswith('.npy')]
        else:
            print("No videos specified and no labels found")
            return
    
    print(f"Evaluating {len(videos)} video(s)...")
    print()
    
    all_results = []
    
    for video_name in videos:
        metrics = evaluate_video(video_name, args.data_root, args.output_dir)
        if metrics:
            all_results.append(metrics)
    
    if len(all_results) == 0:
        print("No results to display")
        return
    
    # Display results
    headers = ['Video', 'Recall', 'Precision', 'F1', 'Seg Recall', 'FN', 'GT+', 'Pred+']
    rows = []
    
    for m in all_results:
        rows.append([
            m['video_name'],
            f"{m['recall']:.4f}",
            f"{m['precision']:.4f}",
            f"{m['f1']:.4f}",
            f"{m['segment_recall']:.4f}",
            m['false_negatives'],
            m['gt_positives'],
            m['pred_positives']
        ])
    
    print("="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    print()
    print(tabulate(rows, headers=headers, tablefmt='grid'))
    print()
    
    # Aggregate metrics
    if len(all_results) > 1:
        avg_recall = np.mean([m['recall'] for m in all_results])
        avg_precision = np.mean([m['precision'] for m in all_results])
        avg_f1 = np.mean([m['f1'] for m in all_results])
        avg_seg_recall = np.mean([m['segment_recall'] for m in all_results])
        total_fn = sum([m['false_negatives'] for m in all_results])
        
        print("AGGREGATE METRICS")
        print("-"*40)
        print(f"Mean Recall:         {avg_recall:.4f}")
        print(f"Mean Precision:      {avg_precision:.4f}")
        print(f"Mean F1:             {avg_f1:.4f}")
        print(f"Mean Segment Recall: {avg_seg_recall:.4f}")
        print(f"Total False Negs:    {total_fn}")
        print()
    
    # Show target achievement
    print("="*80)
    print("TARGET: 90% Recall, 90% Precision, 90% F1")
    print("="*80)
    
    for m in all_results:
        r_status = "✓" if m['recall'] >= 0.90 else "✗"
        p_status = "✓" if m['precision'] >= 0.90 else "✗"
        f_status = "✓" if m['f1'] >= 0.90 else "✗"
        
        print(f"  {m['video_name']}: R={m['recall']:.2f}{r_status} P={m['precision']:.2f}{p_status} F1={m['f1']:.2f}{f_status}")
    
    # Save if requested
    if args.save:
        with open(args.save, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to: {args.save}")


if __name__ == "__main__":
    main()
