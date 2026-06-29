"""
Demo script for Query-Based Object Presence Detection.

Shows results for a video with visualizations.

Usage:
    python demo.py --video video_01
    python demo.py --video video_01 --show-frames
"""

import os
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import cv2


def show_demo(video_name, output_dir="outputs", data_root="data", show_frames=False):
    """Display demo results for a video."""
    
    video_out = os.path.join(output_dir, video_name)
    
    if not os.path.exists(video_out):
        print(f"ERROR: No outputs found for {video_name}")
        print(f"Run inference first: python infer.py --video {video_name} --model checkpoints/model_final.pt")
        return
    
    print("="*60)
    print(f"DEMO: {video_name}")
    print("="*60)
    
    # Load results
    results_path = os.path.join(video_out, "results.json")
    if os.path.exists(results_path):
        with open(results_path) as f:
            results = json.load(f)
        
        print(f"\n📊 Summary:")
        print(f"   Total frames: {results['num_frames']}")
        print(f"   Positive frames: {results['positive_frames']} ({100*results['positive_frames']/results['num_frames']:.1f}%)")
        print(f"   Segments detected: {results['num_segments']}")
        print(f"   Threshold used: {results['threshold']}")
        
        if results['segments']:
            print(f"\n📍 Motion Segments:")
            for i, (start, end) in enumerate(results['segments']):
                duration = end - start + 1
                print(f"   Segment {i+1}: frames {start}-{end} ({duration} frames)")
    
    # Load query image (support .jpg, .png, .jpeg)
    query_path = None
    for ext in ['.jpg', '.png', '.jpeg']:
        test_path = os.path.join(data_root, "queries", f"{video_name}{ext}")
        if os.path.exists(test_path):
            query_path = test_path
            break
    
    if query_path:
        query_img = cv2.imread(query_path)
        query_img = cv2.cvtColor(query_img, cv2.COLOR_BGR2RGB)
    else:
        query_img = None
    
    # Load scores
    raw_scores = np.load(os.path.join(video_out, "raw_scores.npy"))
    refined_scores = np.load(os.path.join(video_out, "refined_scores.npy"))
    frame_presence = np.load(os.path.join(video_out, "frame_presence.npy"))
    
    # Load ground truth if available
    gt_path = os.path.join(data_root, "labels", f"{video_name}.npy")
    if os.path.exists(gt_path):
        gt = np.load(gt_path)
        # Ensure same length
        min_len = min(len(gt), len(frame_presence))
        gt = gt[:min_len]
        frame_presence = frame_presence[:min_len]
        refined_scores = refined_scores[:min_len]
        raw_scores = raw_scores[:min_len]
    else:
        gt = None
    
    # Create visualization
    fig = plt.figure(figsize=(16, 10))
    
    # Layout: query image on left, plots on right
    if query_img is not None:
        ax_query = fig.add_subplot(2, 3, 1)
        ax_query.imshow(query_img)
        ax_query.set_title("Query Image", fontsize=14)
        ax_query.axis('off')
    
    # Plot 1: Scores
    ax1 = fig.add_subplot(2, 3, 2)
    ax1.plot(raw_scores, label='Raw Scores', alpha=0.7, color='blue')
    ax1.plot(refined_scores, label='Refined Scores', alpha=0.9, color='orange')
    ax1.axhline(y=results['threshold'], color='red', linestyle='--', label=f"Threshold ({results['threshold']})")
    ax1.set_xlabel('Frame')
    ax1.set_ylabel('Confidence Score')
    ax1.set_title('Model Confidence Scores')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Predictions vs Ground Truth
    ax2 = fig.add_subplot(2, 3, 3)
    ax2.fill_between(range(len(frame_presence)), frame_presence, alpha=0.6, label='Prediction', color='blue')
    if gt is not None:
        ax2.fill_between(range(len(gt)), gt * 0.9, alpha=0.4, label='Ground Truth', color='green')
    ax2.set_xlabel('Frame')
    ax2.set_ylabel('Presence')
    ax2.set_title('Predictions vs Ground Truth')
    ax2.legend()
    ax2.set_ylim(-0.1, 1.2)
    
    # Plot 3: Detection timeline
    ax3 = fig.add_subplot(2, 1, 2)
    
    # Show as colored bars
    colors = ['red' if p == 0 else 'green' for p in frame_presence]
    ax3.bar(range(len(frame_presence)), np.ones(len(frame_presence)), color=colors, width=1.0)
    
    # Mark segments
    for start, end in results['segments']:
        ax3.axvline(x=start, color='yellow', linewidth=2, linestyle='--')
        ax3.axvline(x=end, color='yellow', linewidth=2, linestyle='--')
    
    ax3.set_xlabel('Frame Index')
    ax3.set_title('Detection Timeline (Green=Object Present, Red=Absent)')
    ax3.set_xlim(0, len(frame_presence))
    ax3.set_yticks([])
    
    plt.tight_layout()
    
    # Save figure
    fig_path = os.path.join(video_out, "demo_visualization.png")
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"\n📸 Saved visualization: {fig_path}")
    
    plt.show()
    
    # Show metrics if GT available
    if gt is not None:
        tp = np.sum((frame_presence == 1) & (gt == 1))
        fp = np.sum((frame_presence == 1) & (gt == 0))
        fn = np.sum((frame_presence == 0) & (gt == 1))
        
        recall = tp / (tp + fn + 1e-8)
        precision = tp / (tp + fp + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        
        print(f"\n📈 Metrics:")
        print(f"   Recall:    {recall:.4f} {'✓' if recall >= 0.85 else '✗'}")
        print(f"   Precision: {precision:.4f} {'✓' if precision >= 0.85 else '✗'}")
        print(f"   F1 Score:  {f1:.4f} {'✓' if f1 >= 0.90 else '✗'}")
        print(f"   False Negatives: {fn}")
    
    # List output files
    print(f"\n📁 Output files:")
    for f in os.listdir(video_out):
        fpath = os.path.join(video_out, f)
        size = os.path.getsize(fpath)
        if size > 1024*1024:
            print(f"   {f} ({size/1024/1024:.1f} MB)")
        else:
            print(f"   {f} ({size/1024:.1f} KB)")
    
    # Show sample frames if requested
    if show_frames:
        frames_dir = os.path.join(data_root, "frames", video_name)
        if os.path.exists(frames_dir):
            frame_files = sorted(os.listdir(frames_dir))
            
            # Show first few positive and negative frames
            pos_indices = np.where(frame_presence == 1)[0][:3]
            neg_indices = np.where(frame_presence == 0)[0][:3]
            
            if len(pos_indices) > 0 or len(neg_indices) > 0:
                fig2, axes = plt.subplots(2, 3, figsize=(12, 8))
                fig2.suptitle(f"Sample Frames - {video_name}", fontsize=14)
                
                # Positive frames
                for i, idx in enumerate(pos_indices):
                    if idx < len(frame_files):
                        img = cv2.imread(os.path.join(frames_dir, frame_files[idx]))
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        axes[0, i].imshow(img)
                        axes[0, i].set_title(f"Positive: Frame {idx}")
                        axes[0, i].axis('off')
                
                # Negative frames
                for i, idx in enumerate(neg_indices):
                    if idx < len(frame_files):
                        img = cv2.imread(os.path.join(frames_dir, frame_files[idx]))
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        axes[1, i].imshow(img)
                        axes[1, i].set_title(f"Negative: Frame {idx}")
                        axes[1, i].axis('off')
                
                # Hide empty axes
                for ax in axes.flatten():
                    if not ax.images:
                        ax.axis('off')
                
                plt.tight_layout()
                
                frames_fig_path = os.path.join(video_out, "sample_frames.png")
                plt.savefig(frames_fig_path, dpi=150, bbox_inches='tight')
                print(f"📸 Saved sample frames: {frames_fig_path}")
                
                plt.show()
    
    print("\n" + "="*60)
    print("Demo complete!")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description="Demo for Query-Based Object Detection")
    parser.add_argument('--video', type=str, required=True, help='Video name (e.g., video_01)')
    parser.add_argument('--output-dir', type=str, default='outputs', help='Output directory')
    parser.add_argument('--data-root', type=str, default='data', help='Data root directory')
    parser.add_argument('--show-frames', action='store_true', help='Show sample frames')
    parser.add_argument('--all', action='store_true', help='Show demo for all videos')
    args = parser.parse_args()
    
    if args.all:
        # Show all videos
        if os.path.exists(args.output_dir):
            videos = [d for d in os.listdir(args.output_dir) 
                     if os.path.isdir(os.path.join(args.output_dir, d))]
            for video in sorted(videos):
                show_demo(video, args.output_dir, args.data_root, args.show_frames)
                print("\n")
    else:
        show_demo(args.video, args.output_dir, args.data_root, args.show_frames)


if __name__ == "__main__":
    main()
