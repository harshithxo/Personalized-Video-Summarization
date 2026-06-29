"""
Inference entry point for Query-Based Object Presence Detection.

Usage:
    python infer.py --video video_01 --model checkpoints/model_final.pt
    python infer.py --video video_01 --model checkpoints/stage2_best.pt --threshold 0.3
"""

import argparse
import os
from src.inference.run_inference import run_inference
from src.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Run inference on a video")
    parser.add_argument('--video', type=str, required=True,
                        help='Video name (without extension)')
    parser.add_argument('--model', type=str, default='checkpoints/model_final.pt',
                        help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                        help='Path to config file')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Detection threshold (0-1)')
    parser.add_argument('--video-path', type=str, default=None,
                        help='Direct path to video file (optional)')
    parser.add_argument('--output-dir', type=str, default='outputs',
                        help='Output directory')
    args = parser.parse_args()
    
    # Load config
    if os.path.exists(args.config):
        config = load_config(args.config)
        frames_root = config['data']['frames_root']
        data_root = config['data']['data_root']
        target_fps = config['data'].get('target_fps', 5)
    else:
        frames_root = 'data/frames'
        data_root = 'data'
        target_fps = 5
    
    # Check model exists
    if not os.path.exists(args.model):
        print(f"ERROR: Model not found: {args.model}")
        print("Available checkpoints:")
        if os.path.exists('checkpoints'):
            for f in os.listdir('checkpoints'):
                print(f"  - checkpoints/{f}")
        return
    
    # Run inference
    results = run_inference(
        video_name=args.video,
        model_path=args.model,
        frames_root=frames_root,
        data_root=data_root,
        output_dir=args.output_dir,
        threshold=args.threshold,
        target_fps=target_fps,
        video_path=args.video_path
    )
    
    # Print summary
    print("\n" + "="*50)
    print("INFERENCE SUMMARY")
    print("="*50)
    print(f"Video: {results['video_name']}")
    print(f"Total frames: {results['num_frames']}")
    print(f"Positive frames: {results['positive_frames']} ({100*results['positive_frames']/results['num_frames']:.1f}%)")
    print(f"Segments detected: {results['num_segments']}")
    for i, (start, end) in enumerate(results['segments']):
        print(f"  Segment {i+1}: frames {start}-{end} ({end-start+1} frames)")


if __name__ == "__main__":
    main()
