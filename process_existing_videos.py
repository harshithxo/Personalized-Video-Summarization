"""
Process all existing videos in proj4/data/

This script processes the existing qv_*.mp4 and qi_*.png files
and generates properly aligned labels and extracted frames.
"""

import os
import sys

# Add proj4 to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prepare_data import prepare_video_data

# Configuration
DATA_ROOT = "data"
TARGET_FPS = 5
RECALL_BIAS = 0.7  # Bias toward recall (fewer false negatives)

def main():
    videos_dir = os.path.join(DATA_ROOT, "videos")
    queries_dir = os.path.join(DATA_ROOT, "queries")
    
    # Find all video files
    video_files = sorted([f for f in os.listdir(videos_dir) if f.endswith('.mp4')])
    
    print(f"Found {len(video_files)} videos to process")
    print(f"Target FPS: {TARGET_FPS}")
    print(f"Recall bias: {RECALL_BIAS}")
    print()
    
    results = []
    
    for video_file in video_files:
        # Extract number from qv_X.mp4
        base_name = os.path.splitext(video_file)[0]  # qv_1
        num = base_name.replace('qv_', '')  # 1
        
        video_path = os.path.join(videos_dir, video_file)
        
        # Find matching query (qi_X.png or qi_X.jpg)
        query_path = None
        for ext in ['.png', '.jpg', '.jpeg']:
            potential_query = os.path.join(queries_dir, f"qi_{num}{ext}")
            if os.path.exists(potential_query):
                query_path = potential_query
                break
        
        if not query_path:
            print(f"WARNING: No query found for {video_file}, skipping...")
            continue
        
        # Output name: video_01, video_02, etc.
        output_name = f"video_{int(num):02d}"
        
        print(f"\n{'='*60}")
        print(f"Processing: {video_file} -> {output_name}")
        print(f"{'='*60}")
        
        try:
            result = prepare_video_data(
                video_path=video_path,
                query_path=query_path,
                video_name=output_name,
                output_root=DATA_ROOT,
                target_fps=TARGET_FPS,
                recall_bias=RECALL_BIAS,
            )
            result['source_video'] = video_file
            result['status'] = 'success'
            results.append(result)
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({
                'source_video': video_file,
                'status': 'failed',
                'error': str(e)
            })
    
    # Print summary
    print("\n" + "=" * 60)
    print("PROCESSING COMPLETE")
    print("=" * 60)
    
    success = [r for r in results if r.get('status') == 'success']
    failed = [r for r in results if r.get('status') == 'failed']
    
    print(f"\nSuccessful: {len(success)} / {len(results)}")
    
    if success:
        print("\nProcessed videos:")
        for r in success:
            frames_dir = r.get('frames_dir', 'N/A')
            num_frames = r.get('num_frames', 0)
            pos_count = r.get('positive_count', 0)
            pos_pct = 100 * pos_count / num_frames if num_frames > 0 else 0
            print(f"  {r['source_video']:15} -> {num_frames:4} frames, {pos_count:4} positive ({pos_pct:.1f}%)")
        
        total_frames = sum(r.get('num_frames', 0) for r in success)
        total_positive = sum(r.get('positive_count', 0) for r in success)
        print(f"\nTotal: {total_frames} frames, {total_positive} positive ({100*total_positive/total_frames:.1f}%)")
    
    if failed:
        print(f"\nFailed: {len(failed)}")
        for r in failed:
            print(f"  {r['source_video']}: {r.get('error', 'unknown')}")
    
    print("\n" + "=" * 60)
    print("NEXT STEPS:")
    print("=" * 60)
    print("1. Review the generated labels in data/labels/")
    print("2. Check metadata files for threshold values")
    print("3. Update configs/default.yaml with video names:")
    print("   train_videos:")
    for r in success[:8]:  # First 8 for training
        name = os.path.basename(r.get('labels_path', '')).replace('.npy', '')
        if name:
            print(f"     - \"{name}\"")
    print("   val_videos:")
    for r in success[8:]:  # Last 2 for validation
        name = os.path.basename(r.get('labels_path', '')).replace('.npy', '')
        if name:
            print(f"     - \"{name}\"")
    print("\n4. Run training:")
    print("   python train.py --config configs/default.yaml")


if __name__ == "__main__":
    main()
