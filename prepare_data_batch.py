"""
Batch Data Preparation Script

Process multiple videos at once.

Usage:
    python prepare_data_batch.py --input-dir path/to/raw_data --output-dir data

Expected input structure:
    raw_data/
    ├── video_01.mp4
    ├── query_01.jpg (or query_01.png)
    ├── video_02.mp4
    ├── query_02.jpg
    └── ...

OR with subdirectories:
    raw_data/
    ├── video_01/
    │   ├── video.mp4
    │   └── query.jpg
    ├── video_02/
    │   ├── video.mp4
    │   └── query.jpg
    └── ...
"""

import os
import argparse
import glob
from prepare_data import prepare_video_data


def find_video_query_pairs(input_dir):
    """
    Find video-query pairs in input directory.
    
    Supports two structures:
    1. Flat: video_01.mp4 + query_01.jpg
    2. Nested: video_01/video.mp4 + video_01/query.jpg
    """
    pairs = []
    
    # Check for nested structure first
    subdirs = [d for d in os.listdir(input_dir) 
               if os.path.isdir(os.path.join(input_dir, d))]
    
    for subdir in subdirs:
        subdir_path = os.path.join(input_dir, subdir)
        
        # Find video
        video_files = glob.glob(os.path.join(subdir_path, "*.mp4"))
        video_files += glob.glob(os.path.join(subdir_path, "*.avi"))
        video_files += glob.glob(os.path.join(subdir_path, "*.mov"))
        
        # Find query
        query_files = glob.glob(os.path.join(subdir_path, "query*"))
        query_files += glob.glob(os.path.join(subdir_path, "qi*"))
        
        if video_files and query_files:
            pairs.append({
                'name': subdir,
                'video': video_files[0],
                'query': query_files[0]
            })
    
    # Check for flat structure
    video_files = glob.glob(os.path.join(input_dir, "*.mp4"))
    video_files += glob.glob(os.path.join(input_dir, "*.avi"))
    
    for video_path in video_files:
        video_basename = os.path.splitext(os.path.basename(video_path))[0]
        
        # Try to find matching query
        # video_01.mp4 -> query_01.jpg OR qi_01.jpg OR video_01_query.jpg
        possible_query_patterns = [
            video_basename.replace('video', 'query') + ".*",
            video_basename.replace('video', 'qi') + ".*",
            video_basename.replace('qv', 'qi') + ".*",
            video_basename + "_query.*",
        ]
        
        query_path = None
        for pattern in possible_query_patterns:
            matches = glob.glob(os.path.join(input_dir, pattern))
            image_matches = [m for m in matches if m.endswith(('.jpg', '.png', '.jpeg'))]
            if image_matches:
                query_path = image_matches[0]
                break
        
        if query_path:
            # Generate clean name
            name = video_basename.replace('qv_', 'video_').replace('qv', 'video')
            if not name.startswith('video'):
                name = f"video_{name}"
            
            pairs.append({
                'name': name,
                'video': video_path,
                'query': query_path
            })
    
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Batch prepare training data")
    parser.add_argument('--input-dir', type=str, required=True,
                        help='Directory containing video-query pairs')
    parser.add_argument('--output-dir', type=str, default='data',
                        help='Output root directory')
    parser.add_argument('--target-fps', type=int, default=5,
                        help='Target FPS (default: 5)')
    parser.add_argument('--recall-bias', type=float, default=0.7,
                        help='Recall bias (default: 0.7)')
    
    args = parser.parse_args()
    
    # Find all video-query pairs
    pairs = find_video_query_pairs(args.input_dir)
    
    if not pairs:
        print(f"No video-query pairs found in {args.input_dir}")
        print("\nExpected structure:")
        print("  video_01.mp4 + query_01.jpg")
        print("  OR qv_01.mp4 + qi_01.jpg")
        print("  OR subdirectory with video.mp4 + query.jpg")
        return
    
    print(f"Found {len(pairs)} video-query pairs:")
    for p in pairs:
        print(f"  {p['name']}: {os.path.basename(p['video'])} + {os.path.basename(p['query'])}")
    print()
    
    # Process each pair
    results = []
    for i, pair in enumerate(pairs):
        print(f"\n[{i+1}/{len(pairs)}] Processing {pair['name']}...")
        
        try:
            result = prepare_video_data(
                video_path=pair['video'],
                query_path=pair['query'],
                video_name=pair['name'],
                output_root=args.output_dir,
                target_fps=args.target_fps,
                recall_bias=args.recall_bias,
            )
            result['status'] = 'success'
            results.append(result)
        except Exception as e:
            print(f"ERROR processing {pair['name']}: {e}")
            results.append({'name': pair['name'], 'status': 'failed', 'error': str(e)})
    
    # Summary
    print("\n" + "=" * 60)
    print("BATCH PROCESSING COMPLETE")
    print("=" * 60)
    
    success = [r for r in results if r.get('status') == 'success']
    failed = [r for r in results if r.get('status') == 'failed']
    
    print(f"Successful: {len(success)}")
    print(f"Failed: {len(failed)}")
    
    if success:
        total_frames = sum(r.get('num_frames', 0) for r in success)
        total_positive = sum(r.get('positive_count', 0) for r in success)
        print(f"Total frames: {total_frames}")
        print(f"Total positive: {total_positive} ({100*total_positive/total_frames:.1f}%)")
    
    if failed:
        print("\nFailed videos:")
        for r in failed:
            print(f"  {r['name']}: {r.get('error', 'unknown error')}")


if __name__ == "__main__":
    main()
