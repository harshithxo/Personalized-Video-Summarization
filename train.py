"""
Training script for Query-Based Object Presence Detection.

Implements staged training (Phase 5.1):
- Stage 1: Frozen backbone, train matching + temporal head
- Stage 2: Unfreeze top CNN layers, fine-tune end-to-end

Usage:
    python train.py --config configs/default.yaml
    python train.py --config configs/default.yaml --stage 2 --resume checkpoints/stage1_best.pt
"""

import os
import json
import argparse
import torch
from torch.utils.data import DataLoader

from src.data.dataset import SequenceDataset, MultiVideoDataset
from src.models.model import QueryVideoModel
from src.training.loss import WeightedBCELoss
from src.training.optimizer import build_staged_optimizer, build_scheduler
from src.training.trainer import Trainer
from src.utils.config import load_config
from src.utils.io import ensure_dir

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_video_list(data_root):
    """Auto-detect available videos from labels folder."""
    labels_dir = os.path.join(data_root, "labels")
    if not os.path.exists(labels_dir):
        return []
    
    videos = []
    for f in os.listdir(labels_dir):
        if f.endswith('.npy'):
            video_name = f.replace('.npy', '')
            videos.append(video_name)
    
    return sorted(videos)


def create_dataloaders(config, train_videos, val_videos):
    """Create training and validation data loaders."""
    
    frames_root = config['data']['frames_root']
    data_root = config['data']['data_root']
    seq_length = config['data'].get('seq_length', 32)
    stride = config['data'].get('stride', 16)
    
    # Training dataset
    if len(train_videos) > 0:
        train_dataset = MultiVideoDataset(
            video_names=train_videos,
            frames_root=frames_root,
            data_root=data_root,
            seq_length=seq_length,
            stride=stride,
            is_train=True
        )
    else:
        train_dataset = None
    
    # Validation dataset
    if len(val_videos) > 0:
        val_dataset = MultiVideoDataset(
            video_names=val_videos,
            frames_root=frames_root,
            data_root=data_root,
            seq_length=seq_length,
            stride=seq_length,  # No overlap for validation
            is_train=False
        )
    else:
        val_dataset = None
    
    # Create loaders
    train_loader = None
    val_loader = None
    
    if train_dataset and len(train_dataset) > 0:
        train_loader = DataLoader(
            train_dataset,
            batch_size=config['training']['stage1']['batch_size'],
            shuffle=True,
            num_workers=2,  # Parallel data loading
            pin_memory=True,
            prefetch_factor=2
        )
    
    if val_dataset and len(val_dataset) > 0:
        val_loader = DataLoader(
            val_dataset,
            batch_size=config['training']['stage1']['batch_size'],
            shuffle=False,
            num_workers=2,  # Parallel data loading
            pin_memory=True,
            prefetch_factor=2
        )
    
    return train_loader, val_loader


def train_stage(model, train_loader, val_loader, config, stage, save_dir, resume_path=None):
    """Train one stage."""
    
    print(f"\n{'='*60}")
    print(f"STAGE {stage} TRAINING")
    print(f"{'='*60}")
    
    # Set model stage (freeze/unfreeze backbone)
    model.set_stage(stage)
    
    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,}")
    
    # Build optimizer for this stage
    stage_config = config['training'][f'stage{stage}']
    optimizer_config = {
        f'lr_stage{stage}': stage_config['lr'],
        'weight_decay': config['training'].get('weight_decay', 1e-5)
    }
    optimizer = build_staged_optimizer(model, stage, optimizer_config)
    
    # Loss function - using Focal Loss to prevent model collapse
    loss_fn = WeightedBCELoss(
        gamma=2.0,  # Focal loss gamma
        alpha=0.5,  # Balanced classes
        label_smoothing=config['training'].get('label_smoothing', 0.05)
    )
    
    # Scheduler
    scheduler = build_scheduler(
        optimizer, 
        num_epochs=stage_config['epochs'],
        warmup_epochs=config['training'].get('warmup_epochs', 3)
    )
    
    # Trainer
    trainer = Trainer(model, optimizer, loss_fn, DEVICE, scheduler)
    
    # Load resume checkpoint if provided
    if resume_path and os.path.exists(resume_path):
        print(f"Resuming from: {resume_path}")
        model.load_state_dict(torch.load(resume_path, map_location=DEVICE))
    
    # Train
    save_path = os.path.join(save_dir, f"stage{stage}_best.pt")
    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=stage_config['epochs'],
        save_path=save_path,
        early_stop_patience=config['training'].get('early_stop_patience', 5)
    )
    
    # Save training history
    history_path = os.path.join(save_dir, f"stage{stage}_history.json")
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"Stage {stage} complete. Best model saved to: {save_path}")
    
    return history


def main():
    parser = argparse.ArgumentParser(description="Train Query-Based Object Detection Model")
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                        help='Path to config file')
    parser.add_argument('--stage', type=int, default=0,
                        help='Training stage (0=both, 1=stage1 only, 2=stage2 only)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--train-videos', type=str, nargs='+', default=None,
                        help='List of training video names')
    parser.add_argument('--val-videos', type=str, nargs='+', default=None,
                        help='List of validation video names')
    args = parser.parse_args()
    
    # Load config
    if os.path.exists(args.config):
        config = load_config(args.config)
    else:
        # Default config
        config = {
            'data': {
                'frames_root': 'data/frames',
                'data_root': 'data',
                'seq_length': 32,
                'stride': 16
            },
            'training': {
                'stage1': {'epochs': 15, 'lr': 1e-3, 'batch_size': 4},
                'stage2': {'epochs': 10, 'lr': 1e-4, 'batch_size': 2},
                'pos_weight': 5.0,
                'weight_decay': 1e-5,
                'early_stop_patience': 5,
                'warmup_epochs': 3
            },
            'output': {
                'checkpoint_dir': 'checkpoints'
            }
        }
    
    # Determine video lists
    data_root = config['data']['data_root']
    
    if args.train_videos:
        train_videos = args.train_videos
    elif 'train_videos' in config:
        train_videos = config['train_videos']
    else:
        # Auto-detect and split 80/20
        all_videos = get_video_list(data_root)
        split_idx = max(1, int(len(all_videos) * 0.8))
        train_videos = all_videos[:split_idx]
    
    if args.val_videos:
        val_videos = args.val_videos
    elif 'val_videos' in config:
        val_videos = config['val_videos']
    else:
        all_videos = get_video_list(data_root)
        split_idx = max(1, int(len(all_videos) * 0.8))
        val_videos = all_videos[split_idx:]
    
    print(f"Training videos: {train_videos}")
    print(f"Validation videos: {val_videos}")
    print(f"Device: {DEVICE}")
    
    # Create data loaders
    train_loader, val_loader = create_dataloaders(config, train_videos, val_videos)
    
    if train_loader is None or len(train_loader) == 0:
        print("ERROR: No training data found!")
        print(f"Make sure you have:")
        print(f"  - Frames in: {config['data']['frames_root']}/{{video_name}}/")
        print(f"  - Queries in: {data_root}/queries/{{video_name}}.jpg")
        print(f"  - Labels in: {data_root}/labels/{{video_name}}.npy")
        return
    
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader) if val_loader else 0}")
    
    # Create output directory
    save_dir = config['output']['checkpoint_dir']
    ensure_dir(save_dir)
    
    # Initialize model
    model = QueryVideoModel(freeze_backbone=True).to(DEVICE)
    
    # Run training stages
    if args.stage == 0 or args.stage == 1:
        # Stage 1
        train_stage(model, train_loader, val_loader, config, stage=1, 
                   save_dir=save_dir, resume_path=args.resume if args.stage == 1 else None)
    
    if args.stage == 0 or args.stage == 2:
        # Stage 2
        stage1_path = os.path.join(save_dir, "stage1_best.pt")
        resume = args.resume if args.stage == 2 else stage1_path
        
        if os.path.exists(resume):
            train_stage(model, train_loader, val_loader, config, stage=2,
                       save_dir=save_dir, resume_path=resume)
        else:
            print(f"Warning: Stage 1 checkpoint not found at {stage1_path}")
            print("Run stage 1 first or provide --resume path")
    
    # Save final model
    final_path = os.path.join(save_dir, "model_final.pt")
    torch.save(model.state_dict(), final_path)
    print(f"\nFinal model saved to: {final_path}")


if __name__ == "__main__":
    main()
