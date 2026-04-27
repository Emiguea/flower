import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import config
from utils.data_loader import create_data_loaders
from models.flower_classifier import create_model, save_model, get_model_info
from models.trainer import ModelTrainer


def parse_args():
    parser = argparse.ArgumentParser(description='Train Flower Classification Model')
    
    parser.add_argument('--dataset_dir', type=str, default=config.DATASET_DIR,
                        help='Dataset directory path')
    parser.add_argument('--batch_size', type=int, default=config.BATCH_SIZE,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=config.NUM_EPOCHS,
                        help='Number of epochs to train')
    parser.add_argument('--lr', type=float, default=config.LEARNING_RATE,
                        help='Initial learning rate')
    parser.add_argument('--freeze_epochs', type=int, default=10,
                        help='Number of epochs to freeze backbone')
    parser.add_argument('--early_stopping_patience', type=int, 
                        default=config.EARLY_STOPPING_PATIENCE,
                        help='Early stopping patience')
    parser.add_argument('--checkpoint_dir', type=str, default=config.CHECKPOINTS_DIR,
                        help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default=None,
                        help='Directory to save TensorBoard logs')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loader workers')
    parser.add_argument('--model_name', type=str, default=config.MODEL_NAME,
                        choices=['mobilenetv3_large'],
                        help='Model architecture to use')
    parser.add_argument('--image_size', type=int, default=config.IMAGE_SIZE,
                        help='Input image size')
    parser.add_argument('--use_tta_val', action='store_true',
                        help='Use TTA during validation')
    parser.add_argument('--use_tta_test', action='store_true',
                        help='Use TTA during testing')
    parser.add_argument('--no_random_erasing', action='store_true',
                        help='Disable random erasing augmentation')
    parser.add_argument('--no_gaussian_blur', action='store_true',
                        help='Disable gaussian blur augmentation')
    parser.add_argument('--no_perspective', action='store_true',
                        help='Disable perspective transform augmentation')
    parser.add_argument('--lr_decay_factor', type=float, default=config.LEARNING_RATE_DECAY_FACTOR,
                        help='Learning rate decay factor')
    parser.add_argument('--lr_decay_patience', type=int, default=config.LEARNING_RATE_DECAY_PATIENCE,
                        help='Learning rate decay patience')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay for optimizer')
    parser.add_argument('--random_seed', type=int, default=config.RANDOM_SEED,
                        help='Random seed for reproducibility')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 60)
    print("花卉分类模型训练")
    print("=" * 60)
    print(f"Dataset directory: {args.dataset_dir}")
    print(f"Model: {args.model_name}")
    print(f"Image size: {args.image_size}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.lr}")
    print(f"Freeze epochs: {args.freeze_epoch