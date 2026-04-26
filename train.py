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
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loader workers')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 60)
    print("花卉分类模型训练")
    print("=" * 60)
    print(f"Dataset directory: {args.dataset_dir}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.lr}")
    print(f"Freeze epochs: {args.freeze_epochs}")
    print(f"Early stopping patience: {args.early_stopping_patience}")
    print(f"Checkpoint directory: {args.checkpoint_dir}")
    print(f"Device: {'GPU (CUDA)' if torch.cuda.is_available() else 'CPU'}")
    print("=" * 60)
    
    if not os.path.exists(args.dataset_dir):
        print(f"错误: 数据集目录不存在: {args.dataset_dir}")
        print("请下载数据集并解压到该目录。")
        print("推荐数据集: Oxford 102 Category Flower Dataset")
        print("下载地址: http://www.robots.ox.ac.uk/~vgg/data/flowers/102/")
        sys.exit(1)
    
    print("\n正在加载数据集...")
    try:
        train_loader, val_loader, test_loader = create_data_loaders(
            dataset_dir=args.dataset_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers
        )
        print(f"训练集样本数: {len(train_loader.dataset)}")
        print(f"验证集样本数: {len(val_loader.dataset)}")
        print(f"测试集样本数: {len(test_loader.dataset)}")
    except Exception as e:
        print(f"加载数据集失败: {e}")
        sys.exit(1)
    
    print("\n正在创建模型...")
    model = create_model(
        num_classes=config.NUM_CLASSES,
        pretrained=True,
        freeze_backbone=True
    )
    
    model_info = get_model_info(model)
    print(f"总参数量: {model_info['total_params']:,}")
    print(f"可训练参数量: {model_info['trainable_params']:,}")
    print(f"分类数: {model_info['num_classes']}")
    
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        print(f"\n正在加载检查点: {args.resume}")
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        if 'epoch' in checkpoint:
            start_epoch = checkpoint['epoch']
        print(f"已从 epoch {start_epoch} 恢复")
    
    print("\n正在初始化训练器...")
    trainer = ModelTrainer(model)
    
    trainer.setup_training(
        learning_rate=args.lr,
        weight_decay=1e-4,
        lr_decay_factor=config.LEARNING_RATE_DECAY_FACTOR,
        lr_decay_patience=config.LEARNING_RATE_DECAY_PATIENCE
    )
    
    print("\n开始训练...")
    training_history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        early_stopping_patience=args.early_stopping_patience,
        checkpoint_dir=args.checkpoint_dir,
        unfreeze_after_epochs=args.freeze_epochs
    )
    
    print("\n在测试集上评估最佳模型...")
    best_model_path = os.path.join(args.checkpoint_dir, 'best_model.pth')
    if os.path.exists(best_model_path):
        from models.flower_classifier import load_model
        best_model = load_model(best_model_path)
        
        best_trainer = ModelTrainer(best_model)
        test_loss, test_acc = best_trainer.test(test_loader)
        
        print(f"\n最终测试结果:")
        print(f"  测试损失: {test_loss:.4f}")
        print(f"  测试准确率: {test_acc:.2%}")
    else:
        print("未找到最佳模型，跳过测试集评估")
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)
    print(f"最佳验证损失: {training_history['best_val_loss']:.4f}")
    print(f"最佳验证准确率: {training_history['best_val_accuracy']:.2%}")
    print(f"实际训练轮数: {training_history['total_epochs']}")
    print(f"模型保存目录: {args.checkpoint_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
