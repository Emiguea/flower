import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from config import config
from models.flower_classifier import save_model


class EarlyStopping:
    def __init__(self, patience=config.EARLY_STOPPING_PATIENCE, min_delta=0.001, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if mode == 'min':
            self.is_better = lambda score, best: score < best - min_delta
        else:
            self.is_better = lambda score, best: score > best + min_delta
    
    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.is_better(score, self.best_score):
            self.best_score = score
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
            return False


class ModelTrainer:
    def __init__(self, model, device=None):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        self.model = model.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = None
        self.scheduler = None
        self.writer = None
        
        self.train_losses = []
        self.train_accuracies = []
        self.val_losses = []
        self.val_accuracies = []
        self.learning_rates = []
        
        self.best_val_loss = float('inf')
        self.best_val_accuracy = 0.0
        
        print(f"Using device: {self.device}")
    
    def setup_training(self, learning_rate=config.LEARNING_RATE, 
                       weight_decay=1e-4,
                       lr_decay_factor=config.LEARNING_RATE_DECAY_FACTOR,
                       lr_decay_patience=config.LEARNING_RATE_DECAY_PATIENCE,
                       log_dir=None):
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = optim.AdamW(trainable_params, lr=learning_rate, weight_decay=weight_decay)
        
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=lr_decay_factor,
            patience=lr_decay_patience,
            verbose=True,
            min_lr=1e-7
        )
        
        if log_dir is None:
            log_dir = os.path.join(config.LOGS_DIR, f'train_{time.strftime("%Y%m%d_%H%M%S")}')
        self.writer = SummaryWriter(log_dir=log_dir)
        print(f"TensorBoard log directory: {log_dir}")
    
    def train_epoch(self, train_loader):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Batch [{batch_idx + 1}/{len(train_loader)}], "
                      f"Loss: {loss.item():.4f}, "
                      f"Acc: {100. * correct / total:.2f}%")
        
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self, val_loader):
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        val_loss = running_loss / total
        val_acc = correct / total
        
        return val_loss, val_acc
    
    def validate_with_tta(self, val_loader, num_augmentations=5):
        from torchvision import transforms
        from PIL import Image
        
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        tta_transforms = [
            transforms.Compose([
                transforms.Resize((config.IMAGE_SIZE + 32, config.IMAGE_SIZE + 32)),
                transforms.CenterCrop(config.IMAGE_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
            transforms.Compose([
                transforms.Resize((config.IMAGE_SIZE + 32, config.IMAGE_SIZE + 32)),
                transforms.RandomCrop(config.IMAGE_SIZE),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
            transforms.Compose([
                transforms.Resize((config.IMAGE_SIZE + 32, config.IMAGE_SIZE + 32)),
                transforms.RandomCrop(config.IMAGE_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
            transforms.Compose([
                transforms.Resize((config.IMAGE_SIZE + 32, config.IMAGE_SIZE + 32)),
                transforms.FiveCrop(config.IMAGE_SIZE),
                transforms.Lambda(lambda crops: torch.stack([transforms.ToTensor()(crop) for crop in crops])),
                transforms.Lambda(lambda crops: torch.stack([transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(crop) for crop in crops]))
            ])
        ]
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                batch_size = images.size(0)
                all_outputs = []
                
                for transform in tta_transforms:
                    augmented_images = []
                    for i in range(batch_size):
                        pil_image = transforms.ToPILImage()(images[i].cpu())
                        aug_img = transform(pil_image)
                        augmented_images.append(aug_img)
                    
                    augmented_images = torch.stack(augmented_images).to(self.device)
                    
                    if augmented_images.dim() == 5:
                        n_crops = augmented_images.size(1)
                        augmented_images = augmented_images.view(-1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
                        outputs = self.model(augmented_images)
                        outputs = outputs.view(batch_size, n_crops, -1)
                        outputs = outputs.mean(dim=1)
                    else:
                        outputs = self.model(augmented_images)
                    
                    all_outputs.append(outputs)
                
                avg_output = torch.mean(torch.stack(all_outputs), dim=0)
                loss = self.criterion(avg_output, labels)
                
                running_loss += loss.item() * images.size(0)
                _, predicted = avg_output.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        val_loss = running_loss / total
        val_acc = correct / total
        
        return val_loss, val_acc
    
    def train(self, train_loader, val_loader, 
              num_epochs=config.NUM_EPOCHS,
              early_stopping_patience=config.EARLY_STOPPING_PATIENCE,
              checkpoint_dir=config.CHECKPOINTS_DIR,
              unfreeze_after_epochs=10,
              use_tta_val=False):
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        early_stopping = EarlyStopping(patience=early_stopping_patience, mode='min')
        
        print("=" * 60)
        print("Starting training...")
        print(f"Total epochs: {num_epochs}")
        print(f"Early stopping patience: {early_stopping_patience}")
        print(f"Unfreeze backbone after epoch {unfreeze_after_epochs}")
        print(f"Use TTA for validation: {use_tta_val}")
        print("=" * 60)
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            epoch_start_time = time.time()
            
            current_lr = self.optimizer.param_groups[0]['lr']
            self.learning_rates.append(current_lr)
            
            print(f"\nEpoch [{epoch + 1}/{num_epochs}]")
            print(f"Learning Rate: {current_lr:.2e}")
            
            if epoch == unfreeze_after_epochs:
                print("Unfreezing backbone for fine-tuning...")
                self.model.unfreeze_backbone()
                self.setup_training(
                    learning_rate=current_lr * 0.1,
                    weight_decay=1e-4
                )
            
            train_loss, train_acc = self.train_epoch(train_loader)
            
            if use_tta_val:
                val_loss, val_acc = self.validate_with_tta(val_loader)
            else:
                val_loss, val_acc = self.validate(val_loader)
            
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)
            
            self.writer.add_scalar('Loss/Train', train_loss, epoch + 1)
            self.writer.add_scalar('Loss/Validation', val_loss, epoch + 1)
            self.writer.add_scalar('Accuracy/Train', train_acc, epoch + 1)
            self.writer.add_scalar('Accuracy/Validation', val_acc, epoch + 1)
            self.writer.add_scalar('LearningRate', current_lr, epoch + 1)
            
            epoch_duration = time.time() - epoch_start_time
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2%}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2%}")
            print(f"Time: {epoch_duration:.2f}s")
            
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_val_accuracy = val_acc
                
                best_checkpoint_path = os.path.join(checkpoint_dir, 'best_model.pth')
                save_model(
                    self.model, self.optimizer,
                    epoch + 1, val_loss, val_acc,
                    best_checkpoint_path
                )
                print(f"Saved best model at epoch {epoch + 1}")
            
            if (epoch + 1) % 5 == 0:
                checkpoint_path = os.path.join(checkpoint_dir, f'epoch_{epoch + 1}.pth')
                save_model(
                    self.model, self.optimizer,
                    epoch + 1, val_loss, val_acc,
                    checkpoint_path
                )
            
            self.scheduler.step(val_loss)
            
            if early_stopping(val_loss):
                print(f"\nEarly stopping triggered at epoch {epoch + 1}")
                print(f"Best validation loss: {self.best_val_loss:.4f}")
                print(f"Best validation accuracy: {self.best_val_accuracy:.2%}")
                break
        
        total_duration = time.time() - start_time
        print(f"\n{'=' * 60}")
        print("Training completed!")
        print(f"Total time: {total_duration:.2f}s ({total_duration / 60:.2f} minutes)")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print(f"Best validation accuracy: {self.best_val_accuracy:.2%}")
        print("=" * 60)
        
        self.writer.close()
        
        return {
            'train_losses': self.train_losses,
            'train_accuracies': self.train_accuracies,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
            'learning_rates': self.learning_rates,
            'best_val_loss': self.best_val_loss,
            'best_val_accuracy': self.best_val_accuracy,
            'total_epochs': len(self.train_losses)
        }
    
    def test(self, test_loader, use_tta=False):
        if use_tta:
            print("\nTesting model with TTA on test set...")
            test_loss, test_acc = self.validate_with_tta(test_loader)
        else:
            print("\nTesting model on test set...")
            test_loss, test_acc = self.validate(test_loader)
        
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_acc:.2%}")
        
        return test_loss, test_acc
    
    def get_training_history(self):
        return {
            'train_losses': self.train_losses,
            'train_accuracies': self.train_accuracies,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
            'learning_rates': self.learning_rates
        }
