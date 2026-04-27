import os
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.efficientnet import EfficientNet_B0_Weights
from config import config


class FlowerClassifier(nn.Module):
    def __init__(self, num_classes=config.NUM_CLASSES, pretrained=True, freeze_backbone=True):
        super(FlowerClassifier, self).__init__()
        
        self.num_classes = num_classes
        
        if pretrained:
            weights = EfficientNet_B0_Weights.DEFAULT
        else:
            weights = None
        
        self.backbone = models.efficientnet_b0(weights=weights)
        
        in_features = self.backbone.classifier[1].in_features
        
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, num_classes)
        )
        
        if freeze_backbone and pretrained:
            self._freeze_backbone()
    
    def _freeze_backbone(self):
        for param in self.backbone.features.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        for param in self.backbone.features.parameters():
            param.requires_grad = True
    
    def forward(self, x):
        return self.backbone(x)
    
    def predict(self, x, top_k=3):
        self.eval()
        with torch.no_grad():
            outputs = self.forward(x)
            probabilities = torch.softmax(outputs, dim=1)
            top_probs, top_indices = torch.topk(probabilities, k=top_k, dim=1)
            
            results = []
            for i in range(x.size(0)):
                top_results = []
                for j in range(top_k):
                    class_idx = top_indices[i][j].item()
                    confidence = top_probs[i][j].item()
                    class_name = config.CLASS_NAMES[class_idx] if class_idx < len(config.CLASS_NAMES) else f"Class_{class_idx}"
                    top_results.append({
                        'class_idx': class_idx,
                        'class_name': class_name,
                        'confidence': confidence
                    })
                results.append(top_results)
            
            return results


def create_model(num_classes=config.NUM_CLASSES, pretrained=True, freeze_backbone=True):
    model = FlowerClassifier(num_classes=num_classes, pretrained=pretrained, freeze_backbone=freeze_backbone)
    return model


def load_model(checkpoint_path, num_classes=config.NUM_CLASSES, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = FlowerClassifier(num_classes=num_classes, pretrained=False, freeze_backbone=False)
    
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"Model loaded from {checkpoint_path}")
    else:
        print(f"Warning: Checkpoint not found at {checkpoint_path}")
    
    model = model.to(device)
    model.eval()
    return model


def save_model(model, optimizer, epoch, val_loss, val_accuracy, checkpoint_path):
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'val_loss': val_loss,
        'val_accuracy': val_accuracy
    }
    
    torch.save(checkpoint, checkpoint_path)
    print(f"Model saved to {checkpoint_path}")


def get_model_info(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'num_classes': model.num_classes
    }
