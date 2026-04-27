import os
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.mobilenetv3 import MobileNet_V3_Large_Weights
from config import config


class FlowerClassifier(nn.Module):
    def __init__(self, num_classes=config.NUM_CLASSES, pretrained=True, freeze_backbone=True, model_name=config.MODEL_NAME):
        super(FlowerClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.model_name = model_name
        
        if model_name == "mobilenetv3_large":
            if pretrained:
                weights = MobileNet_V3_Large_Weights.DEFAULT
            else:
                weights = None
            
            self.backbone = models.mobilenet_v3_large(weights=weights)
            
            in_features = self.backbone.classifier[0].in_features
            
            self.backbone.classifier = nn.Sequential(
                nn.Linear(in_features, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.3),
                nn.Linear(512, num_classes)
            )
            
            if freeze_backbone and pretrained:
                self._freeze_backbone()
        else:
            raise ValueError(f"Unknown model name: {model_name}")
    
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
    
    def predict_with_tta(self, x, top_k=3, augmentations=config.TTA_AUGMENTATIONS):
        self.eval()
        with torch.no_grad():
            from torchvision import transforms
            
            tta_transforms = transforms.Compose([
                transforms.Resize((config.IMAGE_SIZE + 32, config.IMAGE_SIZE + 32)),
                transforms.TenCrop(config.IMAGE_SIZE),
                transforms.Lambda(lambda crops: torch.stack([transforms.ToTensor()(crop) for crop in crops])),
                transforms.Lambda(lambda crops: torch.stack([transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(crop) for crop in crops]))
            ])
            
            if x.dim() == 4 and x.size(0) == 1:
                pil_image = transforms.ToPILImage()(x[0].cpu())
                crops = tta_transforms(pil_image)
                crops = crops.to(x.device)
                
                outputs = self.forward(crops)
                avg_output = torch.mean(outputs, dim=0, keepdim=True)
                probabilities = torch.softmax(avg_output, dim=1)
                top_probs, top_indices = torch.topk(probabilities, k=top_k, dim=1)
                
                results = []
                for i in range(avg_output.size(0)):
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
            else:
                return self.predict(x, top_k)


def create_model(num_classes=config.NUM_CLASSES, pretrained=True, freeze_backbone=True, model_name=config.MODEL_NAME):
    model = FlowerClassifier(
        num_classes=num_classes, 
        pretrained=pretrained, 
        freeze_backbone=freeze_backbone,
        model_name=model_name
    )
    return model


def load_model(checkpoint_path, num_classes=config.NUM_CLASSES, device=None, model_name=config.MODEL_NAME):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = FlowerClassifier(num_classes=num_classes, pretrained=False, freeze_backbone=False, model_name=model_name)
    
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
        'num_classes': model.num_classes,
        'model_name': model.model_name
    }
