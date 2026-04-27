import os
from typing import Optional, List, Dict
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.efficientnet import EfficientNet_B0_Weights


class FlowerClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        class_names: Optional[List[str]] = None,
        image_size: int = 224
    ):
        super(FlowerClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        self.image_size = image_size
        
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
    
    def predict(self, x, top_k: int = 3, class_names: Optional[List[str]] = None) -> List[List[Dict]]:
        if class_names is None:
            class_names = self.class_names
        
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
                    class_name = class_names[class_idx] if class_idx < len(class_names) else f"Class_{class_idx}"
                    top_results.append({
                        'class_idx': class_idx,
                        'class_name': class_name,
                        'confidence': confidence
                    })
                results.append(top_results)
            
            return results
    
    def predict_with_tta(
        self, 
        x, 
        top_k: int = 3, 
        augmentations: int = 5,
        class_names: Optional[List[str]] = None
    ) -> List[List[Dict]]:
        if class_names is None:
            class_names = self.class_names
        
        self.eval()
        with torch.no_grad():
            from torchvision import transforms
            
            image_size = self.image_size
            
            tta_transforms = transforms.Compose([
                transforms.Resize((image_size + 32, image_size + 32)),
                transforms.TenCrop(image_size),
                transforms.Lambda(lambda crops: torch.stack([transforms.ToTensor()(crop) for crop in crops])),
                transforms.Lambda(lambda crops: torch.stack([
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(crop) 
                    for crop in crops
                ]))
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
                        class_name = class_names[class_idx] if class_idx < len(class_names) else f"Class_{class_idx}"
                        top_results.append({
                            'class_idx': class_idx,
                            'class_name': class_name,
                            'confidence': confidence
                        })
                    results.append(top_results)
                
                return results
            else:
                return self.predict(x, top_k, class_names)


def create_model(
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    class_names: Optional[List[str]] = None,
    image_size: int = 224
) -> FlowerClassifier:
    model = FlowerClassifier(
        num_classes=num_classes, 
        pretrained=pretrained, 
        freeze_backbone=freeze_backbone,
        class_names=class_names,
        image_size=image_size
    )
    return model


def load_model(
    checkpoint_path: str, 
    num_classes: int,
    device: Optional[torch.device] = None,
    class_names: Optional[List[str]] = None,
    image_size: int = 224
) -> FlowerClassifier:
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = FlowerClassifier(
        num_classes=num_classes, 
        pretrained=False, 
        freeze_backbone=False,
        class_names=class_names,
        image_size=image_size
    )
    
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


def save_model(
    model: FlowerClassifier, 
    optimizer, 
    epoch: int, 
    val_loss: float, 
    val_accuracy: float, 
    checkpoint_path: str
):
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


def get_model_info(model: FlowerClassifier) -> Dict:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'num_classes': model.num_classes,
        'image_size': model.image_size
    }
