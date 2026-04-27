import os
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Callable
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms


@dataclass
class DataAugmentationConfig:
    random_erasing: bool = True
    gaussian_blur: bool = True
    perspective_transform: bool = True
    color_jitter: bool = True
    
    @classmethod
    def default(cls) -> 'DataAugmentationConfig':
        return cls()


@dataclass
class DataConfig:
    image_size: int = 224
    batch_size: int = 32
    num_classes: int = 102
    random_seed: int = 42
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    augmentation: DataAugmentationConfig = field(default_factory=DataAugmentationConfig.default)
    
    @classmethod
    def default(cls) -> 'DataConfig':
        return cls()


class FlowerDataset(Dataset):
    def __init__(
        self, 
        root_dir: str, 
        transform: Optional[Callable] = None, 
        is_train: bool = True,
        num_classes: Optional[int] = None
    ):
        self.root_dir = root_dir
        self.transform = transform
        self.is_train = is_train
        self.num_classes = num_classes
        self.image_paths: List[str] = []
        self.labels: List[int] = []
        self._load_dataset()

    def _load_dataset(self):
        if not os.path.exists(self.root_dir):
            raise ValueError(f"Dataset directory not found: {self.root_dir}")

        class_dirs = sorted([d for d in os.listdir(self.root_dir) 
                            if os.path.isdir(os.path.join(self.root_dir, d))])
        
        if self.num_classes is not None:
            class_dirs = class_dirs[:self.num_classes]

        for label, class_dir in enumerate(class_dirs):
            class_path = os.path.join(self.root_dir, class_dir)
            for img_name in os.listdir(class_path):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                    self.image_paths.append(os.path.join(class_path, img_name))
                    self.labels.append(label)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            default_size = 224 if not hasattr(self, '_config') else self._config.image_size
            image = Image.new('RGB', (default_size, default_size), (128, 128, 128))
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_data_transforms(
    is_train: bool = True, 
    augmentation_config: Optional[DataAugmentationConfig] = None,
    image_size: int = 224
) -> transforms.Compose:
    if augmentation_config is None:
        augmentation_config = DataAugmentationConfig.default()
    
    if is_train:
        transform_list = [
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
        ]
        
        if augmentation_config.perspective_transform:
            transform_list.append(
                transforms.RandomPerspective(distortion_scale=0.3, p=0.5)
            )
        
        if augmentation_config.color_jitter:
            transform_list.append(
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
            )
        
        transform_list.append(transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)))
        
        if augmentation_config.gaussian_blur:
            transform_list.append(
                transforms.RandomApply([
                    transforms.GaussianBlur(kernel_size=(3, 5), sigma=(0.1, 2.0))
                ], p=0.3)
            )
        
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        if augmentation_config.random_erasing:
            transform_list.append(
                transforms.RandomErasing(p=0.3, scale=(0.02, 0.15), ratio=(0.3, 3.3), value=0)
            )
        
        return transforms.Compose(transform_list)
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def get_single_image_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def get_tta_transforms(image_size: int = 224) -> List[transforms.Compose]:
    return [
        transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
        transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
        transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
        transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.FiveCrop(image_size),
            transforms.Lambda(lambda crops: torch.stack([transforms.ToTensor()(crop) for crop in crops])),
            transforms.Lambda(lambda crops: torch.stack([
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(crop) 
                for crop in crops
            ]))
        ])
    ]


def create_data_loaders(
    dataset_dir: str,
    config: Optional[DataConfig] = None,
    num_workers: int = 4
) -> tuple[DataLoader, DataLoader, DataLoader]:
    if config is None:
        config = DataConfig.default()
    
    train_transform = get_data_transforms(
        is_train=True, 
        augmentation_config=config.augmentation,
        image_size=config.image_size
    )
    val_test_transform = get_data_transforms(
        is_train=False,
        image_size=config.image_size
    )

    full_dataset = FlowerDataset(
        dataset_dir, 
        transform=None,
        num_classes=config.num_classes
    )
    
    total_size = len(full_dataset)
    train_size = int(total_size * config.train_ratio)
    val_size = int(total_size * config.val_ratio)
    test_size = total_size - train_size - val_size

    generator = torch.Generator().manual_seed(config.random_seed)
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size], generator=generator
    )

    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_test_transform
    test_dataset.dataset.transform = val_test_transform

    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, test_loader


def preprocess_single_image(
    image_path: str, 
    image_size: int = 224
) -> Optional[torch.Tensor]:
    transform = get_single_image_transform(image_size=image_size)
    try:
        image = Image.open(image_path).convert('RGB')
        image_tensor = transform(image).unsqueeze(0)
        return image_tensor
    except Exception as e:
        print(f"Error preprocessing image {image_path}: {e}")
        return None


def preprocess_images_batch(
    image_paths: List[str], 
    image_size: int = 224
) -> Optional[torch.Tensor]:
    transform = get_single_image_transform(image_size=image_size)
    image_tensors = []
    
    for img_path in image_paths:
        try:
            image = Image.open(img_path).convert('RGB')
            image_tensor = transform(image)
            image_tensors.append(image_tensor)
        except Exception as e:
            print(f"Error preprocessing image {img_path}: {e}")
            continue
    
    if image_tensors:
        return torch.stack(image_tensors)
    return None
