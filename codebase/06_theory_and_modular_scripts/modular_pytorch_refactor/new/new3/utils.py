# utils.py
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
import numpy as np
from typing import Tuple, Dict

# ImageNet normalization (works well across all listed architectures)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# Per-model input specs (size only; all are 3-channel RGB)
INPUT_SPECS: Dict[str, int] = {
    "ResNet18": 224,
    "ResNet50": 224,
    "VGG16": 224,
    "DenseNet121": 224,
    "MobileNetV2": 224,
    "EfficientNetB0": 224,
    "InceptionV3": 299,   # important: 299x299
    "AlexNet": 224,
}

def get_transforms(model_name: str, train: bool) -> transforms.Compose:
    """Builds the right transform for the given model (avoid shape errors)."""
    size = INPUT_SPECS.get(model_name, 224)
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(
                size=size, scale=(0.6, 1.0), interpolation=InterpolationMode.BICUBIC
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    else:
        resize_size = int(size * 1.15)  # e.g., 224 -> 257, 299 -> 343
        return transforms.Compose([
            transforms.Resize(resize_size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

def _train_val_indices(
    n_samples: int, val_ratio: float = 0.1, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a fixed train/val split (same indices for every model)."""
    rng = np.random.default_rng(seed)
    all_idx = np.arange(n_samples)
    rng.shuffle(all_idx)
    n_val = int(n_samples * val_ratio)
    val_idx = all_idx[:n_val]
    train_idx = all_idx[n_val:]
    return train_idx, val_idx

def prepare_datasets(
    model_name: str,
    root: str = "./data",
    val_ratio: float = 0.1,
    seed: int = 42,
    download: bool = True,
):
    """
    Returns (train_dataset, val_dataset, test_dataset) tailored for `model_name`.
    Train/val share the same indices across models but are independent objects.
    """
    base_train = datasets.CIFAR100(root=root, train=True, download=download, transform=None)
    n_samples = len(base_train)
    train_idx, val_idx = _train_val_indices(n_samples, val_ratio, seed)

    train_tf = get_transforms(model_name, train=True)
    val_tf   = get_transforms(model_name, train=False)
    test_tf  = get_transforms(model_name, train=False)

    train_dataset_full = datasets.CIFAR100(root=root, train=True, download=False, transform=train_tf)
    val_dataset_full   = datasets.CIFAR100(root=root, train=True, download=False, transform=val_tf)
    test_dataset       = datasets.CIFAR100(root=root, train=False, download=download, transform=test_tf)

    train_dataset = Subset(train_dataset_full, train_idx)
    val_dataset   = Subset(val_dataset_full, val_idx)

    return train_dataset, val_dataset, test_dataset

def prepare_loaders(
    batch_size: int,
    model_name: str,
    root: str = "./data",
    val_ratio: float = 0.1,
    seed: int = 42,
    num_workers: int = 4,
    download: bool = True,
):
    """
    Returns (train_loader, val_loader, test_loader) for CIFAR-100,
    sized correctly per model to avoid dimension errors.
    """
    train_ds, val_ds, test_ds = prepare_datasets(
        model_name=model_name,
        root=root,
        val_ratio=val_ratio,
        seed=seed,
        download=download,
    )

    pin_memory = torch.cuda.is_available()
    persistent = num_workers > 0

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent
    )

    return train_loader, val_loader, test_loader
