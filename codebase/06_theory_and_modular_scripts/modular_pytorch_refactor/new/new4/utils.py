import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
import numpy as np
from typing import Tuple

# Source of truth for input sizes: import from models (avoid duplication)
from models import * #get_input_size

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

def get_transforms(model_name: str, train: bool) -> transforms.Compose:
    """Build transforms sized for the given model (avoid dimension errors)."""
    size = get_input_size(model_name)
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
        resize_size = int(size * 1.15)
        return transforms.Compose([
            transforms.Resize(resize_size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

def _train_val_indices(n_samples: int, val_ratio: float = 0.1, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic train/val split indices."""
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
    """Return (train_dataset, val_dataset, test_dataset) for CIFAR-100 tailored to `model_name`."""
    base_train = datasets.CIFAR100(root=root, train=True, download=download, transform=None)
    n_samples = len(base_train)
    train_idx, val_idx = _train_val_indices(n_samples, val_ratio, seed)

    train_tf = get_transforms(model_name, train=True)
    eval_tf  = get_transforms(model_name, train=False)

    train_dataset_full = datasets.CIFAR100(root=root, train=True,  download=False, transform=train_tf)
    val_dataset_full   = datasets.CIFAR100(root=root, train=True,  download=False, transform=eval_tf)
    test_dataset       = datasets.CIFAR100(root=root, train=False, download=download, transform=eval_tf)

    train_dataset = Subset(train_dataset_full, train_idx)
    val_dataset   = Subset(val_dataset_full,   val_idx)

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
    """Return (train_loader, val_loader, test_loader) with correct sizing per model."""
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
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=persistent
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=persistent
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=persistent
    )

    return train_loader, val_loader, test_loader
