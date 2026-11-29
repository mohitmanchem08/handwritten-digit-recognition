from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def mnist_loaders(root: Path, batch_size: int, seed: int) -> tuple[DataLoader, DataLoader]:
    transform = transforms.ToTensor()
    train = datasets.MNIST(root, train=True, download=True, transform=transform)
    test = datasets.MNIST(root, train=False, download=True, transform=transform)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, generator=generator)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def as_numpy_batch(images, labels) -> tuple[np.ndarray, np.ndarray]:
    x = images.numpy().reshape(images.shape[0], -1).astype(np.float32)
    y = labels.numpy().astype(np.int64)
    return x, y
