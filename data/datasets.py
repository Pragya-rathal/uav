from typing import Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def load_dataset(name: str) -> Tuple[torch.utils.data.Dataset, torch.utils.data.Dataset, int]:
    name = name.upper()
    if name == "MNIST":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        train = datasets.MNIST(root="./data_store", train=True, download=True, transform=transform)
        test = datasets.MNIST(root="./data_store", train=False, download=True, transform=transform)
        return train, test, 1

    if name == "CIFAR10":
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        train = datasets.CIFAR10(root="./data_store", train=True, download=True, transform=transform_train)
        test = datasets.CIFAR10(root="./data_store", train=False, download=True, transform=transform_test)
        return train, test, 3

    raise ValueError(f"Unsupported dataset: {name}")


def build_test_loader(test_dataset: torch.utils.data.Dataset, batch_size: int) -> DataLoader:
    return DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
