import torch
from torch import nn


class SimpleCNN(nn.Module):
    """A compact CNN that supports both MNIST and CIFAR-10."""

    def __init__(self, in_channels: int = 1, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        flattened = 64 * 7 * 7 if in_channels == 1 else 64 * 8 * 8
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
