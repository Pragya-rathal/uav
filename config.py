from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class ModeConfig:
    name: str
    dataset: str
    num_devices: int
    num_clusters: int
    rounds: int
    local_epochs: int
    batch_size: int
    lr: float
    dirichlet_alpha: float
    quorum_ratio: float
    quorum_timeout: float
    mix_every: int
    shortcut_links: int
    train_batches_per_epoch: int
    test_batch_size: int = 256
    quorum_count: Optional[int] = None


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = PROJECT_ROOT / "results"


def get_mode_config(mode: str) -> ModeConfig:
    mode = mode.lower()
    if mode == "toy":
        return ModeConfig(
            name="toy",
            dataset="MNIST",
            num_devices=24,
            num_clusters=4,
            rounds=24,
            local_epochs=1,
            batch_size=64,
            lr=0.01,
            dirichlet_alpha=0.4,
            quorum_ratio=0.7,
            quorum_timeout=1.4,
            mix_every=5,
            shortcut_links=1,
            train_batches_per_epoch=6,
        )
    if mode == "full":
        return ModeConfig(
            name="full",
            dataset="CIFAR10",
            num_devices=90,
            num_clusters=9,
            rounds=60,
            local_epochs=1,
            batch_size=64,
            lr=0.01,
            dirichlet_alpha=0.3,
            quorum_ratio=0.7,
            quorum_timeout=2.6,
            mix_every=5,
            shortcut_links=2,
            train_batches_per_epoch=4,
        )
    raise ValueError(f"Unsupported mode: {mode}")


def runtime_hint(mode: str) -> str:
    if mode.lower() == "toy":
        return "~4-10 minutes on CPU"
    return "~30-90 minutes on CPU (faster with GPU)"
