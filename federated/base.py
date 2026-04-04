from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
from torch import nn
from torch.utils.data import DataLoader

from config import ModeConfig
from devices.device import FederatedDevice
from federated.server import model_size_mb


@dataclass
class RoundRecord:
    round_idx: int
    method: str
    accuracy: float
    train_loss: float
    communication_mb: float
    round_latency_sec: float
    participants: int
    quorum_target: int
    cluster_latencies: List[float]


class FederatedRunnerBase:
    def __init__(
        self,
        method_name: str,
        model_factory,
        config: ModeConfig,
        devices: List[FederatedDevice],
        test_loader: DataLoader,
        torch_device: torch.device,
    ) -> None:
        self.method_name = method_name
        self.model_factory = model_factory
        self.config = config
        self.devices = devices
        self.test_loader = test_loader
        self.device = torch_device
        self.global_model = model_factory().to(torch_device)
        self.criterion = nn.CrossEntropyLoss()
        self.model_mb = model_size_mb(self.global_model)

    def clone_global_for_local(self) -> nn.Module:
        local = self.model_factory().to(self.device)
        local.load_state_dict(self.global_model.state_dict())
        return local

    @torch.no_grad()
    def evaluate(self) -> float:
        self.global_model.eval()
        correct = 0
        total = 0
        for x, y in self.test_loader:
            x, y = x.to(self.device), y.to(self.device)
            logits = self.global_model(x)
            pred = logits.argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += y.numel()
        return correct / max(1, total)

    def run(self) -> List[RoundRecord]:
        raise NotImplementedError


def train_single_device(
    fed_device: FederatedDevice,
    global_state: Dict[str, torch.Tensor],
    model_factory,
    criterion,
    local_epochs: int,
    lr: float,
    torch_device: torch.device,
    model_mb: float,
):
    local_model = model_factory().to(torch_device)
    local_model.load_state_dict(global_state)
    state, loss, comp_t, comm_t = fed_device.train_local(
        model=local_model,
        criterion=criterion,
        local_epochs=local_epochs,
        lr=lr,
        device=torch_device,
        model_size_mb=model_mb,
    )
    return state, loss, comp_t, comm_t
