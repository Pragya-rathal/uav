from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset


@dataclass
class DeviceProfile:
    device_id: int
    compute_power: float
    bandwidth_mbps: float
    channel_quality: float
    distance_km: float


class FederatedDevice:
    def __init__(
        self,
        profile: DeviceProfile,
        train_dataset: torch.utils.data.Dataset,
        indices: List[int],
        batch_size: int,
        train_batches_per_epoch: int,
        seed: int,
    ) -> None:
        self.profile = profile
        subset = Subset(train_dataset, indices)
        gen = torch.Generator().manual_seed(seed + profile.device_id)
        self.loader = DataLoader(subset, batch_size=batch_size, shuffle=True, num_workers=0, generator=gen)
        self.train_batches_per_epoch = train_batches_per_epoch

    def _estimate_compute_seconds(self, num_samples: int, local_epochs: int) -> float:
        base = 0.00075 * num_samples * local_epochs
        return base / self.profile.compute_power

    def _estimate_comm_seconds(self, model_size_mb: float) -> float:
        effective_bw = max(0.1, self.profile.bandwidth_mbps * self.profile.channel_quality)
        transfer = (model_size_mb * 8.0) / effective_bw
        propagation = 0.0015 * self.profile.distance_km
        return transfer + propagation

    def train_local(
        self,
        model: nn.Module,
        criterion: nn.Module,
        local_epochs: int,
        lr: float,
        device: torch.device,
        model_size_mb: float,
    ) -> Tuple[Dict[str, torch.Tensor], float, float, float]:
        model.train()
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)

        total_loss = 0.0
        steps = 0
        num_seen = 0

        for _ in range(local_epochs):
            for batch_idx, (x, y) in enumerate(self.loader):
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())
                steps += 1
                num_seen += x.size(0)
                if batch_idx + 1 >= self.train_batches_per_epoch:
                    break

        avg_loss = total_loss / max(1, steps)
        comp_t = self._estimate_compute_seconds(num_seen, local_epochs)
        comm_t = self._estimate_comm_seconds(model_size_mb)
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return state, avg_loss, comp_t, comm_t
