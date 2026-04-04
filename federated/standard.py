from __future__ import annotations

from typing import List

from federated.base import FederatedRunnerBase, RoundRecord, train_single_device
from federated.server import weighted_average


class StandardFLRunner(FederatedRunnerBase):
    """FedAvg style baseline with round-level synchronization."""

    def run(self) -> List[RoundRecord]:
        records: List[RoundRecord] = []
        for rnd in range(1, self.config.rounds + 1):
            global_state = {k: v.detach().cpu().clone() for k, v in self.global_model.state_dict().items()}
            updates = []
            losses = []
            device_latencies = []

            for fed_device in self.devices:
                state, loss, comp_t, comm_t = train_single_device(
                    fed_device=fed_device,
                    global_state=global_state,
                    model_factory=self.model_factory,
                    criterion=self.criterion,
                    local_epochs=self.config.local_epochs,
                    lr=self.config.lr,
                    torch_device=self.device,
                    model_mb=self.model_mb,
                )
                updates.append((state, 1.0))
                losses.append(loss)
                device_latencies.append(comp_t + comm_t)

            new_state = weighted_average(updates)
            self.global_model.load_state_dict(new_state)
            acc = self.evaluate()
            round_latency = max(device_latencies)
            communication = len(self.devices) * self.model_mb * 2

            records.append(
                RoundRecord(
                    round_idx=rnd,
                    method=self.method_name,
                    accuracy=acc,
                    train_loss=sum(losses) / max(1, len(losses)),
                    communication_mb=communication,
                    round_latency_sec=round_latency,
                    participants=len(self.devices),
                    quorum_target=len(self.devices),
                    cluster_latencies=device_latencies,
                )
            )
            print(f"[{self.method_name}] round={rnd:03d} acc={acc:.4f} lat={round_latency:.2f}s")
        return records
