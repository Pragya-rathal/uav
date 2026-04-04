from __future__ import annotations

from typing import Dict, List

from clustering.cluster_manager import Cluster
from federated.base import FederatedRunnerBase, RoundRecord, train_single_device
from federated.server import average_states, weighted_average


class ClusteredSynchronousRunner(FederatedRunnerBase):
    """Hierarchical clustered FL with full participation per cluster and cluster barrier."""

    def __init__(self, *args, clusters: List[Cluster], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.clusters = clusters

    def run(self) -> List[RoundRecord]:
        records: List[RoundRecord] = []
        for rnd in range(1, self.config.rounds + 1):
            global_state = {k: v.detach().cpu().clone() for k, v in self.global_model.state_dict().items()}
            cluster_updates = []
            cluster_finish_times: List[float] = []
            losses = []

            for cluster in self.clusters:
                local_states = []
                member_finish = []
                for did in cluster.members:
                    fed_device = self.devices[did]
                    st, loss, comp_t, comm_t = train_single_device(
                        fed_device=fed_device,
                        global_state=global_state,
                        model_factory=self.model_factory,
                        criterion=self.criterion,
                        local_epochs=self.config.local_epochs,
                        lr=self.config.lr,
                        torch_device=self.device,
                        model_mb=self.model_mb,
                    )
                    local_states.append(st)
                    losses.append(loss)
                    member_finish.append(comp_t + comm_t)

                cluster_update = average_states(local_states)
                # cluster aggregation + uplink delay
                cluster_delay = max(member_finish) + 0.015 * len(cluster.members) + 0.2
                cluster_finish_times.append(cluster_delay)
                cluster_updates.append((cluster_update, float(len(cluster.members))))

            self.global_model.load_state_dict(weighted_average(cluster_updates))
            acc = self.evaluate()
            round_latency = max(cluster_finish_times)
            communication = (len(self.devices) + len(self.clusters)) * self.model_mb * 2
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
                    cluster_latencies=cluster_finish_times,
                )
            )
            print(f"[{self.method_name}] round={rnd:03d} acc={acc:.4f} lat={round_latency:.2f}s")
        return records
