from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch

from clustering.cluster_manager import Cluster
from clustering.small_world import mix_cluster_updates, ordered_arrivals
from federated.base import FederatedRunnerBase, RoundRecord, train_single_device


class QuorumStreamingRunner(FederatedRunnerBase):
    """Proposed latency-aware method:
    1) Intra-cluster streaming aggregation with quorum/timeout.
    2) Async cluster-to-server updates (no round-level cluster barrier).
    3) Small-world cross-cluster update mixing every few rounds.
    """

    def __init__(self, *args, clusters: List[Cluster], shortcuts: Dict[int, List[int]], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.clusters = clusters
        self.shortcuts = shortcuts

    @staticmethod
    def _streaming_average(states: List[Tuple[Dict[str, torch.Tensor], float]]) -> Dict[str, torch.Tensor]:
        if not states:
            raise ValueError("No states to aggregate")
        running_sum = None
        count = 0.0
        for state, weight in states:
            if running_sum is None:
                running_sum = {k: v.float() * weight for k, v in state.items()}
            else:
                for k in running_sum:
                    running_sum[k] += state[k].float() * weight
            count += weight
        return {k: v / count for k, v in running_sum.items()}

    def _aggregate_cluster_streaming(
        self,
        cluster: Cluster,
        global_state: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], float, float, int, int]:
        member_results = []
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
            finish_time = comp_t + comm_t
            member_results.append((finish_time, st, loss))

        member_results.sort(key=lambda x: x[0])
        quorum_target = self._resolve_quorum_target(len(cluster.members))
        timeout = self.config.quorum_timeout

        streamed: List[Tuple[Dict[str, torch.Tensor], float]] = []
        losses = []
        stop_time = 0.0

        for finish_time, st, loss in member_results:
            if finish_time > timeout and len(streamed) >= 1:
                stop_time = timeout
                break
            streamed.append((st, 1.0))
            losses.append(loss)
            stop_time = finish_time
            if len(streamed) >= quorum_target:
                break

        if not streamed:
            # Timeout before first result: force one straggler result.
            finish_time, st, loss = member_results[0]
            streamed = [(st, 1.0)]
            losses.append(loss)
            stop_time = finish_time

        cluster_update = self._streaming_average(streamed)
        aggregation_delay = 0.01 * len(streamed)
        uplink_delay = 0.15
        cluster_finish = stop_time + aggregation_delay + uplink_delay
        return cluster_update, float(np.mean(losses)), cluster_finish, len(streamed), quorum_target

    def _resolve_quorum_target(self, cluster_size: int) -> int:
        if self.config.quorum_count is not None:
            return max(1, min(cluster_size, int(self.config.quorum_count)))
        return max(1, min(cluster_size, int(np.ceil(self.config.quorum_ratio * cluster_size))))

    def run(self) -> List[RoundRecord]:
        records: List[RoundRecord] = []

        for rnd in range(1, self.config.rounds + 1):
            global_state = {k: v.detach().cpu().clone() for k, v in self.global_model.state_dict().items()}

            cluster_updates: Dict[int, Dict[str, torch.Tensor]] = {}
            cluster_finish_times: Dict[int, float] = {}
            cluster_sizes: Dict[int, int] = {}
            quorum_targets: Dict[int, int] = {}
            round_losses = []

            for cluster in self.clusters:
                update, cluster_loss, finish_t, used_count, quorum_target = self._aggregate_cluster_streaming(cluster, global_state)
                cluster_updates[cluster.cluster_id] = update
                cluster_finish_times[cluster.cluster_id] = finish_t
                cluster_sizes[cluster.cluster_id] = used_count
                quorum_targets[cluster.cluster_id] = quorum_target
                round_losses.append(cluster_loss)

            if rnd % self.config.mix_every == 0:
                cluster_updates = mix_cluster_updates(cluster_updates, self.shortcuts, mix_ratio=0.15)

            # Async server integration: process updates in completion-time order.
            ordered = ordered_arrivals(cluster_finish_times)
            for cid, _ in ordered:
                incoming = cluster_updates[cid]
                current = {k: v.detach().cpu().clone() for k, v in self.global_model.state_dict().items()}
                merged = {}
                for k in current:
                    merged[k] = 0.7 * current[k].float() + 0.3 * incoming[k].float()
                self.global_model.load_state_dict(merged)

            acc = self.evaluate()
            # Effective async latency: 75th percentile cluster arrival (no global barrier)
            finish_values = np.array(list(cluster_finish_times.values()), dtype=float)
            async_latency = float(np.percentile(finish_values, 75))
            communication = (sum(cluster_sizes.values()) + len(self.clusters)) * self.model_mb * 2
            records.append(
                RoundRecord(
                    round_idx=rnd,
                    method=self.method_name,
                    accuracy=acc,
                    train_loss=float(np.mean(round_losses)),
                    communication_mb=communication,
                    round_latency_sec=async_latency,
                    participants=int(sum(cluster_sizes.values())),
                    quorum_target=int(sum(quorum_targets.values())),
                    cluster_latencies=list(cluster_finish_times.values()),
                )
            )
            quorum_descriptor = (
                f"count={self.config.quorum_count}"
                if self.config.quorum_count is not None
                else f"ratio={self.config.quorum_ratio:.2f}"
            )
            print(
                f"[{self.method_name}] {quorum_descriptor} "
                f"Round {rnd}: acc={acc:.4f}, latency={async_latency:.2f}s, "
                f"participants={int(sum(cluster_sizes.values()))}"
            )

        return records
