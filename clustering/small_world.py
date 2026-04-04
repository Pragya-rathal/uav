from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def build_shortcuts(num_clusters: int, links_per_cluster: int, seed: int = 42) -> Dict[int, List[int]]:
    rng = np.random.default_rng(seed)
    shortcuts: Dict[int, List[int]] = {i: [] for i in range(num_clusters)}
    for i in range(num_clusters):
        candidates = [j for j in range(num_clusters) if j != i]
        rng.shuffle(candidates)
        shortcuts[i] = candidates[: min(links_per_cluster, len(candidates))]
    return shortcuts


def mix_cluster_updates(
    cluster_updates: Dict[int, dict],
    shortcuts: Dict[int, List[int]],
    mix_ratio: float = 0.15,
) -> Dict[int, dict]:
    if not cluster_updates:
        return cluster_updates

    mixed: Dict[int, dict] = {}
    for cid, state in cluster_updates.items():
        neighbors = [n for n in shortcuts.get(cid, []) if n in cluster_updates]
        if not neighbors:
            mixed[cid] = {k: v.clone() for k, v in state.items()}
            continue

        out = {k: (1.0 - mix_ratio) * v.clone() for k, v in state.items()}
        share = mix_ratio / len(neighbors)
        for n in neighbors:
            n_state = cluster_updates[n]
            for k in out:
                out[k] += share * n_state[k]
        mixed[cid] = out
    return mixed


def ordered_arrivals(cluster_finish_times: Dict[int, float]) -> List[Tuple[int, float]]:
    return sorted(cluster_finish_times.items(), key=lambda x: x[1])
