from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class Cluster:
    cluster_id: int
    members: List[int]
    head_id: int


def assign_clusters(num_devices: int, num_clusters: int, seed: int = 42) -> List[Cluster]:
    rng = np.random.default_rng(seed)
    ids = np.arange(num_devices)
    rng.shuffle(ids)
    splits = np.array_split(ids, num_clusters)
    clusters: List[Cluster] = []
    for cid, split in enumerate(splits):
        members = split.tolist()
        head = members[0]
        clusters.append(Cluster(cluster_id=cid, members=members, head_id=head))
    return clusters


def cluster_lookup(clusters: List[Cluster]) -> Dict[int, int]:
    mapping: Dict[int, int] = {}
    for c in clusters:
        for m in c.members:
            mapping[m] = c.cluster_id
    return mapping
