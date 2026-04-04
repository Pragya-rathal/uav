from collections import defaultdict
from typing import Dict, List

import numpy as np


def dirichlet_partition(labels: np.ndarray, num_devices: int, alpha: float, seed: int = 42) -> Dict[int, List[int]]:
    rng = np.random.default_rng(seed)
    num_classes = int(labels.max() + 1)
    class_indices = [np.where(labels == c)[0] for c in range(num_classes)]
    device_indices: Dict[int, List[int]] = defaultdict(list)

    for c in range(num_classes):
        idx = class_indices[c]
        rng.shuffle(idx)
        proportions = rng.dirichlet(np.repeat(alpha, num_devices))
        cuts = (np.cumsum(proportions) * len(idx)).astype(int)[:-1]
        splits = np.split(idx, cuts)
        for dev, split in enumerate(splits):
            device_indices[dev].extend(split.tolist())

    min_size = min(len(v) for v in device_indices.values())
    if min_size == 0:
        return dirichlet_partition(labels, num_devices, alpha, seed=seed + 1)

    for dev in range(num_devices):
        rng.shuffle(device_indices[dev])
    return dict(device_indices)
