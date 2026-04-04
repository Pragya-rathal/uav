from typing import List

import numpy as np

from devices.device import DeviceProfile


def generate_device_profiles(num_devices: int, seed: int = 42) -> List[DeviceProfile]:
    rng = np.random.default_rng(seed)
    profiles: List[DeviceProfile] = []
    for did in range(num_devices):
        group = did % 3
        if group == 0:
            compute = rng.uniform(0.7, 1.1)
            bw = rng.uniform(8.0, 18.0)
        elif group == 1:
            compute = rng.uniform(0.35, 0.75)
            bw = rng.uniform(2.5, 8.0)
        else:
            compute = rng.uniform(0.15, 0.45)
            bw = rng.uniform(0.8, 3.5)

        distance = float(rng.uniform(0.5, 20.0))
        channel = float(np.exp(-distance / 30.0) * rng.uniform(0.7, 1.0))
        profiles.append(
            DeviceProfile(
                device_id=did,
                compute_power=float(compute),
                bandwidth_mbps=float(bw),
                channel_quality=float(max(0.15, min(1.0, channel))),
                distance_km=distance,
            )
        )
    return profiles
