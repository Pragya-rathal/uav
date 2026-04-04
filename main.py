from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from clustering.cluster_manager import assign_clusters
from clustering.small_world import build_shortcuts
from config import RESULTS_ROOT, get_mode_config, runtime_hint
from data.datasets import build_test_loader, load_dataset
from data.partition import dirichlet_partition
from devices.device import FederatedDevice
from devices.network import generate_device_profiles
from federated.base import RoundRecord
from federated.clustered_sync import ClusteredSynchronousRunner
from federated.quorum_streaming import QuorumStreamingRunner
from federated.standard import StandardFLRunner
from models.cnn import SimpleCNN
from utils.io import ensure_dir
from utils.metrics import records_to_frame, save_method_metrics, summary_table
from utils.plotting import (
    ablation_plots,
    core_comparison_plots,
    quorum_comparison_plots,
    quorum_run_plots,
    system_behavior_plots,
    tradeoff_plots,
)
from utils.seed import set_seed


def build_devices(config, train_dataset, seed: int) -> List[FederatedDevice]:
    targets = np.array(train_dataset.targets)
    partitions = dirichlet_partition(targets, num_devices=config.num_devices, alpha=config.dirichlet_alpha, seed=seed)
    profiles = generate_device_profiles(config.num_devices, seed=seed)

    devices = []
    for did in range(config.num_devices):
        devices.append(
            FederatedDevice(
                profile=profiles[did],
                train_dataset=train_dataset,
                indices=partitions[did],
                batch_size=config.batch_size,
                train_batches_per_epoch=config.train_batches_per_epoch,
                seed=seed,
            )
        )
    return devices


def create_model_factory(in_channels: int):
    def factory():
        return SimpleCNN(in_channels=in_channels, num_classes=10)

    return factory


def run_all_methods(
    mode: str,
    seed: int = 42,
    rounds_override: int | None = None,
    quorum_count_override: int | None = None,
    quorum_ratio_override: float | None = None,
):
    set_seed(seed)
    config = get_mode_config(mode)
    if rounds_override is not None and rounds_override > 0:
        config.rounds = rounds_override
    if quorum_ratio_override is not None:
        config.quorum_ratio = quorum_ratio_override
        config.quorum_count = None
    if quorum_count_override is not None:
        config.quorum_count = quorum_count_override
    out_dir = ensure_dir(RESULTS_ROOT / mode)

    train_ds, test_ds, in_ch = load_dataset(config.dataset)
    test_loader = build_test_loader(test_ds, config.test_batch_size)
    devices = build_devices(config, train_ds, seed)
    clusters = assign_clusters(config.num_devices, config.num_clusters, seed=seed)
    shortcuts = build_shortcuts(config.num_clusters, config.shortcut_links, seed=seed)

    torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_factory = create_model_factory(in_ch)

    print("=" * 80)
    print("Run instructions:")
    print("  Toy mode : python main.py --mode toy")
    print("  Full mode: python main.py --mode full")
    print(f"Current run mode: {mode}")
    print(f"Expected runtime ({mode}): {runtime_hint(mode)}")
    print(f"Results will be saved to: {out_dir.resolve()}")
    print("=" * 80)

    runners = [
        StandardFLRunner(
            method_name="standard_fl",
            model_factory=model_factory,
            config=copy.deepcopy(config),
            devices=devices,
            test_loader=test_loader,
            torch_device=torch_device,
        ),
        ClusteredSynchronousRunner(
            method_name="clustered_sync",
            model_factory=model_factory,
            config=copy.deepcopy(config),
            devices=devices,
            test_loader=test_loader,
            torch_device=torch_device,
            clusters=clusters,
        ),
    ]

    all_records: List[RoundRecord] = []
    metrics_by_method: Dict[str, pd.DataFrame] = {}
    for runner in runners:
        records = runner.run()
        all_records.extend(records)
        metrics_path = save_method_metrics(records, out_dir, runner.method_name)
        print(f"Saved metrics for {runner.method_name}: {metrics_path}")
        metrics_by_method[runner.method_name] = records_to_frame(records)

    if mode == "toy":
        quorum_metrics, baseline_records = run_toy_quorum_sweep(
            base_config=config,
            model_factory=model_factory,
            devices=devices,
            test_loader=test_loader,
            torch_device=torch_device,
            clusters=clusters,
            shortcuts=shortcuts,
            out_dir=out_dir,
        )
        if "4" in quorum_metrics:
            metrics_by_method["quorum_streaming"] = quorum_metrics["4"]
        all_records.extend(baseline_records)
    else:
        runner = QuorumStreamingRunner(
            method_name="quorum_streaming",
            model_factory=model_factory,
            config=copy.deepcopy(config),
            devices=devices,
            test_loader=test_loader,
            torch_device=torch_device,
            clusters=clusters,
            shortcuts=shortcuts,
        )
        records = runner.run()
        all_records.extend(records)
        metrics_path = save_method_metrics(records, out_dir, runner.method_name)
        print(f"Saved metrics for {runner.method_name}: {metrics_path}")
        metrics_by_method[runner.method_name] = records_to_frame(records)

    core_paths = core_comparison_plots(metrics_by_method, out_dir)
    behavior_paths = system_behavior_plots(metrics_by_method, out_dir)
    tradeoff_paths = tradeoff_plots(metrics_by_method, out_dir)

    quorum_df, cluster_df = run_ablation_latency(devices, clusters, config)
    quorum_df.to_csv(out_dir / "ablation_quorum.csv", index=False)
    cluster_df.to_csv(out_dir / "ablation_cluster_size.csv", index=False)
    ablation_paths = ablation_plots(quorum_df, cluster_df, out_dir)

    summary = summary_table(all_records)
    summary_path = out_dir / "summary_comparison.csv"
    summary.to_csv(summary_path, index=False)

    print("Generated plots:")
    for p in core_paths + behavior_paths + tradeoff_paths + ablation_paths:
        print(f"  - {p}")
    print(f"Saved summary table: {summary_path}")


def run_toy_quorum_sweep(
    base_config,
    model_factory,
    devices,
    test_loader,
    torch_device,
    clusters,
    shortcuts,
    out_dir: Path,
)-> tuple[Dict[str, pd.DataFrame], List[RoundRecord]]:
    quorum_values = [4, 6, 8]
    metrics_by_quorum: Dict[str, pd.DataFrame] = {}
    baseline_records: List[RoundRecord] = []
    summary_rows = []
    for quorum in quorum_values:
        print(f"Running quorum experiment: quorum = {quorum}")
        cfg = copy.deepcopy(base_config)
        cfg.quorum_count = quorum
        runner = QuorumStreamingRunner(
            method_name=f"quorum_streaming_q{quorum}",
            model_factory=model_factory,
            config=cfg,
            devices=devices,
            test_loader=test_loader,
            torch_device=torch_device,
            clusters=clusters,
            shortcuts=shortcuts,
        )
        records = runner.run()
        if quorum == 4:
            baseline_records = records
        q_dir = ensure_dir(out_dir / f"quorum_{quorum}")
        metrics_df = records_to_frame(records)
        metrics_df.to_csv(q_dir / "metrics.csv", index=False)
        quorum_run_plots(metrics_df, q_dir, label=f"Quorum {quorum}")
        metrics_by_quorum[str(quorum)] = metrics_df
        summary_rows.append(
            {
                "quorum": quorum,
                "final_accuracy": float(metrics_df["accuracy"].iloc[-1]),
                "avg_latency": float(metrics_df["round_latency_sec"].mean()),
                "total_comm": float(metrics_df["communication_mb"].sum()),
            }
        )

    comparison_df = pd.DataFrame(summary_rows).sort_values("quorum")
    comparison_path = out_dir / "quorum_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)
    print("\nquorum | final_accuracy | avg_latency | total_comm")
    for row in comparison_df.itertuples(index=False):
        print(f"{row.quorum:>6} | {row.final_accuracy:.4f} | {row.avg_latency:.4f} | {row.total_comm:.4f}")
    print(f"Saved quorum comparison table: {comparison_path}")
    comparison_plots = quorum_comparison_plots(metrics_by_quorum, out_dir)
    for p in comparison_plots:
        print(f"  - {p}")
    return metrics_by_quorum, baseline_records


def run_ablation_latency(devices, clusters, config):
    # Fast analytical ablation: isolate system-level latency effect.
    quorum_rows = []
    timeout = config.quorum_timeout
    for q in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        latencies = []
        for c in clusters:
            times = []
            for did in c.members:
                p = devices[did].profile
                comp = 0.9 / p.compute_power
                bw = max(0.1, p.bandwidth_mbps * p.channel_quality)
                comm = (1.0 * 8.0 / bw) + (0.0015 * p.distance_km)
                times.append(comp + comm)
            times.sort()
            quorum_target = max(1, int(np.ceil(q * len(times))))
            chosen = [t for t in times if t <= timeout]
            if len(chosen) < quorum_target:
                stop_t = min(timeout, times[min(quorum_target - 1, len(times) - 1)])
            else:
                stop_t = chosen[quorum_target - 1]
            latencies.append(stop_t + 0.01 * quorum_target + 0.15)
        quorum_rows.append({"quorum_ratio": q, "mean_latency": float(np.mean(latencies))})

    cluster_rows = []
    for csz in [5, 8, 10, 12, 15, 18]:
        synthetic_times = []
        for i in range(csz):
            p = devices[i % len(devices)].profile
            comp = 0.9 / p.compute_power
            bw = max(0.1, p.bandwidth_mbps * p.channel_quality)
            comm = (1.0 * 8.0 / bw) + (0.0015 * p.distance_km)
            synthetic_times.append(comp + comm)
        synthetic_times.sort()
        q_target = max(1, int(np.ceil(config.quorum_ratio * csz)))
        stop_t = synthetic_times[q_target - 1]
        cluster_rows.append({"cluster_size": csz, "mean_latency": stop_t + 0.01 * q_target + 0.15})

    return pd.DataFrame(quorum_rows), pd.DataFrame(cluster_rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Cluster-based federated learning with latency-aware optimizations")
    parser.add_argument("--mode", type=str, default="toy", choices=["toy", "full"], help="Dataset/scale mode")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=None, help="Optional override for number of rounds")
    parser.add_argument("--quorum-count", type=int, default=None, help="Optional absolute quorum size override")
    parser.add_argument("--quorum-ratio", type=float, default=None, help="Optional quorum ratio override (0, 1]")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_all_methods(
        args.mode,
        seed=args.seed,
        rounds_override=args.rounds,
        quorum_count_override=args.quorum_count,
        quorum_ratio_override=args.quorum_ratio,
    )
