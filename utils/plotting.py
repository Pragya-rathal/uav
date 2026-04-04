from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def core_comparison_plots(metrics_by_method: Dict[str, pd.DataFrame], output_dir: Path) -> List[Path]:
    files: List[Path] = []
    concat = pd.concat(metrics_by_method.values(), ignore_index=True)

    for y, name, ylabel in [
        ("accuracy", "accuracy_vs_rounds.png", "Accuracy"),
        ("communication_mb", "communication_vs_rounds.png", "Communication (MB)"),
        ("round_latency_sec", "latency_vs_rounds.png", "Latency (sec)"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.lineplot(data=concat, x="round_idx", y=y, hue="method", marker="o", ax=ax)
        ax.set_xlabel("Round")
        ax.set_ylabel(ylabel)
        p = output_dir / name
        _save(fig, p)
        files.append(p)
    return files


def system_behavior_plots(metrics_by_method: Dict[str, pd.DataFrame], output_dir: Path) -> List[Path]:
    files: List[Path] = []
    concat = pd.concat(metrics_by_method.values(), ignore_index=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=concat, x="method", y="round_latency_sec", ax=ax)
    ax.set_title("Round Latency Distribution")
    p = output_dir / "latency_distribution_boxplot.png"
    _save(fig, p)
    files.append(p)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=concat.groupby(["method", "round_idx"], as_index=False)["round_latency_sec"].mean(), x="round_idx", y="round_latency_sec", hue="method", ax=ax)
    ax.set_title("Cluster-wise/Method Round Latency Breakdown")
    ax.set_xlabel("Round")
    ax.set_ylabel("Latency (sec)")
    p = output_dir / "cluster_latency_breakdown.png"
    _save(fig, p)
    files.append(p)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.lineplot(data=concat, x="round_idx", y="participants", hue="method", marker="o", ax=ax)
    ax.set_title("Number of Participating Clients per Round")
    p = output_dir / "participants_per_round.png"
    _save(fig, p)
    files.append(p)

    fig, ax = plt.subplots(figsize=(9, 5))
    qdf = concat[["round_idx", "method", "participants", "quorum_target"]].copy()
    qdf["participation_ratio"] = qdf["participants"] / qdf["quorum_target"].replace(0, 1)
    sns.lineplot(data=qdf, x="round_idx", y="participation_ratio", hue="method", marker="o", ax=ax)
    ax.set_title("Quorum vs Full Participation Comparison")
    ax.set_ylabel("Participation / Target")
    p = output_dir / "quorum_vs_full_participation.png"
    _save(fig, p)
    files.append(p)

    return files


def tradeoff_plots(metrics_by_method: Dict[str, pd.DataFrame], output_dir: Path) -> List[Path]:
    files: List[Path] = []
    concat = pd.concat(metrics_by_method.values(), ignore_index=True)

    for x, y, name in [
        ("communication_mb", "accuracy", "accuracy_vs_communication.png"),
        ("round_latency_sec", "accuracy", "accuracy_vs_latency.png"),
        ("round_latency_sec", "communication_mb", "communication_vs_latency.png"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(data=concat, x=x, y=y, hue="method", style="method", ax=ax)
        p = output_dir / name
        _save(fig, p)
        files.append(p)
    return files


def ablation_plots(quorum_df: pd.DataFrame, cluster_df: pd.DataFrame, output_dir: Path) -> List[Path]:
    files: List[Path] = []

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.lineplot(data=quorum_df, x="quorum_ratio", y="mean_latency", marker="o", ax=ax)
    ax.set_title("Effect of Quorum Size on Latency")
    ax.set_xlabel("Quorum Ratio")
    ax.set_ylabel("Mean Round Latency (sec)")
    p = output_dir / "ablation_quorum_vs_latency.png"
    _save(fig, p)
    files.append(p)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.lineplot(data=cluster_df, x="cluster_size", y="mean_latency", marker="o", ax=ax)
    ax.set_title("Effect of Cluster Size on Latency")
    ax.set_xlabel("Cluster Size")
    ax.set_ylabel("Mean Round Latency (sec)")
    p = output_dir / "ablation_cluster_size_vs_latency.png"
    _save(fig, p)
    files.append(p)

    return files


def quorum_run_plots(metrics_df: pd.DataFrame, output_dir: Path, label: str) -> List[Path]:
    files: List[Path] = []
    for y, name, ylabel in [
        ("accuracy", "accuracy_vs_rounds.png", "Accuracy"),
        ("round_latency_sec", "latency_vs_rounds.png", "Latency (sec)"),
        ("communication_mb", "communication_vs_rounds.png", "Communication (MB)"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.lineplot(data=metrics_df, x="round_idx", y=y, marker="o", ax=ax)
        ax.set_xlabel("Round")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{label}: {ylabel} by Round")
        p = output_dir / name
        _save(fig, p)
        files.append(p)
    return files


def quorum_comparison_plots(metrics_by_quorum: Dict[str, pd.DataFrame], output_dir: Path) -> List[Path]:
    files: List[Path] = []
    tagged = []
    for quorum_label, df in metrics_by_quorum.items():
        copy_df = df.copy()
        copy_df["quorum"] = quorum_label
        tagged.append(copy_df)
    concat = pd.concat(tagged, ignore_index=True)

    for y, name, ylabel in [
        ("accuracy", "quorum_accuracy_vs_rounds.png", "Accuracy"),
        ("round_latency_sec", "quorum_latency_vs_rounds.png", "Latency (sec)"),
        ("communication_mb", "quorum_communication_vs_rounds.png", "Communication (MB)"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.lineplot(data=concat, x="round_idx", y=y, hue="quorum", marker="o", ax=ax)
        ax.set_xlabel("Round")
        ax.set_ylabel(ylabel)
        p = output_dir / name
        _save(fig, p)
        files.append(p)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=concat, x="round_latency_sec", y="accuracy", hue="quorum", style="quorum", ax=ax)
    ax.set_xlabel("Latency (sec)")
    ax.set_ylabel("Accuracy")
    p = output_dir / "quorum_accuracy_vs_latency.png"
    _save(fig, p)
    files.append(p)

    summary_rows = []
    for quorum_label, df in metrics_by_quorum.items():
        summary_rows.append(
            {
                "quorum": quorum_label,
                "final_accuracy": float(df["accuracy"].iloc[-1]),
                "avg_latency": float(df["round_latency_sec"].mean()),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    melted = summary_df.melt(id_vars=["quorum"], value_vars=["final_accuracy", "avg_latency"], var_name="metric", value_name="value")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=melted, x="quorum", y="value", hue="metric", ax=ax)
    ax.set_xlabel("Quorum Size")
    ax.set_ylabel("Value")
    p = output_dir / "quorum_size_tradeoff.png"
    _save(fig, p)
    files.append(p)

    return files
