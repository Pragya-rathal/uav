from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Iterable, List

import pandas as pd

from federated.base import RoundRecord


def records_to_frame(records: Iterable[RoundRecord]) -> pd.DataFrame:
    rows = []
    for r in records:
        row = asdict(r)
        row["cluster_latencies"] = ",".join(f"{x:.4f}" for x in r.cluster_latencies)
        rows.append(row)
    return pd.DataFrame(rows)


def save_method_metrics(records: List[RoundRecord], output_dir: Path, method_name: str) -> Path:
    df = records_to_frame(records)
    path = output_dir / f"metrics_{method_name}.csv"
    df.to_csv(path, index=False)
    return path


def summary_table(all_records: List[RoundRecord]) -> pd.DataFrame:
    df = records_to_frame(all_records)
    grouped = df.groupby("method", as_index=False).agg(
        final_accuracy=("accuracy", "last"),
        mean_accuracy=("accuracy", "mean"),
        mean_train_loss=("train_loss", "mean"),
        total_communication_mb=("communication_mb", "sum"),
        mean_latency_sec=("round_latency_sec", "mean"),
        mean_participants=("participants", "mean"),
    )
    return grouped.sort_values(by="final_accuracy", ascending=False)
