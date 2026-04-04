# Latency-Aware Clustered Federated Learning

Research-grade Python implementation of three FL methods:
1. Standard FL baseline (FedAvg style)
2. Clustered FL synchronous baseline
3. Quorum-based streaming clustered FL with asynchronous cluster-to-server updates and small-world cross-cluster mixing

## Project structure

```text
project/
├── main.py
├── config.py
├── models/
├── data/
├── devices/
├── clustering/
├── federated/
├── utils/
└── results/
```

## Run

```bash
python main.py --mode toy
python main.py --mode full
```

Results are saved under:
- `results/toy/`
- `results/full/`

Generated artifacts include:
- per-method metrics CSV
- summary comparison CSV
- all requested PNG plots
- ablation CSV + plots
