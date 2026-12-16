
# Source Code

Store reusable Python modules and scripts for data cleaning, RCA calculation, label generation, modelling, and evaluation.

## Product GNN

Run the weighted product graph network from the repository root:

```powershell
python src/train_gnn.py
```

The script uses native PyTorch sparse operations (no PyTorch Geometric dependency), the existing `new_emergence` labels and five-year horizon, and temporal training folds `2000 → 2005`, `2000/2005 → 2010`, and `2000/2005/2010 → 2015`. For each as-of year it uses that year's P2 proximity graph, symmetrizes proximity weights, retains up to 32 strongest neighbors per product, and applies symmetric degree normalization. Feature scaling and positive-class weights are fit on the training fold only.

Outputs are `outputs/predictions_gnn_v1.parquet`, `outputs/metrics_gnn_v1.csv`, `outputs/metrics_gnn_v1.parquet`, and one checkpoint per fold under `outputs/gnn_models/`. Prediction rows contain the dashboard contract fields (`asof_year`, `country`, `product`, `model`, `score`) plus product name, rank, label/split, and current/future RCA3 for evaluation. The future RCA value is attached only after model scoring.

Training parameters can be changed with `--epochs`, `--hidden-dim`, `--dropout`, `--learning-rate`, `--weight-decay`, `--country-batch-size`, `--top-k-neighbors`, `--seed`, and `--device`. For example:

```powershell
python src/train_gnn.py --epochs 50 --hidden-dim 48 --seed 42
```

## Product GNN experiments

Run the separate, validation-led architecture and loss sweep with:

```powershell
python src/experiment_product_gnn.py --epochs 4 --seed 42
```

This evaluates candidates on train-country validation folds for 2005 and 2010, chooses by per-fold PR-AUC/Precision@20 ranks, then compares finalists on held-out India/peer rows for 2010 and 2015. It writes experiment artifacts under `outputs/gnn_experiments/` and leaves `outputs/predictions_gnn_v1.parquet` and existing XGBoost files intact. `--loss-coefficients-only` and `--residual-neighbors-only` append focused validation ablations to a saved sweep; `--finalize-only` reruns the test comparison from saved validation results.
