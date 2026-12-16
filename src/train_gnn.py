"""Train/evaluate the product GCN on leakage-safe P3 temporal folds.

Run from the repository root: python src/train_gnn.py
No-graph ablation (same network, no neighbour propagation):
    python src/train_gnn.py --no-graph
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from gnn_model import ProductGCN

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "density", "pci_current", "rca3_current", "rca3_change_3y",
    "eci_current", "f_ubiquity", "f_world_growth",
]
FOLDS = [(2005, [2000]), (2010, [2000, 2005]), (2015, [2000, 2005, 2010])]
KEYS = ["asof_year", "country", "product"]


def product_code(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper().str.zfill(4)


def load_dataset() -> tuple[pd.DataFrame, list[str]]:
    """Recreate the XGBoost P3 baseline columns from as-of-only sources."""
    base_path = ROOT / "data/processed/model_features_v1.parquet"
    if not base_path.exists():
        raise FileNotFoundError(f"Required feature source missing: {base_path}")
    frame = pd.read_parquet(base_path)
    frame = frame.loc[frame.pathway.eq("new_emergence")].copy()
    frame["product"] = product_code(frame["product"])

    density_parts = [pd.read_parquet(ROOT / f"p2/data-p2/density/density_A{y}.parquet") for y in [2000, 2005, 2010, 2015]]
    density = pd.concat(density_parts, ignore_index=True)
    density["product"] = product_code(density["product"])
    frame = frame.merge(density, on=KEYS, how="left", validate="one_to_one")

    matrices = ROOT / "p2/data-p2/matrices"
    ubiquity_parts = []
    for year in [2000, 2005, 2010, 2015]:
        matrix = pd.read_parquet(matrices / f"matrix_A{year}.parquet")
        counts = matrix.sum(axis=0)
        ubiquity_parts.append(pd.DataFrame({"product": product_code(pd.Series(counts.index)), "asof_year": year, "f_ubiquity": counts.to_numpy()}))
    ubiquity = pd.concat(ubiquity_parts, ignore_index=True)
    frame = frame.merge(ubiquity, on=["product", "asof_year"], how="left", validate="many_to_one")

    trade_path = ROOT / "data/processed/trade_rca_v1.parquet"
    trade = pd.read_parquet(trade_path, columns=["product", "year", "export_value"])
    trade["product"] = product_code(trade["product"])
    world = trade.groupby(["year", "product"], observed=True).export_value.sum()
    growth_parts = []
    for year in [2000, 2005, 2010, 2015]:
        current_year, prior_year = year, year - 3
        if current_year not in world.index.get_level_values("year") or prior_year not in world.index.get_level_values("year"):
            raise ValueError(f"World export growth inputs missing for {prior_year} or {current_year}")
        products = frame.loc[frame.asof_year.eq(year), "product"].unique()
        current = world.xs(current_year, level="year").reindex(products, fill_value=0)
        prior = world.xs(prior_year, level="year").reindex(products, fill_value=0)
        growth_parts.append(pd.DataFrame({"product": products, "asof_year": year, "f_world_growth": np.log1p(current.to_numpy()) - np.log1p(prior.to_numpy())}))
    frame = frame.merge(pd.concat(growth_parts, ignore_index=True), on=["product", "asof_year"], how="left", validate="many_to_one")

    missing = frame[FEATURES].isna().sum()
    if missing.any():
        raise ValueError(f"Missing values in baseline feature inputs: {missing[missing.gt(0)].to_dict()}")
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate P3 country-year-product rows")
    if not (frame.target_year - frame.asof_year).eq(5).all():
        raise ValueError("P3 labels do not use the configured five-year horizon")
    return frame, sorted(frame["product"].unique())


def make_graph(year: int, products: list[str], top_k: int) -> torch.Tensor:
    """Symmetrize proximity, retain each node's strongest links, add self loops, normalize."""
    path = ROOT / f"p2/data-p2/proximity/proximity_A{year}.parquet"
    proximity = pd.read_parquet(path)
    proximity["product_i"] = product_code(proximity.product_i)
    proximity["product_j"] = product_code(proximity.product_j)
    index = {product: i for i, product in enumerate(products)}
    rows = proximity.product_i.map(index)
    cols = proximity.product_j.map(index)
    valid = rows.notna() & cols.notna() & proximity.phi.notna() & proximity.phi.gt(0)
    r, c = rows[valid].astype(int).to_numpy(), cols[valid].astype(int).to_numpy()
    w = proximity.loc[valid, "phi"].astype(float).to_numpy()
    n = len(products)
    dense = np.zeros((n, n), dtype=np.float32)
    np.maximum.at(dense, (r, c), w)
    dense = np.maximum(dense, dense.T)
    if top_k > 0 and top_k < n:
        keep = np.argpartition(dense, -top_k, axis=1)[:, -top_k:]
        mask = np.zeros_like(dense, dtype=bool)
        mask[np.arange(n)[:, None], keep] = True
        dense[~mask] = 0
        dense = np.maximum(dense, dense.T)
    dense[np.arange(n), np.arange(n)] = 1.0
    degree = dense.sum(axis=1).clip(min=1e-12)
    normalized = dense / np.sqrt(degree[:, None] * degree[None, :])
    rr, cc = np.nonzero(normalized)
    indices = torch.tensor(np.vstack([rr, cc]), dtype=torch.long)
    values = torch.tensor(normalized[rr, cc], dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, (n, n)).coalesce()


def prepare_groups(frame: pd.DataFrame, products: list[str], scaler: StandardScaler, fit: bool):
    by_key = {(int(y), str(c)): g.set_index("product") for (y, c), g in frame.groupby(["asof_year", "country"], sort=True)}
    if fit:
        scaler.fit(frame[FEATURES].astype(float))
    output = []
    product_index = {p: i for i, p in enumerate(products)}
    for (year, country), group in by_key.items():
        x = np.zeros((len(products), len(FEATURES)), dtype=np.float32)
        y = np.zeros(len(products), dtype=np.float32)
        mask = np.zeros(len(products), dtype=bool)
        ids = [product_index[p] for p in group.index if p in product_index]
        codes = [p for p in group.index if p in product_index]
        if not ids:
            continue
        x[ids] = scaler.transform(group.loc[codes, FEATURES].astype(float)).astype(np.float32)
        y[ids] = group.loc[codes, "label"].astype(np.float32).to_numpy()
        mask[ids] = True
        output.append({"year": year, "country": country, "x": torch.from_numpy(x), "y": torch.from_numpy(y), "mask": torch.from_numpy(mask), "rows": group.loc[codes].reset_index()})
    return output


def evaluate(rows: pd.DataFrame, name: str) -> dict:
    y = rows.label.astype(int).to_numpy()
    score = rows.score.astype(float).to_numpy()
    result = {"fold": name, "rows": len(rows), "positive_count": int(y.sum()),
              "ROC-AUC": roc_auc_score(y, score) if np.unique(y).size == 2 else np.nan,
              "PR-AUC": average_precision_score(y, score) if np.unique(y).size == 2 else np.nan}
    for k in (20,):
        p, recall, hits = [], [], []
        for _, group in rows.groupby("country", sort=True):
            ranked = group.sort_values("score", ascending=False, kind="mergesort")
            actual = ranked.label.astype(int).to_numpy()
            top = actual[:k]
            p.append(float(top.sum() / len(top)))
            hits.append(float(top.sum() > 0))
            if actual.sum():
                recall.append(float(top.sum() / actual.sum()))
        result[f"Precision@{k}"] = float(np.mean(p)) if p else np.nan
        result[f"Recall@{k}"] = float(np.mean(recall)) if recall else np.nan
        result[f"Hit@{k}"] = float(np.mean(hits)) if hits else np.nan
    return result


def model_name(args) -> str:
    return "no_graph" if getattr(args, "no_graph", False) else "gnn"


def train_fold(frame, products, graphs, test_year, train_years, args, device):
    train = frame.loc[frame.split.eq("train") & frame.asof_year.isin(train_years)].copy()
    if train.empty or train.label.nunique() < 2:
        raise ValueError(f"Insufficient two-class training rows for fold {test_year}")
    scaler = StandardScaler()
    train_groups = prepare_groups(train, products, scaler, fit=True)
    pos = int(train.label.sum())
    neg = len(train) - pos
    if pos == 0:
        raise ValueError(f"No positive training labels for fold {test_year}")
    model = ProductGCN(len(FEATURES), args.hidden_dim, args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=device)
    rng = random.Random(args.seed + test_year)
    batch_size = max(1, args.country_batch_size)
    print(f"Fold {test_year}: training years={train_years}; rows={len(train):,}; positives={pos:,}; pos_weight={neg/pos:.3f}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_groups)))
        rng.shuffle(order)
        losses = []
        for start in range(0, len(order), batch_size):
            optimizer.zero_grad(set_to_none=True)
            batch = order[start:start + batch_size]
            batch_loss = 0.0
            for idx in batch:
                group = train_groups[idx]
                x, y = group["x"].to(device), group["y"].to(device)
                mask = group["mask"].to(device)
                logits = model(x, None if args.no_graph else graphs[group["year"]].to(device))
                batch_loss = batch_loss + torch.nn.functional.binary_cross_entropy_with_logits(logits[mask], y[mask], pos_weight=pos_weight) / len(batch)
            batch_loss.backward()
            optimizer.step()
            losses.append(float(batch_loss.detach().cpu()))
        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            print(f"  epoch {epoch:03d}/{args.epochs}: loss={np.mean(losses):.5f}")

    test = frame.loc[frame.asof_year.eq(test_year)].copy()
    if test_year == 2005:
        test = test.loc[test.split.eq("train")]
    else:
        test = test.loc[test.split.isin(["test_india", "test_peer"])]
    test_groups = prepare_groups(test, products, scaler, fit=False)
    records = []
    model.eval()
    with torch.no_grad():
        for group in test_groups:
            logits = model(group["x"].to(device), None if args.no_graph else graphs[group["year"]].to(device))
            scores = torch.sigmoid(logits).cpu().numpy()
            subset = group["rows"].copy()
            subset["score"] = scores[[products.index(p) for p in subset["product"]]]
            records.append(subset)
    predictions = pd.concat(records, ignore_index=True)
    predictions["rank"] = predictions.groupby(["asof_year", "country"]).score.rank(method="first", ascending=False).astype(int)
    predictions["model"] = model_name(args)
    # Target-year RCA is attached only after scoring, for audit/evaluation output.
    target_rca = pd.read_parquet(ROOT / "data/processed/trade_rca_v1.parquet", columns=["country", "product", "year", "rca3"])
    target_rca["product"] = product_code(target_rca["product"])
    target_rca = target_rca.rename(columns={"year": "target_year", "rca3": "future_rca3"})
    predictions = predictions.merge(target_rca, on=["country", "product", "target_year"], how="left", validate="many_to_one")
    out_cols = ["asof_year", "target_year", "country", "product", "name", "score", "rank", "label", "split", "rca3_current", "future_rca3", "model"]
    predictions = predictions[out_cols]
    model_dir = ROOT / "outputs/gnn_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "feature_columns": FEATURES, "products": products, "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_, "asof_year": test_year, "training_years": train_years, "seed": args.seed}, model_dir / f"{'product_mlp' if args.no_graph else 'product_gcn'}_{test_year}.pt")
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--country-batch-size", type=int, default=16)
    parser.add_argument("--top-k-neighbors", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-graph", action="store_true",
                        help="Train the no-graph ablation; writes *_no_graph_v1 outputs instead of *_gnn_v1.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.country_batch_size < 1:
        parser.error("epochs and country batch size must be positive")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    device = torch.device(args.device)
    frame, products = load_dataset()
    print(f"P3 new-emergence rows={len(frame):,}; products={len(products):,}; features={FEATURES}")
    graphs = {year: make_graph(year, products, args.top_k_neighbors) for year in [2000, 2005, 2010, 2015]}
    predictions = []
    for test_year, train_years in FOLDS:
        predictions.append(train_fold(frame, products, graphs, test_year, train_years, args, device))
    pred = pd.concat(predictions, ignore_index=True)
    # Add contract-ready product naming and as-of RCA. Future outcome remains an evaluation field.
    if pred["product"].isna().any() or pred["score"].isna().any():
        raise ValueError("Prediction output has missing product codes or scores")
    metrics = []
    metrics.append(evaluate(pred.loc[pred.asof_year.eq(2005)], "validation_2005_train"))
    for year in [2010, 2015]:
        part = pred.loc[pred.asof_year.eq(year)]
        for subset_name, subset in [("all", part), ("india", part.loc[part.split.eq("test_india")]), ("peers", part.loc[part.split.eq("test_peer")])]:
            if len(subset):
                metrics.append(evaluate(subset, f"{year}_{subset_name}"))
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    name = model_name(args)
    pred.to_parquet(out / f"predictions_{name}_v1.parquet", index=False)
    metric_frame = pd.DataFrame(metrics)
    metric_frame.to_csv(out / f"metrics_{name}_v1.csv", index=False)
    metric_frame.to_parquet(out / f"metrics_{name}_v1.parquet", index=False)
    print(f"\n{name} metrics (country-macro @20; global ROC/PR AUC):")
    print(metric_frame.to_string(index=False))
    baseline_path = out / "metrics_xgboost_v1.csv"
    if baseline_path.exists():
        baseline = pd.read_csv(baseline_path)
        print("\nExisting XGBoost metrics (as saved; evaluator scope may differ from the GNN temporal folds):")
        print(baseline.to_string(index=False))
    print(f"\nSaved {out / f'predictions_{name}_v1.parquet'} ({len(pred):,} rows)")
    print(f"Saved {out / f'metrics_{name}_v1.csv'} and metrics_{name}_v1.parquet")
    print(f"Saved fold checkpoints under {out / 'gnn_models'}")


if __name__ == "__main__":
    main()
