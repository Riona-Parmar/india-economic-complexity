"""
Product GNN for future export competitiveness.

Expected inputs
---------------
features.csv:
  year,country,product_code,product_name,rca3,pci,density
  plus any other numeric features known at the prediction year.

labels.csv:
  year,country,product_code,label
  label = 1 if product reaches RCA >= 1 after five years, else 0.
  The year is the prediction/as-of year, NOT the future outcome year.

proximity.csv:
  Square product-product proximity matrix.
  First column contains product codes; remaining column names are product codes.

Example:
  python product_gnn.py --features features.csv --labels labels.csv \
      --proximity proximity.csv --train-years 2005,2010 --test-year 2015

Dependencies:
  pip install pandas numpy scikit-learn torch
"""

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score


# --------------------------- Reproducibility ---------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------- Graph utilities ---------------------------

def load_proximity(path: str):
    """Read a square proximity matrix with product codes as row/column labels."""
    matrix = pd.read_csv(path, index_col=0)
    matrix.index = matrix.index.astype(str)
    matrix.columns = matrix.columns.astype(str)

    # Keep only shared row/column codes and preserve row order.
    common = [c for c in matrix.index if c in matrix.columns]
    matrix = matrix.loc[common, common]
    matrix = matrix.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    matrix = matrix.to_numpy(dtype=np.float32)

    # Remove negative/invalid edge weights, symmetrize, and add self-loops.
    matrix = np.maximum(matrix, 0.0)
    matrix = (matrix + matrix.T) / 2.0
    np.fill_diagonal(matrix, 1.0)

    # Symmetric normalized adjacency: D^-1/2 (A + I) D^-1/2
    degree = matrix.sum(axis=1)
    degree[degree <= 0] = 1.0
    inv_sqrt = 1.0 / np.sqrt(degree)
    normalized = inv_sqrt[:, None] * matrix * inv_sqrt[None, :]
    return common, torch.tensor(normalized, dtype=torch.float32)


# --------------------------- Model ---------------------------

class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj):
        # Propagate neighboring node representations, then apply learned transform.
        return self.linear(adj @ x)


class ProductGCN(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, dropout=0.25):
        super().__init__()
        self.gcn1 = GCNLayer(input_dim, hidden_dim)
        self.gcn2 = GCNLayer(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, x, adj):
        x = torch.relu(self.gcn1(x, adj))
        x = self.dropout(x)
        x = torch.relu(self.gcn2(x, adj))
        x = self.dropout(x)
        return self.classifier(x).squeeze(-1)


# --------------------------- Data preparation ---------------------------

ID_COLS = {"year", "country", "product_code", "product_name", "name"}
LABEL_COLS = {
    "label", "target", "reached_rca", "reached_RCA>=1_after_5y",
    "future_rca", "future_rca3", "rca_after_5y"
}


def read_inputs(features_path, labels_path):
    features = pd.read_csv(features_path)
    labels = pd.read_csv(labels_path)

    # Normalize common label naming variants.
    label_candidates = [
        "label", "target", "reached_rca",
        "reached_RCA>=1_after_5y", "reached_RCA_ge_1_after_5y"
    ]
    label_col = next((c for c in label_candidates if c in labels.columns), None)
    if label_col is None:
        raise ValueError(
            "Could not find label column. Rename your outcome column to 'label'."
        )
    labels = labels.rename(columns={label_col: "label"})

    required_f = {"year", "country", "product_code"}
    required_l = {"year", "country", "product_code", "label"}
    if not required_f.issubset(features.columns):
        raise ValueError(f"features.csv must contain: {sorted(required_f)}")
    if not required_l.issubset(labels.columns):
        raise ValueError(f"labels.csv must contain: {sorted(required_l)}")

    for df in (features, labels):
        df["year"] = pd.to_numeric(df["year"], errors="raise").astype(int)
        df["country"] = df["country"].astype(str)
        df["product_code"] = df["product_code"].astype(str)

    labels["label"] = pd.to_numeric(labels["label"], errors="coerce")
    labels = labels.dropna(subset=["label"])
    labels["label"] = labels["label"].astype(int)
    labels = labels[labels["label"].isin([0, 1])]

    # Merge the observed five-year outcome onto the as-of-year feature row.
    merged = features.merge(
        labels[["year", "country", "product_code", "label"]],
        on=["year", "country", "product_code"],
        how="left"
    )
    return merged


def choose_feature_columns(df, explicit_columns=None):
    if explicit_columns:
        cols = [c.strip() for c in explicit_columns.split(",") if c.strip()]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Requested feature columns not found: {missing}")
        return cols

    # Automatically select numeric columns, excluding identifiers and targets.
    excluded = ID_COLS | LABEL_COLS
    cols = []
    for col in df.columns:
        if col in excluded:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    if not cols:
        raise ValueError(
            "No numeric features found. Pass --feature-cols rca3,pci,density "
            "using the exact names in your CSV."
        )
    print("Auto-selected numeric features:", cols)
    print("Review this list to ensure no future/outcome information is included.")
    return cols


def make_snapshot(df, year, country, product_codes, feature_cols, scaler, fit_scaler=False):
    """Build aligned node features, labels and metadata for one country-year graph."""
    subset = df[(df.year == year) & (df.country == country)].copy()
    subset = subset.drop_duplicates("product_code", keep="last")
    subset = subset.set_index("product_code")

    aligned = subset.reindex(product_codes)
    raw_x = aligned[feature_cols].apply(pd.to_numeric, errors="coerce")
    raw_x = raw_x.replace([np.inf, -np.inf], np.nan)

    if fit_scaler:
        # Fit only on rows from training years, never on the held-out test year.
        scaler.fit(raw_x.fillna(raw_x.median()).fillna(0.0))

    medians = raw_x.median().fillna(0.0)
    raw_x = raw_x.fillna(medians).fillna(0.0)
    x = scaler.transform(raw_x).astype(np.float32)

    y = aligned["label"].to_numpy(dtype=np.float32)
    known = np.isfinite(y)
    y = np.nan_to_num(y, nan=0.0)

    names = aligned["product_name"] if "product_name" in aligned.columns else pd.Series(index=aligned.index, dtype=object)
    rca_col = next((c for c in ["rca3", "RCA3", "rca", "RCA"] if c in aligned.columns), None)
    rca = aligned[rca_col].to_numpy() if rca_col else np.full(len(product_codes), np.nan)

    return (
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
        torch.tensor(known, dtype=torch.bool),
        names.fillna("").astype(str).to_numpy(),
        rca
    )


# --------------------------- Evaluation ---------------------------

def topk_metrics(frame, score_col="score", label_col="label", k=20):
    """Calculate mean precision/recall and hit rate at k over country groups."""
    precisions, recalls, hits = [], [], []
    for _, group in frame.groupby("country"):
        group = group.dropna(subset=[label_col]).sort_values(score_col, ascending=False)
        if group.empty:
            continue
        top = group.head(k)
        positives = int(group[label_col].sum())
        hits_k = int(top[label_col].sum())
        precisions.append(hits_k / max(len(top), 1))
        recalls.append(hits_k / max(positives, 1) if positives else 0.0)
        hits.append(float(hits_k > 0))
    return {
        f"P@{k}": float(np.mean(precisions)) if precisions else None,
        f"R@{k}": float(np.mean(recalls)) if recalls else None,
        f"Hit@{k}": float(np.mean(hits)) if hits else None,
        "country_groups": len(precisions)
    }


def evaluate_predictions(frame):
    known = frame.dropna(subset=["label"])
    metrics = {}
    if known["label"].nunique() == 2:
        metrics["ROC_AUC"] = float(roc_auc_score(known["label"], known["score"]))
        metrics["PR_AUC"] = float(average_precision_score(known["label"], known["score"]))
    else:
        metrics["ROC_AUC"] = None
        metrics["PR_AUC"] = None
    metrics.update(topk_metrics(known))
    return metrics


# --------------------------- Training ---------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--proximity", required=True)
    parser.add_argument("--train-years", default="2005,2010")
    parser.add_argument("--test-year", type=int, default=2015)
    parser.add_argument("--feature-cols", default=None,
                        help="Comma-separated explicit feature names; strongly recommended.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="product_gnn_output")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_years = [int(y.strip()) for y in args.train_years.split(",") if y.strip()]
    if args.test_year in train_years:
        raise ValueError("test-year must not appear in train-years.")

    df = read_inputs(args.features, args.labels)
    feature_cols = choose_feature_columns(df, args.feature_cols)
    product_codes, adj = load_proximity(args.proximity)
    adj = adj.to(device)

    # Only rows whose product exists in the proximity graph can be used.
    product_set = set(product_codes)
    df = df[df.product_code.isin(product_set)].copy()
    if df.empty:
        raise ValueError("No product codes in features match the proximity matrix.")

    countries = sorted(df["country"].unique())
    scaler = StandardScaler()
    # Fit scaler only on training-year feature rows.
    train_raw = df[df.year.isin(train_years)][feature_cols].apply(pd.to_numeric, errors="coerce")
    train_raw = train_raw.replace([np.inf, -np.inf], np.nan)
    train_raw = train_raw.fillna(train_raw.median()).fillna(0.0)
    scaler.fit(train_raw)

    # Prepare all country/year snapshots.
    snapshots = {}
    for year in sorted(set(train_years + [args.test_year])):
        for country in countries:
            x, y, known, names, rca = make_snapshot(
                df, year, country, product_codes, feature_cols, scaler, False
            )
            if known.any() or year == args.test_year:
                snapshots[(year, country)] = (x.to(device), y.to(device), known.to(device), names, rca)

    model = ProductGCN(
        input_dim=len(feature_cols),
        hidden_dim=args.hidden,
        dropout=args.dropout
    ).to(device)

    # Imbalance-aware loss calculated from training labels only.
    train_labels = []
    for year in train_years:
        for country in countries:
            snap = snapshots.get((year, country))
            if snap is not None:
                y, known = snap[1], snap[2]
                train_labels.extend(y[known].cpu().numpy().tolist())

    if not train_labels:
        raise ValueError("No labeled examples found for the requested training years.")
    positives = sum(train_labels)
    negatives = len(train_labels) - positives
    pos_weight = torch.tensor([negatives / max(positives, 1)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_state = None
    best_train_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, graph_count = 0.0, 0
        random.shuffle(countries)

        for year in train_years:
            for country in countries:
                snap = snapshots.get((year, country))
                if snap is None:
                    continue
                x, y, known = snap[0], snap[1], snap[2]
                if not known.any():
                    continue
                optimizer.zero_grad()
                logits = model(x, adj)
                loss = criterion(logits[known], y[known])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                total_loss += float(loss.item())
                graph_count += 1

        mean_loss = total_loss / max(graph_count, 1)
        if mean_loss < best_train_loss:
            best_train_loss = mean_loss
            best_state = copy.deepcopy(model.state_dict())

        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:03d}/{args.epochs} | train loss={mean_loss:.5f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    # Predict held-out year. Labels are only attached for retrospective evaluation.
    model.eval()
    rows = []
    with torch.no_grad():
        for country in countries:
            snap = snapshots.get((args.test_year, country))
            if snap is None:
                continue
            x, y, known, names, rca = snap
            logits = model(x, adj)
            scores = torch.sigmoid(logits).cpu().numpy()
            labels = y.cpu().numpy()
            known_np = known.cpu().numpy()

            for i, code in enumerate(product_codes):
                rows.append({
                    "asof_year": args.test_year,
                    "country": country,
                    "product_code": code,
                    "product_name": names[i],
                    "score": float(scores[i]),
                    "current_rca": float(rca[i]) if np.isfinite(rca[i]) else np.nan,
                    "label": float(labels[i]) if known_np[i] else np.nan
                })

    pred = pd.DataFrame(rows)
    if pred.empty:
        raise ValueError("No predictions produced for test year. Check year/country rows.")

    # Rank independently within each country, then export.
    pred["rank"] = pred.groupby("country")["score"].rank(
        method="first", ascending=False
    ).astype(int)
    pred = pred.sort_values(["country", "rank"])

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "product_gnn_predictions.csv"
    pred.to_csv(pred_path, index=False)

    metrics = evaluate_predictions(pred)
    with open(out / "product_gnn_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_columns": feature_cols,
        "train_years": train_years,
        "test_year": args.test_year,
        "product_codes": product_codes,
        "hidden_dim": args.hidden,
        "seed": args.seed
    }, out / "product_gnn.pt")

    print("\nTest metrics:")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved predictions: {pred_path}")
    print(f"Saved model: {out / 'product_gnn.pt'}")


if __name__ == "__main__":
    main()
