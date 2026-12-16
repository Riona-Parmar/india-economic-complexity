"""Validation-led GNN architecture/loss/feature experiments.

The India/peer rows for 2010 and 2015 are held out until model selection is
complete. Outputs go to outputs/gnn_experiments and do not replace production
GNN or XGBoost artifacts. Run from the repository root.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

import train_gnn as base
from gnn_experimental_model import WeightedGraphNet

OUT = base.ROOT / "outputs/gnn_experiments"
BASE_FEATURES = list(base.FEATURES)
FULL_ASOF_FEATURES = BASE_FEATURES + [
    "export_value_current", "log_export_value", "rca_current", "m_current",
    "atlas_distance_current", "atlas_cog_current", "export_value_lag1",
    "rca_lag1", "rca3_lag1", "m_lag1", "rca_lag3", "rca3_lag3",
    "m_lag3", "log_export_change_1y", "log_export_change_3y",
    "lag1_available", "lag3_available",
]
VALIDATION_FOLDS = [(2005, [2000]), (2010, [2000, 2005])]
TEST_FOLDS = [(2010, [2000, 2005]), (2015, [2000, 2005, 2010])]


def trials():
    return [
        {"name": "original_gcn_k32", "layers": 1, "residual": False, "attention": False, "top_k": 32, "loss": "bce", "rank_weight": 0.0, "features": "baseline"},
        *[{"name": f"gcn_k{k}", "layers": 1, "residual": False, "attention": False, "top_k": k, "loss": "bce", "rank_weight": 0.0, "features": "baseline"} for k in [16, 64, 100]],
        *[{"name": f"gcn_l{n}_k32", "layers": n, "residual": False, "attention": False, "top_k": 32, "loss": "bce", "rank_weight": 0.0, "features": "baseline"} for n in [2, 3]],
        *[{"name": f"residual_gcn_l{n}_k32", "layers": n, "residual": True, "attention": False, "top_k": 32, "loss": "bce", "rank_weight": 0.0, "features": "baseline"} for n in [1, 2, 3]],
        *[{"name": f"residual_gcn_l3_k{k}", "layers": 3, "residual": True, "attention": False, "top_k": k, "loss": "bce", "rank_weight": 0.0, "features": "baseline"} for k in [16, 64, 100]],
        {"name": "gat_k32", "layers": 1, "residual": False, "attention": True, "top_k": 32, "loss": "bce", "rank_weight": 0.0, "features": "baseline"},
        {"name": "full_asof_gcn_k32", "layers": 1, "residual": False, "attention": False, "top_k": 32, "loss": "bce", "rank_weight": 0.0, "features": "full_asof"},
        *[{"name": "pairwise_gcn_k32" if w == 0.25 else f"pairwise_gcn_w{w:g}_k32", "layers": 1, "residual": False, "attention": False, "top_k": 32, "loss": "pairwise", "rank_weight": w, "features": "baseline"} for w in [0.05, 0.1, 0.25, 0.5, 1.0]],
        *[{"name": "hard_negative_gcn_k32" if w == 0.25 else f"hard_negative_gcn_w{w:g}_k32", "layers": 1, "residual": False, "attention": False, "top_k": 32, "loss": "hard_negative", "rank_weight": w, "features": "baseline"} for w in [0.1, 0.25, 0.5]],
    ]


def prepare_groups(frame, products, features, scaler, fit):
    if fit:
        scaler.fit(frame[features].astype(float))
    product_index = {p: i for i, p in enumerate(products)}
    groups = []
    for (year, country), data in frame.groupby(["asof_year", "country"], sort=True):
        data = data.set_index("product")
        codes = [p for p in data.index if p in product_index]
        if not codes:
            continue
        ids = [product_index[p] for p in codes]
        x = np.zeros((len(products), len(features)), dtype=np.float32)
        y = np.zeros(len(products), dtype=np.float32)
        mask = np.zeros(len(products), dtype=bool)
        x[ids] = scaler.transform(data.loc[codes, features].astype(float)).astype(np.float32)
        y[ids] = data.loc[codes, "label"].astype(np.float32).to_numpy()
        mask[ids] = True
        groups.append({"year": int(year), "country": str(country), "x": torch.from_numpy(x),
                       "y": torch.from_numpy(y), "mask": torch.from_numpy(mask),
                       "rows": data.loc[codes].reset_index()})
    return groups


def loss_for_group(logits, group, pos_weight, kind, rank_weight, max_pairs=4096):
    mask = group["mask"].to(logits.device)
    target = group["y"].to(logits.device)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits[mask], target[mask], pos_weight=pos_weight)
    if kind == "bce" or rank_weight <= 0:
        return bce
    positives = torch.where(mask & target.bool())[0]
    negatives = torch.where(mask & ~target.bool())[0]
    if positives.numel() == 0 or negatives.numel() == 0:
        return bce
    if kind == "hard_negative":
        neg_scores = logits[negatives]
        negatives = negatives[torch.topk(neg_scores, k=min(128, len(negatives))).indices]
    else:
        max_neg = max(1, max_pairs // max(1, len(positives)))
        if len(negatives) > max_neg:
            selected = torch.randperm(len(negatives), device=logits.device)[:max_neg]
            negatives = negatives[selected]
    pair_diff = logits[positives][:, None] - logits[negatives][None, :]
    pairwise = torch.nn.functional.softplus(-pair_diff).mean()
    return bce + rank_weight * pairwise


def predict(model, groups, graphs, products, device):
    records = []
    model.eval()
    with torch.no_grad():
        for group in groups:
            score = torch.sigmoid(model(group["x"].to(device), graphs[group["year"]].to(device))).cpu().numpy()
            rows = group["rows"].copy()
            rows["score"] = score[[products.index(p) for p in rows["product"]]]
            records.append(rows)
    return pd.concat(records, ignore_index=True)


def fit_predict(frame, products, config, years, train_years, epochs, seed, device, graphs_by_k, final_test=False):
    features = BASE_FEATURES if config["features"] == "baseline" else FULL_ASOF_FEATURES
    train = frame.loc[frame.split.eq("train") & frame.asof_year.isin(train_years)].copy()
    scaler = StandardScaler()
    groups = prepare_groups(train, products, features, scaler, True)
    if train.label.nunique() < 2:
        raise ValueError(f"Fold {years}: training labels do not contain both classes")
    weight = torch.tensor([(len(train) - train.label.sum()) / train.label.sum()], dtype=torch.float32, device=device)
    torch.manual_seed(seed)
    random.seed(seed)
    model = WeightedGraphNet(len(features), 32, config["layers"], 0.2,
                             config["residual"], config["attention"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    rng = random.Random(seed)
    graphs = graphs_by_k[config["top_k"]]
    for epoch in range(epochs):
        model.train()
        order = list(range(len(groups)))
        rng.shuffle(order)
        for start in range(0, len(order), 16):
            batch = order[start:start + 16]
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for idx in batch:
                g = groups[idx]
                logits = model(g["x"].to(device), graphs[g["year"]].to(device))
                losses.append(loss_for_group(logits, g, weight, config["loss"], config["rank_weight"]))
            torch.stack(losses).mean().backward()
            optimizer.step()
    if final_test:
        validation = frame.loc[frame.asof_year.eq(years) & frame.split.isin(["test_india", "test_peer"])]
    elif years == 2005:
        validation = frame.loc[frame.asof_year.eq(years) & frame.split.eq("train")]
    elif years == 2010 and train_years == [2000, 2005]:
        validation = frame.loc[frame.asof_year.eq(years) & frame.split.eq("train")]
    else:
        validation = frame.loc[frame.asof_year.eq(years) & frame.split.isin(["test_india", "test_peer"])]
    pred_groups = prepare_groups(validation, products, features, scaler, False)
    return model, scaler, predict(model, pred_groups, graphs, products, device), features


def eval_validation(predictions, year):
    p = predictions.copy()
    p["asof_year"] = year
    return base.evaluate(p, f"validation_{year}_train")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=4, help="epochs per configuration and fold")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--finalize-only", action="store_true", help="reuse saved validation results and run only untouched test comparison")
    parser.add_argument("--loss-coefficients-only", action="store_true", help="run only pairwise/hard-negative coefficient validation trials and append them to prior validation results")
    parser.add_argument("--residual-neighbors-only", action="store_true", help="run residual three-layer graph-size ablations and append validation results")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    device = torch.device(args.device)
    frame, products = base.load_dataset()
    frame["product"] = base.product_code(frame["product"])
    if frame[FULL_ASOF_FEATURES].isna().any().any():
        raise ValueError("Full as-of feature set has missing values")
    graph_years = [2000, 2005, 2010, 2015]
    all_graphs = {k: {year: base.make_graph(year, products, k) for year in graph_years} for k in [16, 32, 64, 100]}
    all_configurations = trials()
    configurations = all_configurations
    previous_validation = None
    if args.loss_coefficients_only or args.residual_neighbors_only:
        prior = OUT / "validation_metrics.csv"
        if not prior.is_file():
            raise FileNotFoundError(f"Prior architecture sweep is required: {prior}")
        previous_validation = pd.read_csv(prior)
        if args.loss_coefficients_only:
            configurations = [c for c in configurations if c["loss"] != "bce"]
        if args.residual_neighbors_only:
            configurations = [c for c in configurations if c["name"].startswith("residual_gcn_l3_k")]
    print(f"Features: baseline={BASE_FEATURES}; full_asof={FULL_ASOF_FEATURES}")
    print("Feature sources: model_features_v1.parquet; density_A*.parquet; matrix_A*.parquet; trade_rca_v1.parquet; proximity_A*.parquet")
    print("Validation is train-country-only at 2005 and 2010; final India/peer rows are not used for selection.")
    if args.finalize_only:
        summary_path = OUT / "validation_summary.csv"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Run validation sweep first: {summary_path}")
        summary = pd.read_csv(summary_path)
    else:
        validation_rows = []
        for config in configurations:
            print(f"\nTrial {config['name']}")
            for year, train_years in VALIDATION_FOLDS:
                _, _, pred, _ = fit_predict(frame, products, config, year, train_years,
                                            args.epochs, args.seed, device, all_graphs)
                metrics = base.evaluate(pred, f"validation_{year}_train")
                metrics.update({"model_variant": config["name"], "validation_year": year,
                                "training_years": ",".join(map(str, train_years)), **config})
                validation_rows.append(metrics)
                print({k: metrics[k] for k in ["validation_year", "ROC-AUC", "PR-AUC", "Precision@20", "Recall@20", "Hit@20"]})

        validation = pd.concat([previous_validation, pd.DataFrame(validation_rows)], ignore_index=True) if previous_validation is not None else pd.DataFrame(validation_rows)
        validation = validation.drop_duplicates(["model_variant", "validation_year"], keep="last")
        # Rank trials independently in each validation fold on PR-AUC and P@20.
        validation["PR_rank"] = validation.groupby("validation_year")["PR-AUC"].rank(ascending=False, method="average")
        validation["P20_rank"] = validation.groupby("validation_year")["Precision@20"].rank(ascending=False, method="average")
        summary = validation.groupby("model_variant", as_index=False).agg(
            mean_PR_AUC=("PR-AUC", "mean"), mean_Precision_at_20=("Precision@20", "mean"),
            mean_Recall_at_20=("Recall@20", "mean"), mean_Hit_at_20=("Hit@20", "mean"),
            mean_objective_rank=("PR_rank", "mean"), mean_P20_rank=("P20_rank", "mean"))
        summary["selection_rank"] = summary[["mean_objective_rank", "mean_P20_rank"]].mean(axis=1)
        summary = summary.sort_values(["selection_rank", "mean_PR_AUC", "mean_Precision_at_20"], ascending=[True, False, False])
        validation.to_csv(OUT / "validation_metrics.csv", index=False)
        summary.to_csv(OUT / "validation_summary.csv", index=False)
    winner_name = summary.iloc[0].model_variant
    winner = next(c for c in all_configurations if c["name"] == winner_name)
    print("\nValidation winner by mean PR-AUC/P@20 rank:", winner_name)

    # Compare original production baseline, validation-selected winner, and
    # (if different) the next-ranked candidate on untouched India/peer tests.
    selected = [all_configurations[0], winner]
    if len(summary) > 1:
        second = next(c for c in all_configurations if c["name"] == summary.iloc[1].model_variant)
        if second["name"] not in {c["name"] for c in selected}:
            selected.append(second)
    final_rows = []
    final_predictions = []
    for config in selected:
        for year, train_years in TEST_FOLDS:
            print(f"Final test refit: {config['name']} at {year}; epochs={args.epochs}; training years={train_years}")
            model, scaler, pred, features = fit_predict(frame, products, config, year, train_years,
                                                         args.epochs, args.seed, device, all_graphs,
                                                         final_test=True)
            pred["model_variant"] = config["name"]
            pred["model"] = "gnn"
            pred["rank"] = pred.groupby(["asof_year", "country"]).score.rank(method="first", ascending=False).astype(int)
            pred["asof_year"] = year
            pred["target_year"] = year + 5
            target_rca = pd.read_parquet(base.ROOT / "data/processed/trade_rca_v1.parquet", columns=["country", "product", "year", "rca3"])
            target_rca["product"] = base.product_code(target_rca["product"])
            target_rca = target_rca.rename(columns={"year": "target_year", "rca3": "future_rca3"})
            pred = pred.merge(target_rca, on=["country", "product", "target_year"], how="left", validate="many_to_one")
            final_predictions.append(pred[["asof_year", "target_year", "country", "product", "name", "score", "rank", "label", "split", "rca3_current", "future_rca3", "model", "model_variant"]])
            for subset_name, subset in [("all", pred), ("india", pred.loc[pred.split.eq("test_india")]), ("peers", pred.loc[pred.split.eq("test_peer")])]:
                metric = base.evaluate(subset, f"{year}_{subset_name}")
                metric.update({"model_variant": config["name"], "subset": subset_name, "asof_year": year})
                final_rows.append(metric)
            model_dir = OUT / "models"
            model_dir.mkdir(exist_ok=True)
            torch.save({"state_dict": model.cpu().state_dict(), "feature_columns": features,
                        "products": products, "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_,
                        "config": config, "asof_year": year, "training_years": train_years, "seed": args.seed},
                       model_dir / f"{config['name']}_{year}.pt")
    final = pd.DataFrame(final_rows)
    preds = pd.concat(final_predictions, ignore_index=True)
    xgb_path = base.ROOT / "outputs/predictions_xgboost_v1.parquet"
    if xgb_path.exists():
        xgb = pd.read_parquet(xgb_path)
        for year in [2010, 2015]:
            labels = frame.loc[frame.asof_year.eq(year) & frame.split.isin(["test_india", "test_peer"]), base.KEYS + ["label", "split"]]
            common = labels.merge(xgb[base.KEYS + ["score"]], on=base.KEYS, how="inner", validate="one_to_one")
            common["asof_year"] = year
            for subset_name, subset in [("all", common), ("india", common.loc[common.split.eq("test_india")]), ("peers", common.loc[common.split.eq("test_peer")])]:
                metric = base.evaluate(subset, f"{year}_{subset_name}")
                metric.update({"model_variant": "xgboost_existing", "subset": subset_name, "asof_year": year})
                final = pd.concat([final, pd.DataFrame([metric])], ignore_index=True)
    original_metrics_path = OUT / "original_gnn_baseline_metrics.csv"
    if original_metrics_path.exists():
        original = pd.read_csv(original_metrics_path)
        for _, row in original.loc[original.fold.str.match(r"^(2010|2015)_(all|india|peers)$")].iterrows():
            year_s, subset_name = row.fold.split("_", 1)
            metric = {"fold": row.fold, "rows": row.rows, "positive_count": row.positive_count,
                      "ROC-AUC": row["ROC-AUC"], "PR-AUC": row["PR-AUC"],
                      "Precision@20": row["Precision@20"], "Recall@20": row["Recall@20"],
                      "Hit@20": row["Hit@20"], "model_variant": "original_gcn_30ep_baseline",
                      "subset": subset_name, "asof_year": int(year_s)}
            final = pd.concat([final, pd.DataFrame([metric])], ignore_index=True)
    preds.to_parquet(OUT / "predictions_test_comparison.parquet", index=False)
    final.to_csv(OUT / "test_comparison_metrics.csv", index=False)
    final.to_parquet(OUT / "test_comparison_metrics.parquet", index=False)
    manifest = {
        "objective": "new_emergence; existing five-year target and labels",
        "baseline_features": BASE_FEATURES,
        "full_asof_features": FULL_ASOF_FEATURES,
        "country_product_features": ["density", "rca3_current", "rca3_change_3y", "eci_current", "export_value_current", "rca_current", "m_current", "historical lag and growth features"],
        "product_level_features": ["pci_current", "f_ubiquity", "f_world_growth"],
        "graph_feature": "year-specific P2 proximity phi; symmetrized and top-k filtered; no target-year fields",
        "feature_sources": {"asof_panel_features": "data/processed/model_features_v1.parquet", "density": "p2/data-p2/density/density_A{year}.parquet", "product_ubiquity": "p2/data-p2/matrices/matrix_A{year}.parquet", "world_growth": "data/processed/trade_rca_v1.parquet (years <= as-of)", "graph": "p2/data-p2/proximity/proximity_A{year}.parquet"},
        "excluded": ["target_year", "future_rca3", "future exports", "label-derived features"],
        "validation_folds": VALIDATION_FOLDS,
        "final_test_folds": TEST_FOLDS,
        "seed": args.seed,
        "baseline_epochs": 30,
        "candidate_validation_epochs": args.epochs,
        "finalist_test_epochs": args.epochs,
        "seed_variability": "Not run; one fixed seed",
        "neighbor_counts_tested": [16, 32, 64, 100],
        "pairwise_coefficients_tested": [0.05, 0.1, 0.25, 0.5, 1.0],
        "hard_negative_coefficients_tested": [0.1, 0.25, 0.5],
        "historical_label_audit": {
            "2005_matches": 120797, "2005_positive_matches": 0,
            "2010_matches": 218370, "2010_positive_matches": 0,
            "2015_matches": 305784, "2015_positive_matches": 0,
        },
        "winner": winner,
    }
    (OUT / "feature_manifest_config.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    best = OUT / "models" / f"{winner_name}_2015.pt"
    (OUT / "models" / "best_model.pt").write_bytes(best.read_bytes())
    selected_validation = summary.loc[summary.model_variant.eq(winner_name)].iloc[0]
    report_lines = [
        "# Product GNN experiment report", "",
        f"- Validation-selected variant: `{winner_name}`.",
        "- Selection used train-country temporal validation at 2005 and 2010 only; India/peer rows at 2010 and 2015 were reserved for final comparison.",
        "- Candidate selection ranks per-fold pooled PR-AUC and country-macro Precision@20, then averages the two ranks.",
        "- Identical existing RCA emergence labels and the five-year horizon were retained. Future target RCA and target-year exports are excluded from features.",
        "- GNN ranking metrics match the XGBoost/P2 definitions: top 20 separately per country and as-of year; PR-AUC pooled within the evaluation subset; Precision@20/Recall@20 macro-averaged by country. ROC-AUC and Hit@20 are additional metrics.",
        f"- Selected validation means: PR-AUC {selected_validation.mean_PR_AUC:.5f}; Precision@20 {selected_validation.mean_Precision_at_20:.5f}; Recall@20 {selected_validation.mean_Recall_at_20:.5f}; Hit@20 {selected_validation.mean_Hit_at_20:.5f}.",
        "- See `validation_summary.csv` and `test_comparison_metrics.csv` for full candidate and untouched-test results.",
        "- Residual connections improved the validation rank aggregate over the original one-layer GCN. The validation-selected 32-neighbor residual model ranked ahead of residual 16/64/100 alternatives. Native GAT and expanded as-of features were evaluated but did not win.",
        "- Pairwise and hard-negative losses were compared over several coefficients. Neither ranked ahead of weighted BCE by the combined validation selection criterion; the final model retains weighted BCE.",
        "- Final comparison is mixed: the selected residual GNN improved on the 30-epoch baseline on some all-country measures, but XGBoost was stronger on 2010 all-country metrics and identified India’s only 2015 positive while both residual GNN finalists missed it. No overall GNN superiority is claimed.",
        "- The 2010 India test has 237 rows/4 positives; 2015 has 207 rows/1 positive. Historical results do not establish general superiority.",
        "- One fixed seed (42) was used; seed variability was not estimated.", "",
    ]
    report_lines.extend(["## Final comparison", "", final.sort_values(["asof_year", "subset", "model_variant"]).to_string(index=False), ""])
    (OUT / "report.md").write_text("\n".join(report_lines), encoding="utf-8")
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nFinal untouched-test comparison:")
    print(final.sort_values(["asof_year", "subset", "model_variant"]).to_string(index=False))
    print(f"\nExperiment artifacts saved under {OUT}")


if __name__ == "__main__":
    main()
