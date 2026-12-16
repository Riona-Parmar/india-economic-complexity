"""Phase 1: matched 164-country temporal evaluation of GNN, no-graph, XGBoost.

Run from the repository root: python -u src/phase1_gnn_xgb_eval.py
Defaults are chosen to finish within a short research run; all folds and seeds
are explicit in saved artifacts. This script does not overwrite other outputs.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from xgboost import XGBClassifier

import train_gnn as base

ROOT = base.ROOT
OUT = ROOT / "outputs"
PHASE = OUT / "phase1_models"
PARTS = PHASE / "prediction_parts"
FEATURES = list(base.FEATURES)
FOLDS = [(2005, [2000]), (2010, [2000, 2005]), (2015, [2000, 2005, 2010])]
SEEDS = [42, 43, 44, 45, 46]
BOOTSTRAPS = 1000


class Phase1Net(nn.Module):
    """Production GCN layer/head; no-graph mode removes only propagation."""

    def __init__(self, input_dim: int, hidden: int = 32, dropout: float = 0.2,
                 use_graph: bool = True):
        super().__init__()
        self.use_graph = use_graph
        self.project = nn.Linear(input_dim, hidden)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor | None = None):
        h = torch.sparse.mm(adjacency, x) if self.use_graph else x
        h = torch.relu(self.project(h))
        return self.classifier(self.dropout(h)).squeeze(-1)


def metrics(frame: pd.DataFrame) -> dict:
    y = frame.label.astype(int).to_numpy()
    score = frame.score.astype(float).to_numpy()
    res = {
        "rows": len(frame), "positive_count": int(y.sum()),
        "country_count": int(frame.country.nunique()),
        "ROC-AUC": roc_auc_score(y, score) if np.unique(y).size == 2 else np.nan,
        "PR-AUC": average_precision_score(y, score) if np.unique(y).size == 2 else np.nan,
    }
    p20, r20, hits = [], [], []
    for _, grp in frame.groupby(["country", "asof_year"], sort=True):
        grp = grp.sort_values("score", ascending=False, kind="mergesort")
        actual = grp.label.astype(int).to_numpy()
        top = actual[:20]
        p20.append(float(top.sum() / len(top)))
        hits.append(float(top.sum() > 0))
        if actual.sum():
            r20.append(float(top.sum() / actual.sum()))
    res["Precision@20"] = float(np.mean(p20)) if p20 else np.nan
    res["Recall@20"] = float(np.mean(r20)) if r20 else np.nan
    res["Hit@20"] = float(np.mean(hits)) if hits else np.nan
    return res


def train_neural(frame, products, graphs, year, train_years, seed, use_graph, device, epochs):
    train = frame.loc[frame.split.eq("train") & frame.asof_year.isin(train_years)].copy()
    val = frame.loc[frame.split.eq("train") & frame.asof_year.eq(year)].copy()
    if train.empty or train.label.nunique() != 2 or val.empty:
        raise ValueError(f"Bad fold {year}: train={len(train)} val={len(val)}")
    scaler = StandardScaler().fit(train[FEATURES].astype(float))
    train_groups = base.prepare_groups(train, products, scaler, fit=False)
    val_groups = base.prepare_groups(val, products, scaler, fit=False)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) if torch.cuda.is_available() else None
    np.random.seed(seed)
    random.seed(seed)
    model = Phase1Net(len(FEATURES), 32, 0.2, use_graph).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    pos = int(train.label.sum())
    pos_weight = torch.tensor([(len(train) - pos) / pos], dtype=torch.float32, device=device)
    rng = random.Random(seed + year)
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_groups)))
        rng.shuffle(order)
        losses = []
        for start in range(0, len(order), 16):
            batch = order[start:start + 16]
            optimizer.zero_grad(set_to_none=True)
            per_country = []
            for idx in batch:
                g = train_groups[idx]
                x, y, mask = g["x"].to(device), g["y"].to(device), g["mask"].to(device)
                adjacency = graphs[g["year"]].to(device) if use_graph else None
                logits = model(x, adjacency)
                per_country.append(nn.functional.binary_cross_entropy_with_logits(logits[mask], y[mask], pos_weight=pos_weight))
            loss = torch.stack(per_country).mean()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        print(f"      {('graph' if use_graph else 'no_graph')} seed={seed} epoch={epoch}/{epochs} loss={np.mean(losses):.4f}", flush=True)
    model.eval()
    outputs = []
    with torch.no_grad():
        for g in val_groups:
            adjacency = graphs[g["year"]].to(device) if use_graph else None
            score = torch.sigmoid(model(g["x"].to(device), adjacency)).cpu().numpy()
            rows = g["rows"].copy()
            rows["score"] = score[[products.index(p) for p in rows["product"]]]
            outputs.append(rows[["asof_year", "target_year", "country", "product", "label", "split", "score"]])
    pred = pd.concat(outputs, ignore_index=True)
    if pred.duplicated(base.KEYS).any() or pred.score.isna().any():
        raise ValueError("Invalid neural validation prediction keys/scores")
    name = "graph" if use_graph else "no_graph"
    ckpt_dir = PHASE / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "feature_columns": FEATURES,
                "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_,
                "seed": seed, "fold": year, "training_years": train_years,
                "use_graph": use_graph}, ckpt_dir / f"{name}_{year}_seed{seed}.pt")
    return pred


def train_xgb(frame, year, train_years):
    train = frame.loc[frame.split.eq("train") & frame.asof_year.isin(train_years)]
    val = frame.loc[frame.split.eq("train") & frame.asof_year.eq(year)]
    y = train.label.astype(int)
    weight = float((y.eq(0).sum()) / y.eq(1).sum())
    model = XGBClassifier(objective="binary:logistic", eval_metric="aucpr",
                          scale_pos_weight=weight, random_state=42, n_jobs=-1)
    model.fit(train[FEATURES], y)
    pred = val[["asof_year", "target_year", "country", "product", "label", "split"]].copy()
    pred["score"] = model.predict_proba(val[FEATURES])[:, 1]
    model.save_model(PHASE / "checkpoints" / f"xgboost_{year}.json")
    return pred


def bootstrap_stats(frame, metric_name, reps=BOOTSTRAPS, seed=20261216):
    """Country-cluster bootstrap; a sampled country carries all its fold rows."""
    rng = np.random.default_rng(seed)
    countries = np.asarray(sorted(frame.country.unique()))
    draws = []
    by_country = {c: frame.loc[frame.country.eq(c)].copy() for c in countries}
    for rep in range(reps):
        sampled = rng.choice(countries, size=len(countries), replace=True)
        chunks = []
        for j, country in enumerate(sampled):
            block = by_country[country].copy()
            block["_boot_country"] = j
            chunks.append(block)
        sample = pd.concat(chunks, ignore_index=True)
        if metric_name == "PR-AUC":
            y = sample.label.astype(int).to_numpy()
            draws.append(average_precision_score(y, sample.score.astype(float).to_numpy()) if np.unique(y).size == 2 else np.nan)
        elif metric_name == "Precision@20":
            vals = []
            for _, g in sample.groupby(["_boot_country", "asof_year"], sort=False):
                g = g.sort_values("score", ascending=False, kind="mergesort")
                yy = g.label.astype(int).to_numpy()[:20]
                vals.append(float(yy.sum() / len(yy)))
            draws.append(float(np.mean(vals)))
    return np.asarray(draws, dtype=float)


def paired_bootstrap(predictions, first, second, scope, reps=BOOTSTRAPS):
    left = predictions.loc[predictions.model.eq(first)]
    right = predictions.loc[predictions.model.eq(second)]
    if scope != "overall":
        left, right = left[left.asof_year.eq(int(scope))], right[right.asof_year.eq(int(scope))]
    keys = base.KEYS + ["label"]
    pair = left.merge(right, on=keys, suffixes=("_a", "_b"), validate="one_to_one")
    if len(pair) != len(left) or len(pair) != len(right):
        raise ValueError(f"Unpaired rows in bootstrap {first} vs {second} ({scope})")
    rows_a = pair[keys].copy(); rows_a["score"] = pair.score_a; rows_a["model"] = "a"
    rows_b = pair[keys].copy(); rows_b["score"] = pair.score_b; rows_b["model"] = "b"
    result = []
    for met in ["PR-AUC", "Precision@20"]:
        ma = metrics(rows_a)
        mb = metrics(rows_b)
        point = ma[met] - mb[met]
        # Shared country draw for both models. PR-AUC uses each sampled
        # country's multiplicity as row weights; country-year P@20 is computed
        # once then averaged with the same multiplicities.
        rng = np.random.default_rng(3401 + len(scope.__str__()) + (0 if met == "PR-AUC" else 17))
        countries = np.asarray(sorted(pair.country.unique()))
        cindex = {c:i for i,c in enumerate(countries)}
        row_country = pair.country.map(cindex).to_numpy()
        y = pair.label.astype(int).to_numpy()
        score_a = pair.score_a.to_numpy(dtype=float)
        score_b = pair.score_b.to_numpy(dtype=float)
        if met == "Precision@20":
            country_scores=[]
            for c in countries:
                crow=[]
                for yr in sorted(pair.asof_year.unique()):
                    g=pair.loc[pair.country.eq(c)&pair.asof_year.eq(yr)]
                    if g.empty: continue
                    vals=[]
                    for col in ["score_a","score_b"]:
                        q=g.sort_values(col,ascending=False,kind="mergesort")
                        yy=q.label.astype(int).to_numpy()[:20]
                        vals.append(float(yy.sum()/len(yy)))
                    crow.append(vals)
                country_scores.append(crow)
            country_scores=np.asarray(country_scores,dtype=float)
        paired = np.empty(reps,dtype=float)
        for _ in range(reps):
            sample_c = rng.choice(countries, size=len(countries), replace=True)
            counts=np.bincount([cindex[c] for c in sample_c],minlength=len(countries))
            row_weights=counts[row_country]
            if met=="PR-AUC":
                if np.unique(y[row_weights>0]).size<2:
                    paired[_]=np.nan
                else:
                    paired[_]=average_precision_score(y,score_a,sample_weight=row_weights)-average_precision_score(y,score_b,sample_weight=row_weights)
            else:
                diff=country_scores[:,:,0]-country_scores[:,:,1]
                paired[_]=float(np.sum(diff*counts[:,None])/(np.sum(counts)*diff.shape[1]))
        lo, hi = np.nanpercentile(paired,[2.5,97.5])
        result.append({"scope":scope,"model_a":first,"model_b":second,"metric":met,
                       "difference_a_minus_b":point,"ci95_low":float(lo),"ci95_high":float(hi),
                       "ci_excludes_zero":bool(lo>0 or hi<0),"bootstrap_reps":reps,
                       "countries":len(countries),"rows_per_model":len(left)})
    return result


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs",type=int,default=3)
    parser.add_argument("--bootstrap-reps",type=int,default=1000)
    parser.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda" if torch.cuda.is_available() else "cpu")
    args=parser.parse_args()
    global BOOTSTRAPS
    BOOTSTRAPS=args.bootstrap_reps
    targets=[OUT/f"phase1_{x}" for x in ["gnn_xgb_comparison.csv","gnn_xgb_comparison.parquet","no_graph_comparison.csv","bootstrap_results.csv","seed_metrics.csv","predictions.parquet","feature_manifest.json","report.md"]]
    exists=[str(x) for x in targets if x.exists()]
    if exists: raise FileExistsError(f"Refusing to overwrite Phase 1 result(s): {exists}")
    PHASE.mkdir(parents=True,exist_ok=True); PARTS.mkdir(parents=True,exist_ok=True); (PHASE/"checkpoints").mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(max(1,min(8,torch.get_num_threads())))
    device=torch.device(args.device)
    frame,products=base.load_dataset()
    train_country_count=frame.loc[frame.split.eq("train"),"country"].nunique()
    if train_country_count != 164: raise ValueError(f"Expected 164 train countries, found {train_country_count}")
    print(f"Features exactly matching XGBoost: {FEATURES}",flush=True)
    print(f"Rows={len(frame):,}; products={len(products)}; train countries={train_country_count}; folds={[y for y,_ in FOLDS]}; seeds={args.seeds}; epochs={args.epochs}",flush=True)
    graph_years=sorted({year for year,_ in FOLDS}|{train_year for _,years in FOLDS for train_year in years})
    graphs={y:base.make_graph(y,products,32) for y in graph_years}
    seed_metrics=[]; pred_parts=[]; xgb_parts=[]
    start_time=time.time()
    for year,train_years in FOLDS:
        val=frame.loc[frame.asof_year.eq(year)&frame.split.eq("train")]
        if val.country.nunique()!=164: raise ValueError(f"Fold {year} expected 164 validation countries; found {val.country.nunique()}")
        print(f"\nFOLD {year}: train rows={int(frame.split.eq('train').mul(frame.asof_year.isin(train_years)).sum()):,}; validation rows={len(val):,}; positives={int(val.label.sum()):,}; countries={val.country.nunique()}",flush=True)
        xp=train_xgb(frame,year,train_years)
        xp["model"]="xgboost"; xp["seed"]=42; xgb_parts.append(xp)
        for kind,use_graph in [("graph",True),("no_graph",False)]:
            for seed in args.seeds:
                print(f"  run {kind} fold={year} seed={seed}",flush=True)
                pred=train_neural(frame,products,graphs,year,train_years,seed,use_graph,device,args.epochs)
                pred["model"]=kind; pred["seed"]=seed
                pred_parts.append(pred)
                m=metrics(pred); m.update({"model":kind,"seed":seed,"fold":year,"training_years":",".join(map(str,train_years))})
                seed_metrics.append(m)
                pred.to_parquet(PARTS/f"{kind}_{year}_seed{seed}.parquet",index=False)
                print(f"    completed: PR-AUC={m['PR-AUC']:.5f}; P@20={m['Precision@20']:.5f}; rows={m['rows']:,}; positives={m['positive_count']:,}",flush=True)
        mx=metrics(xp); mx.update({"model":"xgboost","seed":42,"fold":year,"training_years":",".join(map(str,train_years))})
        seed_metrics.append(mx)
        xgb_parts[-1].to_parquet(PARTS/f"xgboost_{year}.parquet",index=False)
        print(f"  XGBoost completed: PR-AUC={mx['PR-AUC']:.5f}; P@20={mx['Precision@20']:.5f}",flush=True)

    seed_pred=pd.concat(pred_parts,ignore_index=True)
    xgb_pred=pd.concat(xgb_parts,ignore_index=True)
    # Average scores across seeds for each exactly matched validation row.
    averaged=[]
    for kind in ["graph","no_graph"]:
        p=seed_pred.loc[seed_pred.model.eq(kind)]
        keys=base.KEYS+ ["target_year","label","split"]
        ag=p.groupby(keys,as_index=False).score.mean()
        ag["model"]=kind; ag["seed_count"]=len(args.seeds); averaged.append(ag)
    xgb_pred=xgb_pred.drop(columns=["seed"]); averaged.append(xgb_pred)
    combined=pd.concat(averaged,ignore_index=True)
    seed_df=pd.DataFrame(seed_metrics)
    # Add per-seed overall metrics, retaining fold-level scores as well.
    for model_name in ["graph","no_graph"]:
        for seed in args.seeds:
            z=seed_pred.loc[seed_pred.model.eq(model_name)&seed_pred.seed.eq(seed)].copy()
            m=metrics(z); m.update({"model":model_name,"seed":seed,"fold":"overall","training_years":"temporal-folds"}); seed_metrics.append(m)
    for model_name in ["graph","no_graph","xgboost"]:
        z=combined.loc[combined.model.eq(model_name)]
        m=metrics(z); m.update({"model":model_name,"seed":"mean_prediction" if model_name!='xgboost' else 42,"fold":"overall","training_years":"temporal-folds"}); seed_metrics.append(m)
    seed_df=pd.DataFrame(seed_metrics)
    # Main comparison: averaged-score metrics by fold and overall; seed mean/std separately.
    cmp_rows=[]
    for model_name in ["graph","no_graph","xgboost"]:
        z=combined.loc[combined.model.eq(model_name)]
        for year in [2005,2010,2015]:
            q=z.loc[z.asof_year.eq(year)]; m=metrics(q); m.update({"model":model_name,"fold":year,"aggregation":"5_seed_score_mean" if model_name!='xgboost' else "single_model"}); cmp_rows.append(m)
        m=metrics(z); m.update({"model":model_name,"fold":"overall","aggregation":"5_seed_score_mean" if model_name!='xgboost' else "single_model"}); cmp_rows.append(m)
    cm=pd.DataFrame(cmp_rows)
    # Across-seed mean and standard deviation of metric values (each fold + overall).
    for model_name in ["graph","no_graph"]:
        z=seed_pred.loc[seed_pred.model.eq(model_name)]
        for fold in [2005,2010,2015,"overall"]:
            q=z if fold=="overall" else z.loc[z.asof_year.eq(fold)]
            per=[]
            for seed in args.seeds:
                m=metrics(q.loc[q.seed.eq(seed)]); per.append(m)
            for metric in ["ROC-AUC","PR-AUC","Precision@20","Recall@20","Hit@20"]:
                vals=[x[metric] for x in per]
                cm.loc[len(cm)]={"rows":len(q.drop_duplicates(base.KEYS)),"positive_count":int(q.drop_duplicates(base.KEYS).label.sum()),"country_count":164,"ROC-AUC":np.nan,"PR-AUC":np.nan,"Precision@20":np.nan,"Recall@20":np.nan,"Hit@20":np.nan,"model":model_name,"fold":fold,"aggregation":f"seed_mean_std:{metric}","seed_metric_mean":float(np.nanmean(vals)),"seed_metric_std":float(np.nanstd(vals,ddof=1))}
    cm.to_csv(OUT/"phase1_gnn_xgb_comparison.csv",index=False)
    cm.to_parquet(OUT/"phase1_gnn_xgb_comparison.parquet",index=False)
    no=cm.loc[cm.model.eq("no_graph")].copy(); no.to_csv(OUT/"phase1_no_graph_comparison.csv",index=False)
    seed_df.to_csv(OUT/"phase1_seed_metrics.csv",index=False)
    combined.to_parquet(OUT/"phase1_predictions.parquet",index=False)

    # Paired country-cluster bootstrap on identical country/product/fold keys.
    boot=[]
    for scope in ["overall",2005,2010,2015]:
        for a,b in [("graph","xgboost"),("no_graph","xgboost"),("graph","no_graph")]:
            boot.extend(paired_bootstrap(combined,a,b,scope,args.bootstrap_reps))
        print(f"Bootstrap completed for {scope}",flush=True)
    pd.DataFrame(boot).to_csv(OUT/"phase1_bootstrap_results.csv",index=False)
    manifest={"features":FEATURES,"feature_source":"data/processed/model_features_v1.parquet plus P2 density/matrix inputs assembled by src/train_gnn.py","graph_source":"p2/data-p2/proximity/proximity_A{2005,2010,2015}.parquet","labels":"pathway=new_emergence; existing five-year label","country_filter":"split=train; 164 countries per validation fold","folds":[{"validation_year":y,"training_years":tr} for y,tr in FOLDS],"seeds":args.seeds,"epochs":args.epochs,"architecture":"same one-layer ProductGCN dense head/capacity; no_graph removes only sparse message passing","loss":"training-only weighted BCE; positive weight=negatives/positives","scaling":"StandardScaler fit on training rows per fold and seed, applied to validation","excluded":["target-year fields","future RCA/export values","label-derived predictors"],"xgboost":"existing XGBClassifier defaults from experiment_temporal_validation.py, same seven features and folds","bootstrap_reps":args.bootstrap_reps}
    (OUT/"phase1_feature_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    overall=cm.loc[(cm.fold.astype(str).eq("overall"))&cm.aggregation.isin(["5_seed_score_mean","single_model"])].copy()
    lines=["# Phase 1: GNN vs XGBoost", "",f"- Neural epochs per fold/seed: {args.epochs}; seeds: {args.seeds}; bootstrap repetitions: {args.bootstrap_reps}.","- Validation uses all 164 train-split countries at 2005, 2010, and 2015. Training uses only earlier train-split years.","- The seven tabular feature columns are identical across models. Graph GNN uses the year-specific weighted proximity graph; no-graph removes message passing. Both neural models use the same network width, optimizer, weighted BCE, folds, scaler fit, and seeds.","- Metrics match the project temporal evaluator: pooled ROC-AUC/average-precision PR-AUC; top 20 per country-year; country-macro Precision@20, Recall@20 (countries with positives), and Hit@20.","", "## Overall metrics", "", overall.to_string(index=False), "", "## Stop rule", "", "See `phase1_bootstrap_results.csv`: a statistically supported graph improvement requires positive paired 95% intervals for both overall PR-AUC and Precision@20 versus XGBoost. The no-graph ablation is also compared to the graph model.","",f"Elapsed seconds: {time.time()-start_time:.1f}",""]
    (OUT/"phase1_report.md").write_text("\n".join(lines),encoding="utf-8")
    print("\nOVERALL COMPARISON\n",overall.to_string(index=False),flush=True)
    print(f"Phase 1 artifacts saved under outputs; elapsed {time.time()-start_time:.1f}s",flush=True)


if __name__ == "__main__":
    main()
