"""Resume Phase 1 folds from saved prediction chunks/checkpoints only."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import train_gnn as base
import phase1_gnn_xgb_eval as ph

ROOT=base.ROOT; OUT=ROOT/'outputs'; PHASE=OUT/'phase1_models'; PARTS=PHASE/'prediction_parts'; CKPT=PHASE/'checkpoints'
SEEDS=[42,43,44,45,46]; FOLDS=[(2005,[2000]),(2010,[2000,2005]),(2015,[2000,2005,2010])]
FEATURES=list(base.FEATURES)

def infer_neural(frame,products,graphs,year,seed,use_graph,device):
    name='graph' if use_graph else 'no_graph'; path=CKPT/f'{name}_{year}_seed{seed}.pt'
    state=torch.load(path,map_location='cpu',weights_only=False)
    net=ph.Phase1Net(len(FEATURES),32,.2,use_graph).to(device);net.load_state_dict(state['state_dict']);net.eval()
    scaler=StandardScaler();scaler.mean_=np.asarray(state['scaler_mean']);scaler.scale_=np.asarray(state['scaler_scale']);scaler.var_=scaler.scale_**2;scaler.n_features_in_=len(FEATURES);scaler.n_samples_seen_=1
    val=frame.loc[frame.split.eq('train')&frame.asof_year.eq(year)].copy()
    groups=base.prepare_groups(val,products,scaler,fit=False); out=[]
    with torch.no_grad():
        for g in groups:
            adj=graphs[g['year']].to(device) if use_graph else None
            scores=torch.sigmoid(net(g['x'].to(device),adj)).cpu().numpy()
            rows=g['rows'].copy();rows['score']=scores[[products.index(p) for p in rows['product']]]
            out.append(rows[['asof_year','target_year','country','product','label','split','score']])
    return pd.concat(out,ignore_index=True)

def infer_xgb(frame,year,train_years):
    path=CKPT/f'xgboost_{year}.json'
    if path.exists():
        model=XGBClassifier();model.load_model(path)
    else:
        # This fold has no saved valid model; train the exact existing temporal baseline once.
        model=None
    val=frame.loc[frame.split.eq('train')&frame.asof_year.eq(year)].copy()
    if model is None:
        model=ph.XGBClassifier(objective='binary:logistic',eval_metric='aucpr',
             scale_pos_weight=0,random_state=42,n_jobs=-1)
        tr=frame.loc[frame.split.eq('train')&frame.asof_year.isin(train_years)]
        y=tr.label.astype(int);model.set_params(scale_pos_weight=float(y.eq(0).sum()/y.eq(1).sum()))
        model.fit(tr[FEATURES],y);model.save_model(path)
    scores=model.predict_proba(val[FEATURES])[:,1]
    pred=val[['asof_year','target_year','country','product','label','split']].copy();pred['score']=scores
    return pred

def main():
    OUT.mkdir(exist_ok=True);PARTS.mkdir(parents=True,exist_ok=True);CKPT.mkdir(parents=True,exist_ok=True)
    t0=time.time();device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(max(1,min(8,torch.get_num_threads())))
    frame,products=base.load_dataset()
    if frame.loc[frame.split.eq('train'),'country'].nunique()!=164:raise ValueError('Expected 164 train countries')
    graph_years=sorted({y for y,_ in FOLDS}|{x for _,ys in FOLDS for x in ys})
    graphs={y:base.make_graph(y,products,32) for y in graph_years}
    # Complete missing parts only. Existing chunks/checkpoints are reused.
    for year,train_years in FOLDS:
        for model,use_graph in [('graph',True),('no_graph',False)]:
            for seed in SEEDS:
                part=PARTS/f'{model}_{year}_seed{seed}.parquet'
                if part.exists():
                    print(f'Reuse prediction {part.name}',flush=True);continue
                ckpt=CKPT/f'{model}_{year}_seed{seed}.pt'
                if ckpt.exists():
                    pred=infer_neural(frame,products,graphs,year,seed,use_graph,device);print(f'Infer saved checkpoint {ckpt.name}',flush=True)
                else:
                    print(f'Train missing {model} fold={year} seed={seed}',flush=True)
                    pred=ph.train_neural(frame,products,graphs,year,train_years,seed,use_graph,device,3)
                pred.to_parquet(part,index=False)
                print(f'Completed {model} {year} seed {seed}: {len(pred):,} rows; {int(pred.label.sum()):,} positives',flush=True)
        xp=PARTS/f'xgboost_{year}.parquet'
        if xp.exists():print(f'Reuse XGBoost prediction {xp.name}',flush=True)
        else:
            pred=infer_xgb(frame,year,train_years);pred.to_parquet(xp,index=False)
            print(f'Completed XGBoost {year}: {len(pred):,} rows; {int(pred.label.sum()):,} positives',flush=True)

    # Collect full five-seed predictions. Before rewriting consolidated files,
    # ensure the completed 2005 scores and metrics are exactly preserved.
    seed_frames=[];seed_metrics=[];xgb_frames=[]
    for year,_ in FOLDS:
        for model in ['graph','no_graph']:
            for seed in SEEDS:
                d=pd.read_parquet(PARTS/f'{model}_{year}_seed{seed}.parquet');d['model']=model;d['seed']=seed;seed_frames.append(d)
                m=ph.metrics(d);m.update({'model':model,'seed':seed,'fold':str(year),'status':'completed'});seed_metrics.append(m)
        d=pd.read_parquet(PARTS/f'xgboost_{year}.parquet');d['model']='xgboost';d['seed']=42;xgb_frames.append(d)
        m=ph.metrics(d);m.update({'model':'xgboost','seed':42,'fold':str(year),'status':'completed'});seed_metrics.append(m)
    raw=pd.concat(seed_frames+xgb_frames,ignore_index=True)
    average_frames=[]
    for model in ['graph','no_graph']:
        d=raw.loc[raw.model.eq(model)].groupby(['asof_year','target_year','country','product','label','split'],as_index=False).score.mean()
        d['model']=model;d['seed_count']=5;average_frames.append(d)
    average_frames.append(raw.loc[raw.model.eq('xgboost')].drop(columns='seed'))
    pred=pd.concat(average_frames,ignore_index=True)
    previous=pd.read_parquet(OUT/'phase1_predictions.parquet')
    for model in ['graph','no_graph','xgboost']:
        old=previous.loc[previous.model.eq(model)&previous.asof_year.eq(2005)].sort_values(base.KEYS).reset_index(drop=True)
        new=pred.loc[pred.model.eq(model)&pred.asof_year.eq(2005)].sort_values(base.KEYS).reset_index(drop=True)
        if len(old)!=len(new) or not old[base.KEYS].equals(new[base.KEYS]) or not np.array_equal(old.score.to_numpy(),new.score.to_numpy()):
            raise ValueError(f'Completed 2005 {model} predictions changed; refusing consolidation')
    comparison=[]
    for model in ['graph','no_graph','xgboost']:
        d=pred.loc[pred.model.eq(model)]
        for year in [2005,2010,2015]:
            q=d.loc[d.asof_year.eq(year)];m=ph.metrics(q);m.update({'model':model,'fold':str(year),'aggregation':'five_seed_score_mean' if model!='xgboost' else 'single_xgboost','status':'complete_fold'});comparison.append(m)
        m=ph.metrics(d);m.update({'model':model,'fold':'overall','aggregation':'five_seed_score_mean' if model!='xgboost' else 'single_xgboost','status':'all_three_folds_complete'});comparison.append(m)
    seed_df=pd.DataFrame(seed_metrics)
    # Per-seed overall summaries are calculated from that same seed's three folds.
    for model in ['graph','no_graph']:
        d=raw.loc[raw.model.eq(model)]
        for seed in SEEDS:
            q=d.loc[d.seed.eq(seed)];m=ph.metrics(q);m.update({'model':model,'seed':seed,'fold':'overall','status':'completed'});seed_metrics.append(m)
    for met in ['ROC-AUC','PR-AUC','Precision@20','Recall@20','Hit@20']:
        for model in ['graph','no_graph']:
            vals=[r[met] for r in seed_metrics if r['model']==model and r['fold']=='overall' and 'seed' in r]
            comparison.append({'model':model,'fold':'overall','aggregation':f'seed_mean_std:{met}','seed_metric_mean':float(np.mean(vals)),'seed_metric_std':float(np.std(vals,ddof=1)),'status':'five_seeds_complete'})
    cm=pd.DataFrame(comparison)
    # 2005 entries are computed from the same persisted seed chunks; invariant check above protects scores.
    cm.to_csv(OUT/'phase1_gnn_xgb_comparison.csv',index=False);cm.to_parquet(OUT/'phase1_gnn_xgb_comparison.parquet',index=False)
    cm.loc[cm.model.eq('no_graph')].to_csv(OUT/'phase1_no_graph_comparison.csv',index=False)
    seed_df=pd.DataFrame(seed_metrics);seed_df.to_csv(OUT/'phase1_seed_metrics.csv',index=False)
    pred.to_parquet(OUT/'phase1_predictions.parquet',index=False)
    # Paired country bootstrap: all folds plus each individual fold, shared country draws.
    boot=[]
    for scope in ['overall',2005,2010,2015]:
        for a,b in [('graph','xgboost'),('no_graph','xgboost'),('graph','no_graph')]:
            boot.extend(ph.paired_bootstrap(pred,a,b,scope,1000))
        print(f'Completed paired bootstrap {scope}',flush=True)
    bootdf=pd.DataFrame(boot);bootdf['positive_ci']=bootdf.ci95_low.gt(0);bootdf.to_csv(OUT/'phase1_bootstrap_results.csv',index=False)
    manifest={'features':FEATURES,'feature_files':['data/processed/model_features_v1.parquet','p2/data-p2/density/density_A{year}.parquet','p2/data-p2/matrices/matrix_A{year}.parquet','data/processed/trade_rca_v1.parquet'],'graph_file':'p2/data-p2/proximity/proximity_A{year}.parquet','country_split':'train only; 164 countries per validation fold','folds':[{'validation_year':y,'training_years':tr} for y,tr in FOLDS],'seeds':SEEDS,'epochs':3,'label':'existing new_emergence label with five-year horizon','features_equal_for_all_models':FEATURES,'scaler':'fit on training fold only for neural models','class_weight':'training negatives / positives','xgboost':'same XGBClassifier temporal validation defaults, seed 42','bootstrap_reps':1000,'completed':True}
    (OUT/'phase1_feature_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    # Stop rule and concise consolidated fold/overall results.
    overall=cm[(cm.fold=='overall')&cm.aggregation.isin(['five_seed_score_mean','single_xgboost'])]
    ci=bootdf[(bootdf.scope=='overall')&bootdf.metric.isin(['PR-AUC','Precision@20'])]
    gx=ci[(ci.model_a=='graph')&(ci.model_b=='xgboost')]
    rule=bool(len(gx)==2 and gx.ci95_low.gt(0).all())
    ng=ci[(ci.model_a=='graph')&(ci.model_b=='no_graph')]
    graph_value=bool(len(ng)==2 and ng.ci95_low.gt(0).all())
    text=['# Phase 1: Complete temporal GNN evaluation','', '- All three temporal folds completed on identical validation rows from 164 countries. Existing 2005 seed predictions and metrics were checked before consolidation and were preserved exactly.', '- Same seven features: '+', '.join(FEATURES)+'. XGBoost uses raw tabular values; both neural models scale using training rows only. Graph/no-graph neural models share architecture capacity, optimizer, weighted BCE, folds, and seeds 42–46.', '- Metric definitions: pooled ROC-AUC and average precision; Precision@20/Recall@20/Hit@20 macro-averaged across countries, ranking within country and as-of year. Recall averages only countries with positives; Hit is fraction of countries with at least one top-20 positive.', '- Five-seed GNN/no-graph values use averaged prediction scores; per-seed means and standard deviations are reported separately. Bootstrap uses 1,000 paired country-cluster resamples, sampling the same countries for both models and retaining each sampled country’s complete fold rows.', '', '## Averaged-prediction fold and overall metrics','',cm[cm.aggregation.isin(['five_seed_score_mean','single_xgboost'])].to_string(index=False),'','## Paired bootstrap confidence intervals','',bootdf.to_string(index=False),'','## Stop rule','',f"Graph GNN statistically improves over XGBoost on both required overall metrics: {rule}.",f"Graph GNN statistically improves over no-graph on both overall PR-AUC and Precision@20: {graph_value}.",'A positive result requires the paired 95% intervals to be wholly above zero for both overall PR-AUC and Precision@20. See the bootstrap CSV for the decisions.','']
    (OUT/'phase1_report.md').write_text('\n'.join(text),encoding='utf-8')
    print('Consolidation complete; 2005 scores preserved exactly; elapsed seconds',round(time.time()-t0,1),flush=True)
    print(cm[cm.aggregation.isin(['five_seed_score_mean','single_xgboost'])].to_string(index=False),flush=True)
    print(bootdf[(bootdf.scope=='overall')].to_string(index=False),flush=True)

if __name__=='__main__':main()
