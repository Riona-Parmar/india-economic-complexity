# Phase 1 results: no-graph neural network

This note summarizes the Phase 1 temporal comparison for teammates and gives a dashboard integration plan. The short version: **the no-graph neural network (NN) was the strongest of the three models on the combined 2005/2010/2015 results in this run.** The evidence supports testing it as the dashboard's primary ranking model, while retaining XGBoost as a comparison/fallback. It does not establish that neural networks will always win on future periods.

## What was evaluated

The task is the existing `new_emergence` label with the project's five-year horizon. For every validation as-of year, the models score products for the 164 countries with `split=train`. The training years precede the validation year:

| Validation as-of year | Training years | Validation rows | Positive labels |
|---|---|---:|---:|
| 2005 | 2000 | 117,713 | 2,205 |
| 2010 | 2000, 2005 | 106,471 | 1,136 |
| 2015 | 2000, 2005, 2010 | 99,437 | 850 |
| Combined | Fold-specific earlier years | 323,621 | 4,191 |

All three models were evaluated on the same observations with the same seven input columns:

`density`, `pci_current`, `rca3_current`, `rca3_change_3y`, `eci_current`, `f_ubiquity`, `f_world_growth`.

The graph NN and no-graph NN have the same small neural architecture, training procedure, weighted binary cross-entropy objective, temporal folds, and seeds (42–46). The graph NN uses year-specific weighted product proximity for message passing; the no-graph ablation removes that message passing and uses the same tabular features directly. Neural scaling is fit on training rows only. XGBoost uses those same seven columns and the project's temporal evaluation setup.

The completed 2005 predictions were reused and checked against the saved scores before the consolidated outputs were written. Missing fold/seed outputs were resumed or trained as needed; 2005 was not unnecessarily retrained.

## Results

Neural model metrics below use the mean score across five seeds before ranking. XGBoost is one model run. `Precision@20`, `Recall@20`, and `Hit@20` rank products within each country and as-of year, then macro-average by country. PR-AUC (average precision) and ROC-AUC are pooled over rows.

| Fold | Model | PR-AUC | Precision@20 | Recall@20 | Hit@20 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| 2005 | Graph GNN | 0.0315 | 0.0372 | 0.0700 | 0.4756 | 0.6516 |
|  | No-graph NN | **0.0383** | **0.0500** | **0.0857** | **0.5305** | **0.6546** |
|  | XGBoost | 0.0308 | 0.0366 | 0.0673 | 0.4512 | 0.6322 |
| 2010 | Graph GNN | 0.0251 | 0.0290 | 0.0818 | 0.3476 | 0.6669 |
|  | No-graph NN | **0.0272** | **0.0402** | **0.1196** | **0.4939** | **0.6693** |
|  | XGBoost | 0.0239 | 0.0284 | 0.0903 | 0.3354 | 0.6593 |
| 2015 | Graph GNN | 0.0214 | 0.0290 | 0.1293 | 0.3963 | **0.6987** |
|  | No-graph NN | **0.0226** | **0.0329** | **0.1326** | 0.3963 | 0.6969 |
|  | XGBoost | 0.0171 | 0.0247 | 0.0818 | 0.2988 | 0.6604 |
| Combined | Graph GNN | 0.0211 | 0.0317 | 0.0931 | 0.4065 | 0.6364 |
|  | No-graph NN | **0.0279** | **0.0411** | **0.1122** | **0.4736** | **0.6543** |
|  | XGBoost | 0.0225 | 0.0299 | 0.0796 | 0.3618 | 0.6198 |

The no-graph NN has the highest combined PR-AUC and top-20 metrics in this comparison. The country-paired bootstrap (1,000 resamples) supports the combined advantage over XGBoost:

| Combined comparison (A minus B) | Metric | Difference | Paired 95% CI |
|---|---|---:|---:|
| No-graph NN − XGBoost | PR-AUC | +0.00537 | [+0.00289, +0.00778] |
| No-graph NN − XGBoost | Precision@20 | +0.01118 | [+0.00650, +0.01626] |
| Graph GNN − XGBoost | PR-AUC | −0.00136 | [−0.00327, +0.00076] |
| Graph GNN − XGBoost | Precision@20 | +0.00183 | [−0.00264, +0.00671] |
| Graph GNN − No-graph NN | PR-AUC | −0.00673 | [−0.00865, −0.00466] |
| Graph GNN − No-graph NN | Precision@20 | −0.00935 | [−0.01402, −0.00457] |

Both no-graph vs XGBoost intervals are above zero overall. By contrast, the graph model's intervals versus XGBoost include zero, while the graph model is lower than the no-graph model on both metrics in the combined comparison. This suggests that the proximity message passing did not help under this feature set and setup; it does not prove that product relationships are never useful.

Fold-level results are not uniformly conclusive. For 2010, no-graph NN Precision@20 is above XGBoost in the bootstrap, but its PR-AUC interval includes zero. In 2015, no-graph NN is above XGBoost on both required metrics. Read the fold-specific intervals in the bootstrap CSV before making period-specific claims.

## Evaluation and interpretation notes

- The five seeds provide a basic check against initialization noise; the reported ranking is based on averaged scores. Individual seed results are in `outputs/phase1_seed_metrics.csv`.
- Bootstrap resampling is paired by country: each replicate samples the same countries for both compared models and keeps their fold observations together. It estimates uncertainty across these 164 countries, not uncertainty across all possible future time periods.
- The combined figure pools all three evaluation folds. It is useful as an aggregate comparison, but should not be interpreted as a guarantee for a future as-of year.
- This was a deliberately short Phase 1 run (three epochs per neural model/fold/seed), not an exhaustive architecture or hyperparameter search. The comparison establishes a useful candidate, not a final production model.
- The no-graph result is a neural tabular model; it should not be described as a GNN win. The graph GNN did not outperform the no-graph ablation here.

## Dashboard recommendations

1. **Use the no-graph NN as the candidate default ranking model**, subject to the project's normal model review. Keep XGBoost available as a benchmark/fallback, and label model version and as-of year in the UI or data export.
2. **Show the top 20 products per selected country and as-of year**, ordered by descending model score. Include product code/name, rank, score, and as-of year. Clearly label the score as a model score (or calibrated probability only after calibration has been validated); do not present it as certainty.
3. **Offer country and year filters** and an option to inspect beyond rank 20. Keep one row per country, product, model, and as-of year so rankings cannot accidentally mix countries or periods.
4. **Explain what “emergence” means** using the existing five-year `new_emergence` definition, and display the forecast/evaluation horizon. Avoid showing future RCA/export fields as predictors or rationale.
5. **Add a model comparison/quality view for internal users** with PR-AUC and Precision@20 as primary metrics, plus Recall@20, Hit@20, ROC-AUC, evaluation fold, sample counts, and confidence intervals. The published result should make clear that the graph model did not add value in this run.
6. **Add a “why recommended?” panel only when explanation support is available.** Start with transparent historical signals already in the seven-feature manifest; if adding per-product feature attribution later, validate that it is computed from as-of inputs and communicates association rather than causality.
7. **Monitor future performance and data availability.** Track realized five-year outcomes once they mature, coverage/missingness by country, Precision@20 and PR-AUC over time, and score/rank stability. Re-evaluate before replacing the selected model after meaningful input or label changes.

The existing dashboard prediction contract described in `src/README.md` is `asof_year`, `country`, `product`, `model`, and `score`; retain those fields when wiring in the candidate model. The Phase 1 consolidated predictions also include labels and evaluation fields for analysis. Do not expose validation labels or future outcome fields in live recommendations.

## Artifacts and reproduction

| Artifact | Purpose |
|---|---|
| `outputs/phase1_report.md` | Full fold/overall metrics and paired bootstrap results |
| `outputs/phase1_gnn_xgb_comparison.csv` / `.parquet` | Aggregated model comparison metrics |
| `outputs/phase1_seed_metrics.csv` | Per-seed and per-fold metrics |
| `outputs/phase1_bootstrap_results.csv` | Paired country-bootstrap intervals for every fold and combined results |
| `outputs/phase1_predictions.parquet` | Consolidated scored observations used in the comparison |
| `outputs/phase1_feature_manifest.json` | Feature list, source files, folds, seeds, and settings |
| `outputs/phase1_models/` | Saved model checkpoints and resumable prediction parts |
| `src/phase1_gnn_xgb_eval.py` | Evaluation/training implementation |
| `src/phase1_resume_folds.py` | Resume, consolidation, checks, and bootstrap implementation |

From the repository root, rerun/resume with:

```powershell
python src/phase1_resume_folds.py
```

The script reuses saved prediction parts/checkpoints where present. Running it will regenerate consolidated Phase 1 outputs, so archive those files first if you need to preserve a particular later revision.
