# Exploratory services XGBoost experiment

## Scope

The experiment uses the official WTO BOP6 annual services series prepared by `prepare_wto_services_data.py` and `build_services_features_labels.py`. It uses 11 top-level EBOPS categories, strict five-year emergence labels, and non-holdout countries for model development. Predictor aggregates are calculated from the training-country reference universe; India and peers are excluded from fitting and model selection.

## Result limitations

Only two labeled temporal validation folds are possible with the current source: validation as-of 2015 (target 2020) and 2020 (target 2025). The training folds contain very few positive labels. Values for 2025 are target outcomes in the latter validation fold, so the 2025 as-of candidates are used only to produce unlabelled 2030 rankings. These results are exploratory and cannot establish reliable generalization or a production-ready model.

XGBoost parameters were fixed before fitting; there was no search. The sole baseline ranks by current train-reference RCA3. Precision@1/3/5 is reported because only 11 service categories are modeled. Precision is macro-averaged over training countries; recall is averaged over countries with at least one positive; PR-AUC, ROC-AUC, Brier, pooled Precision@K and Lift are pooled across validation rows. Ranking ties are resolved by ascending EBOPS code. Small fold positive counts make these metrics highly unstable; no bootstrap confidence intervals or significance claims are reported.

## Fold results

| Model | As-of | Target | Train positives | Validation positives | P@1 | P@3 | P@5 | R@3 | PR-AUC | ROC-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost_services | 2015 | 2020 | 10 | 3 | 0.000 | 0.009 | 0.005 | 1.000 | 0.037 | 0.829 | 0.062 |
| RCA3_trainref_persistence | 2015 | 2020 | 10 | 3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.009 | 0.158 | 0.017 |
| XGBoost_services | 2020 | 2025 | 13 | 2 | 0.012 | 0.004 | 0.006 | 0.500 | 0.047 | 0.721 | 0.026 |
| RCA3_trainref_persistence | 2020 | 2025 | 13 | 2 | 0.000 | 0.004 | 0.006 | 0.500 | 0.008 | 0.268 | 0.017 |

## Fold-average ranking metrics

| Model | P@1 macro | P@3 macro | P@5 macro | R@3 macro | PR-AUC pooled | ROC-AUC pooled |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost_services | 0.006 | 0.006 | 0.006 | 0.750 | 0.042 | 0.775 |
| RCA3_trainref_persistence | 0.000 | 0.002 | 0.003 | 0.250 | 0.008 | 0.213 |

Mean Brier score: XGBoost 0.044; RCA3 persistence 0.017. The baseline's lower score indicates better probability calibration on average, despite XGBoost's stronger ranking metrics.

## India 2030 ranked candidates

These are model scores, not validated outcomes. India is a country holdout and its labels were not used in model fitting or selection.

| Rank | EBOPS code | Service | Score |
|---:|---|---|---:|
| 1 | SH | Charges for the use of intellectual property n.i.e. | 0.0244 |

## Interpretation

Treat this as a working demonstration of the services-specific data and modeling pipeline. It is not comparable to goods-model performance: categories are coarser, labels are independently constructed, the observation window is shorter, and positive counts are very low. Do not describe any apparent model gain as robust. A stronger next step is to test the WTO-OECD BaTiS BPM6 series as a separate sensitivity source and compare whether its estimated/balanced completeness produces enough label examples without mixing classifications.

## Reproducibility

- Seed: 42; XGBoost version: 3.4.1.
- Fixed model settings: `{'objective': 'binary:logistic', 'eval_metric': 'aucpr', 'max_depth': 2, 'min_child_weight': 1, 'learning_rate': 0.05, 'n_estimators': 100, 'subsample': 1.0, 'colsample_bytree': 1.0, 'reg_lambda': 5.0, 'tree_method': 'hist', 'random_state': 42, 'n_jobs': 1}` with training-fold `scale_pos_weight`.
- No training or evaluation outcome includes India/peer holdout labels.
- Outputs are under `outputs/services/`; raw and processed services data are under ignored `data/raw/services/` and `data/processed/services/` folders.
