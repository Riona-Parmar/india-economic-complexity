# Phase 1: Complete temporal GNN evaluation

- All three temporal folds completed on identical validation rows from 164 countries. Existing 2005 seed predictions and metrics were checked before consolidation and were preserved exactly.
- Same seven features: density, pci_current, rca3_current, rca3_change_3y, eci_current, f_ubiquity, f_world_growth. XGBoost uses raw tabular values; both neural models scale using training rows only. Graph/no-graph neural models share architecture capacity, optimizer, weighted BCE, folds, and seeds 42–46.
- Metric definitions: pooled ROC-AUC and average precision; Precision@20/Recall@20/Hit@20 macro-averaged across countries, ranking within country and as-of year. Recall averages only countries with positives; Hit is fraction of countries with at least one top-20 positive.
- Five-seed GNN/no-graph values use averaged prediction scores; per-seed means and standard deviations are reported separately. Bootstrap uses 1,000 paired country-cluster resamples, sampling the same countries for both models and retaining each sampled country’s complete fold rows.

## Averaged-prediction fold and overall metrics

    rows  positive_count  country_count  ROC-AUC   PR-AUC  Precision@20  Recall@20   Hit@20    model    fold          aggregation                   status  seed_metric_mean  seed_metric_std
117713.0          2205.0          164.0 0.651638 0.031476      0.037195   0.070049 0.475610    graph    2005 five_seed_score_mean            complete_fold               NaN              NaN
106471.0          1136.0          164.0 0.666850 0.025144      0.028963   0.081773 0.347561    graph    2010 five_seed_score_mean            complete_fold               NaN              NaN
 99437.0           850.0          164.0 0.698729 0.021354      0.028963   0.129252 0.396341    graph    2015 five_seed_score_mean            complete_fold               NaN              NaN
323621.0          4191.0          164.0 0.636359 0.021127      0.031707   0.093125 0.406504    graph overall five_seed_score_mean all_three_folds_complete               NaN              NaN
117713.0          2205.0          164.0 0.654601 0.038256      0.050000   0.085676 0.530488 no_graph    2005 five_seed_score_mean            complete_fold               NaN              NaN
106471.0          1136.0          164.0 0.669270 0.027160      0.040244   0.119559 0.493902 no_graph    2010 five_seed_score_mean            complete_fold               NaN              NaN
 99437.0           850.0          164.0 0.696865 0.022612      0.032927   0.132620 0.396341 no_graph    2015 five_seed_score_mean            complete_fold               NaN              NaN
323621.0          4191.0          164.0 0.654268 0.027855      0.041057   0.112151 0.473577 no_graph overall five_seed_score_mean all_three_folds_complete               NaN              NaN
117713.0          2205.0          164.0 0.632230 0.030762      0.036585   0.067276 0.451220  xgboost    2005       single_xgboost            complete_fold               NaN              NaN
106471.0          1136.0          164.0 0.659264 0.023870      0.028354   0.090262 0.335366  xgboost    2010       single_xgboost            complete_fold               NaN              NaN
 99437.0           850.0          164.0 0.660446 0.017113      0.024695   0.081798 0.298780  xgboost    2015       single_xgboost            complete_fold               NaN              NaN
323621.0          4191.0          164.0 0.619808 0.022489      0.029878   0.079625 0.361789  xgboost overall       single_xgboost all_three_folds_complete               NaN              NaN

## Paired bootstrap confidence intervals

  scope  model_a  model_b       metric  difference_a_minus_b  ci95_low  ci95_high  ci_excludes_zero  bootstrap_reps  countries  rows_per_model  positive_ci
overall    graph  xgboost       PR-AUC             -0.001363 -0.003274   0.000757             False            1000        164          323621        False
overall    graph  xgboost Precision@20              0.001829 -0.002642   0.006707             False            1000        164          323621        False
overall no_graph  xgboost       PR-AUC              0.005365  0.002888   0.007777              True            1000        164          323621         True
overall no_graph  xgboost Precision@20              0.011179  0.006504   0.016260              True            1000        164          323621         True
overall    graph no_graph       PR-AUC             -0.006728 -0.008650  -0.004657              True            1000        164          323621        False
overall    graph no_graph Precision@20             -0.009350 -0.014024  -0.004573              True            1000        164          323621        False
   2005    graph  xgboost       PR-AUC              0.000714 -0.002675   0.004034             False            1000        164          117713        False
   2005    graph  xgboost Precision@20              0.000610 -0.007927   0.009756             False            1000        164          117713        False
   2005 no_graph  xgboost       PR-AUC              0.007494  0.003598   0.011628              True            1000        164          117713         True
   2005 no_graph  xgboost Precision@20              0.013415  0.003354   0.023788              True            1000        164          117713         True
   2005    graph no_graph       PR-AUC             -0.006780 -0.010175  -0.003803              True            1000        164          117713        False
   2005    graph no_graph Precision@20             -0.012805 -0.021951  -0.003651              True            1000        164          117713        False
   2010    graph  xgboost       PR-AUC              0.001274 -0.002973   0.005827             False            1000        164          106471        False
   2010    graph  xgboost Precision@20              0.000610 -0.007012   0.007317             False            1000        164          106471        False
   2010 no_graph  xgboost       PR-AUC              0.003290 -0.004024   0.008528             False            1000        164          106471        False
   2010 no_graph  xgboost Precision@20              0.011890  0.005183   0.018910              True            1000        164          106471         True
   2010    graph no_graph       PR-AUC             -0.002016 -0.008425   0.006258             False            1000        164          106471        False
   2010    graph no_graph Precision@20             -0.011280 -0.017988  -0.005480              True            1000        164          106471        False
   2015    graph  xgboost       PR-AUC              0.004241  0.000563   0.010289              True            1000        164           99437         True
   2015    graph  xgboost Precision@20              0.004268 -0.002439   0.011280             False            1000        164           99437        False
   2015 no_graph  xgboost       PR-AUC              0.005499  0.002312   0.009630              True            1000        164           99437         True
   2015 no_graph  xgboost Precision@20              0.008232  0.001829   0.014939              True            1000        164           99437         True
   2015    graph no_graph       PR-AUC             -0.001258 -0.005350   0.003593             False            1000        164           99437        False
   2015    graph no_graph Precision@20             -0.003963 -0.010671   0.002744             False            1000        164           99437        False

## Stop rule

Graph GNN statistically improves over XGBoost on both required overall metrics: False.
Graph GNN statistically improves over no-graph on both overall PR-AUC and Precision@20: False.
A positive result requires the paired 95% intervals to be wholly above zero for both overall PR-AUC and Precision@20. See the bootstrap CSV for the decisions.
