# Services XGBoost workstream

This is a separate P3 experiment. The existing goods pipeline uses HS92 and Atlas/product-space features; these services scripts use WTO EBOPS service categories and do not modify the goods dataset, goods labels, P1, or P2.

## Data source

The source is the WTO annual trade in services bulk file, specifically the BOP6/EBOPS 2010 annual export series with partner World. Regional aggregates CEM and EEC are excluded; reporter codes must be numeric and ISO3 country identifiers. The archive is downloaded by the preparation script when absent. It is about 81 MB compressed and is intentionally excluded from Git under `data/raw/services/`. Keep the WTO source and value flags intact; do not commit the downloaded raw archive.

The panel selects the 11 top-level EBOPS categories SA–SK, not overlapping lower-level items or totals. `SOX` commercial-services exports provide the denominator for national export shares. Explicit zero values are preserved, and absent or blank observations remain missing. Negative revisions are preserved in the panel but excluded when calculating RCA shares. Estimated and break-in-series flags are retained for analysis.

The annual commercial-services data do not represent every mode of services supply. In particular, balance-of-payments statistics do not fully measure foreign-affiliate commercial presence. The project should describe its target as reported cross-border commercial-services exports.

## Reproduce the current run

From the repository root, use the project environment:

```powershell
.\.venv\Scripts\python.exe src/services/prepare_wto_services_data.py
.\.venv\Scripts\python.exe src/services/build_services_features_labels.py
.\.venv\Scripts\python.exe src/services/train_services_xgboost.py
```

The first command streams the WTO ZIP and writes a compact CSV panel and coverage audit. The second derives labels and as-of features. The third runs a fixed XGBoost configuration and an RCA3 persistence baseline. The model comparison uses only rows whose country split is `train`; India and five peer countries remain holdouts. No hyperparameter search is performed.

## Label and feature rules

- Five-year target horizon; candidate as-of years 2010, 2015, and 2020; 2025 rows are unlabelled forecast candidates for 2030.
- Annual RCA is calculated from the country’s service export share divided by the sector share in a reporter universe with observed country-sector values and commercial totals.
- RCA3 is the mean of three consecutive observed annual RCA values. Missing values are never filled with zero.
- A candidate is eligible only if every observed all-reporter RCA3 from 2007 through its as-of year is below 0.25. The positive label is target-year RCA3 at least 1.
- The label RCA uses all reporters. Predictor RCA, service ubiquity, and world growth use non-holdout reporters as their reference universe. This keeps India/peer observations out of cross-country predictor aggregates; it also means predictor and target RCA denominators differ by design.
- Features use only the as-of year and earlier: export scale/presence, train-reference RCA3 and lags, export growth, service ubiquity, world service growth, and a one-hot EBOPS service code.

These thresholds are a services-specific experimental adaptation of project settings, not a claim that the goods threshold is standard for services. The strict history and sparse reporting produce very few positive labels.

## Current data and model findings

The WTO BOP6 source covers 2005–2025. The extracted panel contains 4,136 reporter-year pairs and 45,496 country-service rows. Only 71–143 reporters per year have all 11 categories and a commercial-services total. Training-country positives under the strict rule are 10 for target 2015, 3 for target 2020, and 2 for target 2025. The refreshed candidate sets contain 134, 117, and 84 training countries respectively.

Only two labeled temporal validations are possible: train on as-of 2010 and validate as-of 2015; then train on 2010 and 2015 and validate as-of 2020. Each validation fold has only 3 or 2 positives. Across the two folds, mean pooled PR-AUC was 0.042 for XGBoost versus 0.008 for the RCA3 persistence baseline; macro country Recall@3 averaged 0.750 versus 0.250, while macro Precision@3 averaged 0.006 versus 0.002. In the first fold XGBoost improved these rankings; in the second fold its Recall@3 matched the baseline. These results are too unstable for a reliable performance claim or a final recommended model. The 2025 as-of rows have no observed 2030 outcome and are forecasts only. The refreshed India 2030 candidate output has one eligible service category, which is a result of strict eligibility, not a complete assessment of all Indian services opportunities.

## Generated artifacts

Large and intermediate datasets under `data/raw/services/` and `data/processed/services/`, plus CSV/model artifacts under `outputs/services/`, are excluded by `.gitignore`. The compact reports under `outputs/reports/` are retained for review.

- `outputs/reports/wto_services_data_audit.md`
- `outputs/reports/services_label_feasibility.md`
- `outputs/reports/services_xgboost_report.md`
- `data/processed/services/wto_services_coverage.csv`
- `data/processed/services/services_label_feasibility.csv`

Before drawing stronger conclusions, test a separate BaTiS BPM6 vintage or another services source, document its estimated/balanced values, and check that it increases labeled positives without changing the stated task or mixing classifications. Then compare on genuinely separate time periods if more data become available.

