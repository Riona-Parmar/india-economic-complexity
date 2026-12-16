# Services label feasibility audit

## Candidate label and feature design

- Project-specific candidate label: require all observed annual all-reporter RCA3 values to remain below 0.25 from 2007 through the as-of year; positive if target-year RCA3 reaches 1.0 after 5 years.
- RCA3 is the trailing three-calendar-year arithmetic mean of annual RCA. All three annual values must be observed; missing data is not zero-filled.
- Label RCA uses all WTO reporters with observed sector exports and SOX totals; missing reporter-sector values are excluded from that year-sector denominator.
- Predictor RCA, service ubiquity, and world growth use the non-holdout reporter reference universe. This keeps India/peer contributions out of those features. The standard all-reporter RCA target remains the label definition.
- The six India/peer countries are excluded from the train-count table and intended model-development rows. Their outcomes are not summarized here.
- Predictor variables use only as-of or earlier annual data. 2025 rows are forecast candidates for 2030 and have no target label.

## Training-country candidate counts

| As-of | Target | Eligible rows | Positive | Negative | Positive rate | Countries | Service categories |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2010 | 2015 | 445 | 10 | 435 | 2.247% | 134 | 11 |
| 2015 | 2020 | 348 | 3 | 345 | 0.862% | 117 | 11 |
| 2020 | 2025 | 226 | 2 | 224 | 0.885% | 84 | 11 |

## Decision

There are only two labeled train-only temporal validation folds: train as-of 2010 and validate as-of 2015 (target 2020), then train as-of 2010+2015 and validate as-of 2020 (target 2025). The as-of-2025 rows target 2030 and have no labels yet, so they are forecast candidates rather than a validation fold. The positive counts are very small; an XGBoost run is exploratory and cannot support strong claims about generalization.

See `data/processed/services/services_label_feasibility.csv` for the reproducible counts and `data/processed/services/services_model_dataset.csv` for the candidate rows.
