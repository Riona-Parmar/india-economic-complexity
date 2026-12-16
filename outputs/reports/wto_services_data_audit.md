# WTO annual services data audit

## Source and extraction

- Source: [WTO annual trade in services bulk dataset](https://stats.wto.org/assets/UserGuide/services_annual_dataset.zip).
- Archive: `data/raw/services/wto_services_annual_dataset.zip`; compressed size: 84,540,678 bytes.
- Extracted series: `ITS_CS_AX6`, exports by sector and partner, partner World; classification `BOP6` (EBOPS 2010).
- Period: 2005–2025; unit: million US dollars.
- Reporter-year coverage after excluding non-country aggregates: 4,136 pairs; service rows: 45,496.
- Other BOP5/EBOPS 2002 records, imports, bilateral partners, the CEM and EEC regional reporters, and aggregate service totals are not model service categories.

## Data handling

The panel contains the 11 top-level service categories SA–SK and keeps `SOX` commercial-services totals as the RCA denominator. Lower-level EBOPS detail, memo rows, and parent totals are excluded to avoid double counting. Explicit zero and negative revision values are retained; blank or absent country-sector-year observations remain missing. WTO value flags are retained. Negative values must be treated as unavailable when calculating RCA shares. No P1/P2 files or goods data were changed.

WTO releases annual commercial-services statistics by sector; its broader services trade definition includes modes that balance-of-payments data do not fully capture, particularly foreign-affiliate commercial presence. This panel therefore measures reported cross-border commercial-services exports, not every mode of services supply.

## Reporter and sector coverage

| Year | Reporter-year pairs | Complete 11-sector pairs with SOX total |
|---:|---:|---:|
| 2005 | 187 | 71 |
| 2006 | 191 | 77 |
| 2007 | 193 | 81 |
| 2008 | 195 | 92 |
| 2009 | 195 | 91 |
| 2010 | 197 | 96 |
| 2011 | 199 | 96 |
| 2012 | 198 | 100 |
| 2013 | 199 | 99 |
| 2014 | 201 | 107 |
| 2015 | 203 | 115 |
| 2016 | 203 | 125 |
| 2017 | 203 | 128 |
| 2018 | 202 | 129 |
| 2019 | 202 | 136 |
| 2020 | 201 | 141 |
| 2021 | 200 | 140 |
| 2022 | 196 | 140 |
| 2023 | 196 | 136 |
| 2024 | 192 | 128 |
| 2025 | 183 | 97 |

Full per-sector, per-year counts of reported values, explicit zeros, estimates, breaks in series, and negative revisions are in `data/processed/services/wto_services_coverage.csv`.

## Important constraints before fitting a model

- BOP6 coverage begins in 2005, unlike the goods panel's 1995 start; BOP5 records are not spliced into it.
- Some 2025 observations may be preliminary or estimated; value flags are preserved for sensitivity checks.
- Missing reports are not assumed to mean zero exports.
- The 11 top-level categories are much coarser than the 1,243 HS4 goods. Services-specific eligibility, RCA history, label counts, and validation folds must be checked before claiming XGBoost is supported.

## Generated files

- `data/processed/services/wto_services_panel.csv` — normalized country-service-year panel.
- `data/processed/services/wto_services_coverage.csv` — observation and value-flag counts by year and service.
