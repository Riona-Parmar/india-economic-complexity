"""Build services-only RCA features and strict five-year emergence candidates."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data/processed/services/wto_services_panel.csv"
DATASET = ROOT / "data/processed/services/services_model_dataset.csv"
COUNTS = ROOT / "data/processed/services/services_label_feasibility.csv"
REPORT = ROOT / "outputs/reports/services_label_feasibility.md"
SERVICE_CODES = ("SA", "SB", "SC", "SD", "SE", "SF", "SG", "SH", "SI", "SJ", "SK")
HOLDOUT_COUNTRIES = {"IND", "BGD", "IDN", "MEX", "TUR", "VNM"}
ASOF_YEARS = (2010, 2015, 2020, 2025)
FIRST_RCA3_YEAR = 2007
LOW_RCA3 = 0.25
HIGH_RCA3 = 1.0
HORIZON = 5


def number(raw: str) -> float | None:
    return float(raw) if raw else None


def rolling_three_year(values: dict[tuple[str, int, str], float], countries: set[str]) -> dict[tuple[str, int, str], float]:
    output = {}
    for country in countries:
        for service in SERVICE_CODES:
            for year in range(2007, 2026):
                window = [values.get((country, year - lag, service)) for lag in (2, 1, 0)]
                if all(value is not None for value in window):
                    output[(country, year, service)] = sum(window) / 3
    return output


def rca_by_year(exports, totals, countries_by_year, reference_countries=None):
    result = {}
    world_service_totals = {}
    for year in range(2005, 2026):
        allowed = countries_by_year[year]
        if reference_countries is not None:
            allowed = allowed & reference_countries
        for service in SERVICE_CODES:
            valid = [country for country in allowed
                     if totals.get((country, year)) is not None
                     and totals[(country, year)] > 0
                     and exports.get((country, year, service)) is not None
                     and exports[(country, year, service)] >= 0]
            total_exports = sum(totals[(country, year)] for country in valid)
            service_exports = sum(exports[(country, year, service)] for country in valid)
            world_service_totals[(year, service)] = (service_exports, total_exports)
            if total_exports <= 0 or service_exports <= 0:
                continue
            service_share = service_exports / total_exports
            for country in countries_by_year[year]:
                country_total = totals.get((country, year))
                export_value = exports.get((country, year, service))
                if country_total is None or country_total <= 0 or export_value is None or export_value < 0:
                    continue
                result[(country, year, service)] = (export_value / country_total) / service_share
    return result, world_service_totals


def main() -> None:
    if not PANEL.is_file():
        raise FileNotFoundError(f"Run prepare_wto_services_data.py first: {PANEL}")
    exports = {}
    totals = {}
    service_names = {}
    value_flags = {}
    countries_by_year: dict[int, set[str]] = defaultdict(set)
    with PANEL.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            country, year, service = row["country"], int(row["year"]), row["service_code"]
            service_names[service] = row["service_name"]
            countries_by_year[year].add(country)
            if row["commercial_total_million_usd"]:
                totals[(country, year)] = number(row["commercial_total_million_usd"])
            if row["export_value_million_usd"]:
                exports[(country, year, service)] = number(row["export_value_million_usd"])
                value_flags[(country, year, service)] = row["value_flag_code"]

    all_countries = set().union(*countries_by_year.values())
    train_countries = all_countries - HOLDOUT_COUNTRIES
    rca_all, _ = rca_by_year(exports, totals, countries_by_year)
    rca_trainref, world_totals = rca_by_year(exports, totals, countries_by_year, train_countries)
    rca3_all = rolling_three_year(rca_all, all_countries)
    rca3_trainref = rolling_three_year(rca_trainref, all_countries)

    ubiquity = {}
    for year in range(2007, 2026):
        for service in SERVICE_CODES:
            ubiquity[(year, service)] = sum(
                rca3_trainref.get((country, year, service), 0) >= 1 for country in train_countries
            )

    rows = []
    train_counts = defaultdict(lambda: {"eligible_rows": 0, "positives": 0, "negatives": 0,
                                        "countries": set(), "service_categories": set()})
    for asof in ASOF_YEARS:
        target_year = asof + HORIZON
        for country in all_countries:
            for service in SERVICE_CODES:
                history = [rca3_all.get((country, year, service))
                           for year in range(FIRST_RCA3_YEAR, asof + 1)]
                if not history or any(value is None for value in history) or any(value >= LOW_RCA3 for value in history):
                    continue
                current_exports = exports.get((country, asof, service))
                current_total = totals.get((country, asof))
                if current_exports is None or current_exports < 0 or current_total is None or current_total <= 0:
                    continue
                label_available = target_year in range(2005, 2026)
                target_rca3 = rca3_all.get((country, target_year, service)) if label_available else None
                if label_available and target_rca3 is None:
                    continue
                label = int(target_rca3 >= HIGH_RCA3) if target_rca3 is not None else ""
                split = "holdout" if country in HOLDOUT_COUNTRIES else "train"
                current_rca = rca3_trainref.get((country, asof, service))
                lag1 = rca3_trainref.get((country, asof - 1, service))
                lag3 = rca3_trainref.get((country, asof - 3, service))
                prior_exports = exports.get((country, asof - 3, service))
                growth = None
                if prior_exports is not None and prior_exports >= 0:
                    growth = math.log1p(current_exports) - math.log1p(prior_exports)
                service_world_now = world_totals.get((asof, service), (None, None))[0]
                service_world_prior = world_totals.get((asof - 3, service), (None, None))[0]
                world_growth = None
                if service_world_now is not None and service_world_prior is not None and service_world_now >= 0 and service_world_prior >= 0:
                    world_growth = math.log1p(service_world_now) - math.log1p(service_world_prior)
                row = {
                    "asof_year": asof, "target_year": target_year, "country": country,
                    "service_code": service, "service_name": service_names[service], "split": split,
                    "label_available": int(label_available), "label": label,
                    "target_rca3_all_reporters": target_rca3 if target_rca3 is not None else "",
                    "target_value_flag": value_flags.get((country, target_year, service), "") if label_available else "",
                    "log_exports_current": math.log1p(current_exports),
                    "export_present_current": int(current_exports > 0),
                    "rca3_trainref_current": current_rca if current_rca is not None else "",
                    "rca3_trainref_lag1": lag1 if lag1 is not None else "",
                    "rca3_trainref_lag3": lag3 if lag3 is not None else "",
                    "rca3_trainref_change_3y": current_rca - lag3 if current_rca is not None and lag3 is not None else "",
                    "log_export_change_3y": growth if growth is not None else "",
                    "service_ubiquity_trainref": ubiquity.get((asof, service), ""),
                    "service_world_growth_3y": world_growth if world_growth is not None else "",
                }
                for code in SERVICE_CODES:
                    row[f"service_is_{code}"] = int(service == code)
                rows.append(row)
                if split == "train" and label_available:
                    group = train_counts[asof]
                    group["eligible_rows"] += 1
                    group["positives"] += label
                    group["negatives"] += 1 - label
                    group["countries"].add(country)
                    group["service_categories"].add(service)

    if not rows:
        raise ValueError("No eligible service candidates generated; review source coverage and RCA rules")
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with DATASET.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with COUNTS.open("w", newline="", encoding="utf-8") as target:
        fields = ["asof_year", "target_year", "eligible_train_rows", "positive_train_rows", "negative_train_rows",
                  "positive_rate", "countries", "service_categories"]
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for asof in ASOF_YEARS[:-1]:
            count = train_counts[asof]
            writer.writerow({"asof_year": asof, "target_year": asof + HORIZON,
                             "eligible_train_rows": count["eligible_rows"],
                             "positive_train_rows": count["positives"],
                             "negative_train_rows": count["negatives"],
                             "positive_rate": count["positives"] / count["eligible_rows"] if count["eligible_rows"] else "",
                             "countries": len(count["countries"]), "service_categories": len(count["service_categories"])})

    with COUNTS.open(newline="", encoding="utf-8") as source:
        counts_rows = list(csv.DictReader(source))
    report = [
        "# Services label feasibility audit", "",
        "## Candidate label and feature design", "",
        f"- Project-specific candidate label: require all observed annual all-reporter RCA3 values to remain below {LOW_RCA3} from {FIRST_RCA3_YEAR} through the as-of year; positive if target-year RCA3 reaches {HIGH_RCA3} after {HORIZON} years.",
        "- RCA3 is the trailing three-calendar-year arithmetic mean of annual RCA. All three annual values must be observed; missing data is not zero-filled.",
        "- Label RCA uses all WTO reporters with observed sector exports and SOX totals; missing reporter-sector values are excluded from that year-sector denominator.",
        "- Predictor RCA, service ubiquity, and world growth use the non-holdout reporter reference universe. This keeps India/peer contributions out of those features. The standard all-reporter RCA target remains the label definition.",
        "- The six India/peer countries are excluded from the train-count table and intended model-development rows. Their outcomes are not summarized here.",
        "- Predictor variables use only as-of or earlier annual data. 2025 rows are forecast candidates for 2030 and have no target label.",
        "",
        "## Training-country candidate counts", "",
        "| As-of | Target | Eligible rows | Positive | Negative | Positive rate | Countries | Service categories |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in counts_rows:
        report.append(f"| {row['asof_year']} | {row['target_year']} | {row['eligible_train_rows']} | {row['positive_train_rows']} | {row['negative_train_rows']} | {float(row['positive_rate']):.3%} | {row['countries']} | {row['service_categories']} |")
    report += [
        "",
        "## Decision", "",
        "There are only two labeled train-only temporal validation folds: train as-of 2010 and validate as-of 2015 (target 2020), then train as-of 2010+2015 and validate as-of 2020 (target 2025). The as-of-2025 rows target 2030 and have no labels yet, so they are forecast candidates rather than a validation fold. The positive counts are very small; an XGBoost run is exploratory and cannot support strong claims about generalization.",
        "",
        "See `data/processed/services/services_label_feasibility.csv` for the reproducible counts and `data/processed/services/services_model_dataset.csv` for the candidate rows.",
        "",
    ]
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {DATASET}")
    print(f"Wrote {COUNTS}")
    print(f"Wrote {REPORT}")
    for row in counts_rows:
        print(row)


if __name__ == "__main__":
    main()
