"""Create a compact country-service-year panel from the official WTO annual ZIP."""
from __future__ import annotations

import csv
import io
import shutil
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/raw/services/wto_services_annual_dataset.zip"
SOURCE_URL = "https://stats.wto.org/assets/UserGuide/services_annual_dataset.zip"
OUT_DIR = ROOT / "data/processed/services"
PANEL_PATH = OUT_DIR / "wto_services_panel.csv"
COVERAGE_PATH = OUT_DIR / "wto_services_coverage.csv"
REPORT_PATH = ROOT / "outputs/reports/wto_services_data_audit.md"

EXPORT_INDICATOR = "ITS_CS_AX6"
CLASSIFICATION = "BOP6"
WORLD_PARTNER_CODE = "000"
TOTAL_COMMERCIAL_CODE = "SOX"
SERVICE_CODES = ("SA", "SB", "SC", "SD", "SE", "SF", "SG", "SH", "SI", "SJ", "SK")
NON_COUNTRY_REPORTERS = {"CEM", "EEC"}
FIRST_YEAR, LAST_YEAR = 2005, 2025


def parse_value(raw: str) -> str:
    """Keep reported zeros and revisions distinct from empty values."""
    value = raw.strip()
    if not value:
        return ""
    number = float(value)
    return str(number)


def main() -> None:
    if not SOURCE.is_file():
        SOURCE.parent.mkdir(parents=True, exist_ok=True)
        partial = SOURCE.with_suffix(SOURCE.suffix + ".part")
        request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "IndiaServicesTradeResearch/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as target:
                shutil.copyfileobj(response, target, length=1024 * 1024)
            partial.replace(SOURCE)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    observations: dict[tuple[str, int, str], tuple[str, str, str, str]] = {}
    country_years: set[tuple[str, int]] = set()
    names: dict[str, str] = {}
    units: set[tuple[str, str]] = set()
    with zipfile.ZipFile(SOURCE) as archive:
        csv_entries = [entry for entry in archive.infolist() if entry.filename.lower().endswith(".csv")]
        if len(csv_entries) != 1:
            raise ValueError(f"Expected one WTO CSV in archive, found {len(csv_entries)}")
        with archive.open(csv_entries[0]) as binary:
            stream = io.TextIOWrapper(binary, encoding="cp1252", newline="")
            reader = csv.DictReader(stream)
            required = {"IndicatorCode", "ReporterCode", "ReporterISO3A", "PartnerCode",
                        "Partner", "ProductClassificationCode", "ProductCode", "Product",
                        "PeriodCode", "FrequencyCode", "UnitCode", "Unit", "Year",
                        "ValueFlagCode", "ValueFlag", "Value"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"WTO CSV schema differs; missing {sorted(required - set(reader.fieldnames or []))}")
            for row in reader:
                if (row["IndicatorCode"] != EXPORT_INDICATOR
                        or row["ProductClassificationCode"] != CLASSIFICATION
                        or row["PartnerCode"] != WORLD_PARTNER_CODE
                        or row["Partner"].strip().lower() != "world"
                        or row["PeriodCode"] != "A"
                        or row["FrequencyCode"] != "A"):
                    continue
                reporter_code = row["ReporterCode"].strip()
                country = row["ReporterISO3A"].strip().upper()
                if not reporter_code.isdigit() or len(country) != 3 or country in NON_COUNTRY_REPORTERS:
                    continue
                year = int(row["Year"])
                if not FIRST_YEAR <= year <= LAST_YEAR:
                    continue
                service = row["ProductCode"].strip()
                if service not in SERVICE_CODES and service != TOTAL_COMMERCIAL_CODE:
                    continue
                unit = (row["UnitCode"].strip(), row["Unit"].strip())
                units.add(unit)
                if unit != ("USM", "Million US dollar"):
                    raise ValueError(f"Unexpected unit for selected series: {unit}")
                names[service] = row["Product"].strip()
                value = parse_value(row["Value"])
                flag_code = row["ValueFlagCode"].strip()
                flag_name = row["ValueFlag"].strip()
                key = (country, year, service)
                if key in observations:
                    raise ValueError(f"Duplicate WTO reporter-year-service key: {key}")
                observations[key] = (value, flag_code, flag_name, row["Unit"].strip())
                country_years.add((country, year))

    expected_codes = set(SERVICE_CODES) | {TOTAL_COMMERCIAL_CODE}
    if not expected_codes.issubset(names):
        raise ValueError(f"Missing expected high-level EBOPS series: {sorted(expected_codes - set(names))}")

    with PANEL_PATH.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["country", "year", "service_code", "service_name", "export_value_million_usd",
                         "value_flag_code", "value_flag", "observed", "negative_export_flag",
                         "commercial_total_million_usd", "commercial_total_flag_code"])
        for country, year in sorted(country_years):
            total = observations.get((country, year, TOTAL_COMMERCIAL_CODE), ("", "", "", ""))
            for service in SERVICE_CODES:
                value, flag, flag_name, _ = observations.get((country, year, service), ("", "", "", ""))
                writer.writerow([country, year, service, names[service], value, flag, flag_name,
                                 int(bool(value)), int(bool(value) and float(value) < 0), total[0], total[1]])

    coverage: dict[tuple[int, str], Counter] = defaultdict(Counter)
    for (country, year, service), (value, flag, _, _) in observations.items():
        coverage[(year, service)]["reporter_rows"] += 1
        coverage[(year, service)]["observed_values"] += bool(value)
        coverage[(year, service)]["explicit_zero_values"] += bool(value) and float(value) == 0
        coverage[(year, service)]["estimated_values"] += flag == "E"
        coverage[(year, service)]["break_in_series_values"] += flag == "B"
        coverage[(year, service)]["negative_values"] += bool(value) and float(value) < 0
    with COVERAGE_PATH.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["year", "service_code", "service_name", "reporter_rows", "observed_values",
                         "explicit_zero_values", "estimated_values", "break_in_series_values", "negative_values"])
        for (year, service), counts in sorted(coverage.items()):
            writer.writerow([year, service, names[service], *[counts[k] for k in
                ("reporter_rows", "observed_values", "explicit_zero_values", "estimated_values", "break_in_series_values", "negative_values")]])

    per_year = Counter(year for _, year in country_years)
    complete_pairs = Counter()
    for country, year in country_years:
        values = [observations.get((country, year, service)) for service in SERVICE_CODES]
        total = observations.get((country, year, TOTAL_COMMERCIAL_CODE))
        if total and total[0] and all(value is not None and value[0] for value in values):
            complete_pairs[year] += 1
    lines = [
        "# WTO annual services data audit",
        "",
        "## Source and extraction",
        "",
        f"- Source: [WTO annual trade in services bulk dataset]({SOURCE_URL}).",
        f"- Archive: `{SOURCE.relative_to(ROOT).as_posix()}`; compressed size: {SOURCE.stat().st_size:,} bytes.",
        f"- Extracted series: `{EXPORT_INDICATOR}`, exports by sector and partner, partner World; classification `{CLASSIFICATION}` (EBOPS 2010).",
        f"- Period: {FIRST_YEAR}–{LAST_YEAR}; unit: million US dollars.",
        f"- Reporter-year coverage after excluding non-country aggregates: {len(country_years):,} pairs; service rows: {len(country_years) * len(SERVICE_CODES):,}.",
        "- Other BOP5/EBOPS 2002 records, imports, bilateral partners, the CEM and EEC regional reporters, and aggregate service totals are not model service categories.",
        "",
        "## Data handling",
        "",
        "The panel contains the 11 top-level service categories SA–SK and keeps `SOX` commercial-services totals as the RCA denominator. Lower-level EBOPS detail, memo rows, and parent totals are excluded to avoid double counting. Explicit zero and negative revision values are retained; blank or absent country-sector-year observations remain missing. WTO value flags are retained. Negative values must be treated as unavailable when calculating RCA shares. No P1/P2 files or goods data were changed.",
        "",
        "WTO releases annual commercial-services statistics by sector; its broader services trade definition includes modes that balance-of-payments data do not fully capture, particularly foreign-affiliate commercial presence. This panel therefore measures reported cross-border commercial-services exports, not every mode of services supply.",
        "",
        "## Reporter and sector coverage",
        "",
        "| Year | Reporter-year pairs | Complete 11-sector pairs with SOX total |",
        "|---:|---:|---:|",
    ]
    lines += [f"| {year} | {per_year[year]} | {complete_pairs[year]} |" for year in sorted(per_year)]
    lines += [
        "",
        "Full per-sector, per-year counts of reported values, explicit zeros, estimates, breaks in series, and negative revisions are in `data/processed/services/wto_services_coverage.csv`.",
        "",
        "## Important constraints before fitting a model",
        "",
        "- BOP6 coverage begins in 2005, unlike the goods panel's 1995 start; BOP5 records are not spliced into it.",
        "- Some 2025 observations may be preliminary or estimated; value flags are preserved for sensitivity checks.",
        "- Missing reports are not assumed to mean zero exports.",
        "- The 11 top-level categories are much coarser than the 1,243 HS4 goods. Services-specific eligibility, RCA history, label counts, and validation folds must be checked before claiming XGBoost is supported.",
        "",
        "## Generated files",
        "",
        f"- `{PANEL_PATH.relative_to(ROOT).as_posix()}` — normalized country-service-year panel.",
        f"- `{COVERAGE_PATH.relative_to(ROOT).as_posix()}` — observation and value-flag counts by year and service.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {PANEL_PATH}")
    print(f"Wrote {COVERAGE_PATH}")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
