"""P5 Streamlit dashboard: India's product diversification opportunities.

Tabs: Overview, Opportunities, Product Space, RCA Explorer, Backtest,
Model Comparison, Trade News, Data checks. Styling lives in src/dashboard_ui.py.

Run from the repository root:
    streamlit run src/app.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import dashboard_ui as ui

try:  # P6 live trade-news panel (src/news_panel.py)
    from news_panel import render_news_tab, render_visible_news_panel
except ImportError:  # news extras (requests) not installed: the rest of the app still runs
    render_news_tab = render_visible_news_panel = None

ROOT = Path(__file__).resolve().parents[1]
INDIA = "IND"
SHAP_FEATURE_INFO = {
    "density": {
        "name": "Similarity to existing exports",
        "description": (
            "India already exports products with related capabilities, "
            "suggesting that it may be easier to diversify into this product."
        ),
    },
    "pci_current": {
        "name": "Product complexity",
        "description": (
            "The product's complexity contributes to its predicted export opportunity."
        ),
    },
    "rca3_current": {
        "name": "Existing export capability",
        "description": (
            "India's current export strength in this product contributes "
            "to the model's prediction."
        ),
    },
    "rca3_change_3y": {
        "name": "Recent export performance",
        "description": (
            "Changes in India's three-year average export competitiveness "
            "influence the predicted opportunity."
        ),
    },
    "eci_current": {
        "name": "Economic complexity",
        "description": (
            "India's current economic complexity contributes to the prediction."
        ),
    },
    "f_ubiquity": {
        "name": "Global export prevalence",
        "description": (
            "Reflects how widely this product is exported across countries."
        ),
    },
    "f_world_growth": {
        "name": "Global demand growth",
        "description": (
            "Captures the recent growth in worldwide exports of this product."
        ),
    },
}
# ---------------------------------------------------------------------------
# Data contract
# ---------------------------------------------------------------------------
# Each entry lists the contract path first, followed by any older file names
# currently in the repo. The first one that exists is loaded.
CONTRACT_FILES: dict[str, list[str]] = {
    "products": ["data/processed/products_v1.parquet"],
    "trade_rca": [
        "data/processed/trade_rca.parquet",
        "data/processed/trade_rca_v1.parquet",
    ],
    "metrics": [
        "outputs/metrics.parquet",
        "outputs/metrics_xgboost_v1.parquet",
    ],
    # Ground-truth outcomes for the backtest (P1 labels; NaN for forecast years).
    "labels": ["data/processed/labels_v1.parquet"],
}

# P4 interactive product space (Plotly figure saved with fig.write_html).
NETWORK_HTML = "outputs/network/product_space_2010_p3.html"

# SHAP explanations from src/explain_xgboost.py / src/combine_explanations.py.
EXPLANATION_FILES = [
    "outputs/india_final_explanations.csv",
    "outputs/india_shap_explanations.csv",
]
SHAP_FEATURE_NAMES = {
    "density": "Proximity density to India's current exports",
    "pci_current": "Product complexity (PCI)",
    "rca3_current": "India's current 3-yr RCA",
    "rca3_change_3y": "Change in India's 3-yr RCA over 3 years",
    "eci_current": "India's economic complexity (ECI)",
    "f_ubiquity": "Ubiquity (number of countries exporting it)",
    "f_world_growth": "World export growth of the product",
}

FORECAST_LABEL = "Forecast: no outcome yet"
BACKTEST_TOP_K = 20

# Predictions may be split across one file per model: outputs/predictions_*.parquet
PREDICTIONS_GLOB = "outputs/predictions_*.parquet"

PREDICTION_COLUMNS = ["asof_year", "country", "product", "model", "score"]
ALLOWED_MODELS = {"rca_persistence", "proximity", "xgboost", "gnn", "no_graph"}


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _read_parquet(path: str, filters: tuple | None = None) -> pd.DataFrame:
    return pd.read_parquet(path, filters=list(filters) if filters else None)


@st.cache_data(show_spinner=False)
def _read_parquets(paths: tuple[str, ...]) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def _resolve(candidates: list[str]) -> Path | None:
    for rel in candidates:
        path = ROOT / rel
        if path.is_file():
            return path
    return None


def load_contract_file(name: str, filters: tuple | None = None) -> pd.DataFrame | None:
    """Load one contract file; show a message and return None on failure.

    `filters` is passed to pyarrow as row filters (as a tuple so it can be cached).
    """
    candidates = CONTRACT_FILES[name]
    path = _resolve(candidates)
    if path is None:
        st.warning(
            f"Missing file for **{name}**: expected `{candidates[0]}`"
            + (
                f" (also checked {', '.join(f'`{c}`' for c in candidates[1:])})"
                if len(candidates) > 1
                else ""
            )
        )
        return None
    try:
        return _read_parquet(str(path), filters)
    except Exception as exc:  # corrupt file, missing parquet engine, etc.
        st.error(f"Could not read `{path.relative_to(ROOT).as_posix()}`: {exc}")
        return None


def load_predictions() -> pd.DataFrame | None:
    """Load and stack every outputs/predictions_*.parquet file."""
    paths = sorted(ROOT.glob(PREDICTIONS_GLOB))
    if not paths:
        st.warning(f"Missing file for **predictions**: no file matches `{PREDICTIONS_GLOB}`")
        return None
    try:
        return _read_parquets(tuple(str(p) for p in paths))
    except Exception as exc:
        names = ", ".join(f"`{p.relative_to(ROOT).as_posix()}`" for p in paths)
        st.error(f"Could not read predictions from {names}: {exc}")
        return None


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
def validate_predictions(df: pd.DataFrame) -> list[str]:
    """Return a list of contract violations; an empty list means the test passed."""
    errors: list[str] = []

    columns = list(df.columns)
    missing = [c for c in PREDICTION_COLUMNS if c not in columns]
    if missing:
        errors.append(f"Missing columns: {missing}")

    if "score" in df.columns:
        n_nan = int(df["score"].isna().sum())
        if n_nan:
            errors.append(f"`score` has {n_nan:,} NaN value(s)")

    if "model" in df.columns:
        unknown = sorted(set(df["model"].dropna().astype(str)) - ALLOWED_MODELS)
        if unknown:
            errors.append(
                f"Unknown model name(s): {unknown}; allowed: {sorted(ALLOWED_MODELS)}"
            )
        if df["model"].isna().any():
            errors.append("`model` has missing values")

    return errors


@st.cache_data(show_spinner=False)
def _read_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


@st.cache_data(show_spinner=False)
def _read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"product": str, "candidate_product": str})


def load_explanations() -> pd.DataFrame | None:
    """SHAP reasons as columns asof_year, product, probability, top_3_reasons (+ related)."""
    path = _resolve(EXPLANATION_FILES)
    if path is None:
        return None
    df = _read_csv(str(path)).rename(
        columns={"candidate_product": "product", "candidate_probability": "probability"}
    )
    df["product"] = df["product"].str.zfill(4)
    return df


# ---------------------------------------------------------------------------
# Shared helpers: outcomes, forecast years, backtest precision
# ---------------------------------------------------------------------------
def outcome_years(labels: pd.DataFrame | None) -> set[int] | None:
    """As-of years whose outcome is known (at least one non-null label).

    Returns None when labels are unavailable, meaning "unknown".
    """
    if labels is None:
        return None
    return set(labels.dropna(subset=["label"])["asof_year"].astype(int).unique())


def is_forecast(year: int, known: set[int] | None) -> bool:
    """A year is a forecast when labels exist but none of them has an outcome yet."""
    return known is not None and int(year) not in known


def year_label(year: int, known: set[int] | None) -> str:
    return f"{int(year)} · {FORECAST_LABEL}" if is_forecast(year, known) else str(int(year))


def fmt_ci(value: float, lo: float, hi: float) -> str:
    if pd.isna(value):
        return "—"
    if pd.isna(lo) or pd.isna(hi):
        return f"{value:.2f}"
    return f"{value:.2f} [{lo:.2f}–{hi:.2f}]"


def normalise_metrics(metrics: pd.DataFrame | None) -> pd.DataFrame | None:
    """Older metrics files have no `model` column; they were written for xgboost."""
    if metrics is None:
        return None
    if "model" not in metrics.columns:
        metrics = metrics.assign(model="xgboost")
    return metrics


def load_neural_metrics(model: str) -> pd.DataFrame | None:
    """Map src/train_gnn.py fold metrics (gnn or no_graph) to model/year/subset fields."""
    path = ROOT / f"outputs/metrics_{model}_v1.csv"
    if not path.is_file():
        return None
    metrics = pd.read_csv(path)
    if "fold" not in metrics.columns:
        raise ValueError(f"{model} metrics lack required fold column: {path}")
    parts = metrics["fold"].astype(str).str.extract(r"^(\d{4})_(all|india|peers)$")
    selected = parts[0].notna()
    metrics = metrics.loc[selected].copy()
    metrics["asof_year"] = parts.loc[selected, 0].astype(int).to_numpy()
    metrics["subset"] = parts.loc[selected, 1].to_numpy()
    metrics["model"] = model
    # Same definitions as the XGBoost metrics file: share of positives, and P@20 over it.
    if {"rows", "positive_count"} <= set(metrics.columns):
        metrics["base_rate"] = metrics["positive_count"] / metrics["rows"]
        metrics["lift"] = metrics["Precision@20"] / metrics["base_rate"]
    return metrics


def load_gnn_metrics() -> pd.DataFrame | None:
    """Kept for compatibility: GNN metrics only."""
    return load_neural_metrics("gnn")


def load_sector_trends() -> pd.DataFrame | None:
    """Optional recent sector export trends for enriching live trade news."""
    path = ROOT / "outputs" / "reports" / "india_sector_recent_trends.csv"
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def load_geo_features() -> pd.DataFrame | None:
    """Optional product-level geopolitical exposure scores for news context."""
    path = ROOT / "outputs" / "geopolitical_features.parquet"
    if not path.is_file():
        return None
    try:
        return _read_parquet(str(path))
    except Exception:
        return None


def backtest_precision(
    metrics: pd.DataFrame | None, model: str, year: int
) -> tuple[str, int | None]:
    """India Precision@20 (with 95% CI) for this model at `year`.

    For a forecast year (no metrics row), falls back to the latest earlier
    backtest year. Returns (formatted text, year used).
    """
    if metrics is None:
        return "—", None
    rows = metrics[
        (metrics["model"] == model)
        & (metrics["subset"] == "india")
        & (metrics["asof_year"] <= year)
    ].sort_values("asof_year")
    if rows.empty:
        return "—", None
    r = rows.iloc[-1]
    return (
        fmt_ci(r["Precision@20"], r.get("P20_CI_lo"), r.get("P20_CI_hi")),
        int(r["asof_year"]),
    )


def show_smoke_test(df: pd.DataFrame) -> bool:
    errors = validate_predictions(df)
    if errors:
        st.error(
            "Predictions smoke test failed:\n\n" + "\n".join(f"- {e}" for e in errors)
        )
        return False
    st.success(
        f"Predictions smoke test passed: {len(df):,} rows, "
        f"models {sorted(df['model'].unique())}."
    )
    return True



def parse_reasons(text: str) -> list[tuple[str, str, str, str]]:
    """
    Convert raw SHAP reasons into:
    (feature name, direction, friendly name, description).
    """
    out = []

    for part in str(text).split(";"):
        words = part.strip().rsplit(" ", 1)

        if len(words) != 2:
            continue

        feature, direction = words

        info = SHAP_FEATURE_INFO.get(
            feature,
            {
                "name": feature.replace("_", " ").title(),
                "description": "This feature contributes to the model's prediction.",
            },
        )

        out.append((
            feature,
            direction,
            info["name"],
            info["description"],
        ))

    return out


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
def build_backtest(
    predictions: pd.DataFrame,
    products: pd.DataFrame,
    labels: pd.DataFrame,
    india_rca: pd.DataFrame | None,
    model: str,
    year: int,
) -> pd.DataFrame:
    """Every India candidate for (model, year) with its model rank and actual outcome.

    Ranked by raw score, the way Precision@20 is computed in the P2 harness.
    `hit` = label 1: RCA3 rose from below 0.25 to ≥ 1 by the target year.
    """
    preds = predictions.loc[
        (predictions["model"] == model)
        & (predictions["asof_year"] == year)
        & (predictions["country"] == INDIA),
        ["product", "score"],
    ]
    outcome = labels.loc[labels["asof_year"] == year, ["product", "target_year", "label"]]
    df = (
        preds.merge(outcome, on="product", how="left", validate="one_to_one")
        .merge(products[["product", "name", "sector"]], on="product", how="left")
        .sort_values(["score", "product"], ascending=[False, True])
        .reset_index(drop=True)
    )
    df.insert(0, "rank", range(1, len(df) + 1))
    df["hit"] = df["label"].eq(1)

    df["rca3_target"] = float("nan")
    if india_rca is not None and df["target_year"].notna().any():
        target = int(df["target_year"].dropna().iloc[0])
        rca3 = india_rca.loc[india_rca["year"] == target].set_index("product")["rca3"]
        df["rca3_target"] = df["product"].map(rca3)
    return df


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------
def build_comparison(
    metrics: pd.DataFrame,
    predictions: pd.DataFrame | None,
    known_years: set[int] | None,
    subset: str,
) -> pd.DataFrame:
    """One row per model × as-of year; forecast years appear with no metrics."""
    m = metrics[metrics["subset"] == subset].copy()
    if predictions is not None:
        pairs = predictions[["model", "asof_year"]].drop_duplicates()
        m = pairs.merge(m, on=["model", "asof_year"], how="outer")
    m["status"] = [
        FORECAST_LABEL if is_forecast(y, known_years) else "Backtest" for y in m["asof_year"]
    ]
    m["P@20 [95% CI]"] = [
        fmt_ci(r["Precision@20"], r.get("P20_CI_lo"), r.get("P20_CI_hi")) for _, r in m.iterrows()
    ]
    m["PR-AUC [95% CI]"] = [
        fmt_ci(r["PR-AUC"], r.get("PRAUC_CI_lo"), r.get("PRAUC_CI_hi")) for _, r in m.iterrows()
    ]
    return m.sort_values(["asof_year", "model"]).reset_index(drop=True)



# ---------------------------------------------------------------------------
# Extra data for the upgraded UI
# ---------------------------------------------------------------------------
# P4 product-space layout (2010): node positions and proximity edges.
NETWORK_NODES = "outputs/network/network_A2010_nodes.parquet"
NETWORK_EDGES = "outputs/network/network_A2010_edges.parquet"
COMPETITIVE_RCA = 1.0  # 3-yr RCA at or above this = India exports it competitively (`m` in P1)
MODEL_ORDER = ["xgboost", "gnn", "no_graph", "proximity", "rca_persistence"]  # colour follows the model
MODEL_LABEL = {
    "xgboost": "XGBoost", "gnn": "Graph NN", "proximity": "Proximity density",
    "rca_persistence": "RCA persistence", "no_graph": "No-graph NN",
}
NAVY = "#0e3d7e"  # the one selected item


def model_color(model: str) -> str:
    i = MODEL_ORDER.index(model) if model in MODEL_ORDER else len(MODEL_ORDER)
    # Four validated slots; any further model is gray (never a cycled, repeated hue).
    return ui.SERIES[i] if i < len(ui.SERIES) else ui.TEXT_MUTED


def model_name(model: str) -> str:
    return MODEL_LABEL.get(model, model)


def load_network() -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    nodes_path, edges_path = ROOT / NETWORK_NODES, ROOT / NETWORK_EDGES
    if not (nodes_path.is_file() and edges_path.is_file()):
        return None, None
    try:
        return _read_parquet(str(nodes_path)), _read_parquet(str(edges_path))
    except Exception as exc:
        st.error(f"Could not read the product-space network: {exc}")
        return None, None


@st.cache_data(show_spinner=False)
def india_yearly(india_rca: pd.DataFrame) -> pd.DataFrame:
    """India per year: total exports, ECI and number of competitive products."""
    return (
        india_rca.assign(competitive=india_rca["rca3"] >= COMPETITIVE_RCA)
        .groupby("year")
        .agg(exports=("export_value", "sum"), eci=("eci", "first"),
             competitive=("competitive", "sum"))
        .reset_index()
    )


def neighbours(edges: pd.DataFrame, product: str) -> pd.DataFrame:
    """Every product linked to `product` in the product space, with its proximity phi."""
    a = edges.loc[edges["product_i"] == product, ["product_j", "phi"]].rename(
        columns={"product_j": "product"})
    b = edges.loc[edges["product_j"] == product, ["product_i", "phi"]].rename(
        columns={"product_i": "product"})
    return pd.concat([a, b], ignore_index=True).sort_values("phi", ascending=False)


def short(text: str, n: int = 46) -> str:
    text = str(text)
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def product_labels(df: pd.DataFrame) -> dict[str, str]:
    return dict(zip(df["product"], df["product"] + " · " + df["name"].fillna("(unnamed)")))


# ---------------------------------------------------------------------------
# Selection state shared by charts and tables
# ---------------------------------------------------------------------------
SEL = "selected_product"


def _first_point_product(event) -> str | None:
    points = (event or {}).get("selection", {}).get("points", []) if event else []
    for p in points:
        cd = p.get("customdata")
        if cd is None:
            continue
        return str(cd[0] if isinstance(cd, (list, tuple)) else cd)
    return None


def _on_chart_select(chart_key: str, target_key: str = SEL) -> None:
    product = _first_point_product(st.session_state.get(chart_key))
    if product:
        st.session_state[target_key] = product


def _on_table_select(table_key: str, rows_key: str) -> None:
    event = st.session_state.get(table_key) or {}
    rows = event.get("selection", {}).get("rows", [])
    products = st.session_state.get(rows_key, [])
    if rows and rows[0] < len(products):
        st.session_state[SEL] = products[rows[0]]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar(
    predictions: pd.DataFrame | None,
    products: pd.DataFrame | None,
    known_years: set[int] | None,
) -> dict:
    """Draw the sidebar controls and return the current selections."""
    sb = st.sidebar
    ui.sidebar_brand()
    sb.markdown("#### Filters")

    found = set(predictions["model"].dropna().unique()) if predictions is not None else set()
    # Fixed order (XGBoost first = default), then anything else alphabetically.
    models = [m for m in MODEL_ORDER if m in found] + sorted(found - set(MODEL_ORDER))
    model = sb.selectbox("Model", models, format_func=model_name, disabled=not models,
                         help="Which model's predictions to rank products by.")

    # Only offer years the chosen model actually has predictions for.
    years: list[int] = []
    if predictions is not None and model is not None:
        years = sorted(predictions.loc[(predictions["model"] == model)
                                       & (predictions["country"] == INDIA), "asof_year"].unique())
    year = sb.selectbox(
        "As-of year",
        years,
        index=len(years) - 1 if years else None,
        format_func=lambda y: year_label(y, known_years),
        disabled=not years,
        help="The model only sees data up to this year.",
    )

    sectors = sorted(products["sector"].dropna().unique()) if products is not None else []
    categories = sb.multiselect(
        "Product category",
        sectors,
        placeholder="All categories",
        disabled=not sectors,
    )

    top_n = sb.slider("Top-N products", min_value=5, max_value=200, value=20, step=5,
                      help="How many top-ranked products to show and highlight.")

    sb.divider()
    with sb.expander("📖 Glossary", expanded=False):
        for term, meaning in ui.GLOSSARY.items():
            st.markdown(f"**{term}**: {meaning}")
    with sb.expander("🧭 How to use", expanded=False):
        st.markdown(
            "1. Pick a **model** and **as-of year**.\n"
            "2. **Opportunities**: click any bar, dot or row to open a product.\n"
            "3. **Product space**: click a node to see its neighbours.\n"
            "4. **Backtest**: check how past predictions turned out."
        )
    sb.caption("Data: P1 trade & RCA (1995–2024) · Models: P3/P4 · Dashboard: P5")

    return {"model": model, "year": year, "categories": categories, "top_n": int(top_n)}


# What the `score` column means for each model, shown as the Feasibility tooltip.
SCORE_MEANING = {
    "xgboost": "predicted probability that India develops RCA in this product",
    "gnn": "predicted probability that the product reaches the project's RCA target",
    "proximity": "proximity density: how close the product is to India's current export basket",
    "rca_persistence": "India's current 3-year average RCA in the product",
    "no_graph": "predicted probability from the same network as the GNN, without product-space links",
}


def pci_percentiles(products: pd.DataFrame) -> pd.Series:
    """PCI percentile (0–1) of each product among *all* products in products_v1.

    Computed on the full catalogue, so a product's percentile doesn't change
    when the sector filter changes.
    """
    return products.set_index("product")["pci_latest"].rank(pct=True)


def build_ranking(
    predictions: pd.DataFrame,
    products: pd.DataFrame,
    model: str,
    year: int,
    sectors: list[str],
    top_n: int,
) -> pd.DataFrame:
    """India's top-N products for one model and as-of year, ranked by rank_score.

    rank_score = score (feasibility) × PCI percentile.
    Names, sectors and PCI come only from products_v1.
    """
    preds = predictions.loc[
        (predictions["model"] == model)
        & (predictions["asof_year"] == year)
        & (predictions["country"] == INDIA),
        ["product", "score"],
    ]

    catalog = products[["product", "name", "sector", "pci_latest"]].copy()
    catalog["pci_pct"] = catalog["product"].map(pci_percentiles(products))

    ranked = preds.merge(catalog, on="product", how="left", validate="one_to_one")
    if sectors:
        ranked = ranked[ranked["sector"].isin(sectors)]

    ranked["rank_score"] = ranked["score"] * ranked["pci_pct"]
    ranked = (
        ranked.sort_values(["rank_score", "product"], ascending=[False, True])
        .head(top_n)
        .reset_index(drop=True)
    )
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    # Placeholder: Atlas complexity outlook gain, to be filled for the forecast year only.
    ranked["atlas_cog"] = float("nan")

    return ranked[
        ["rank", "product", "name", "sector", "pci_latest",
         "score", "pci_pct", "rank_score", "atlas_cog"]
    ]


def backtest_p20_column(model: str, used_year: int | None):
    return st.column_config.TextColumn(
        "Backtest P@20 [95% CI]",
        help=(
            f"How often {model}'s top-20 for India was right in the {used_year} backtest "
            "(Precision@20 from metrics.parquet). Read the Feasibility next to it in that light."
        ),
    )


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------
def render_overview_tab(
    india_rca: pd.DataFrame | None,
    products: pd.DataFrame | None,
    predictions: pd.DataFrame | None,
    filters: dict,
) -> None:
    if india_rca is None or products is None:
        st.warning("Needs both trade_rca and products to be loaded.")
        return

    yearly = india_yearly(india_rca)
    last, prev = yearly.iloc[-1], yearly.iloc[-2]
    last_year = int(last["year"])

    ui.section(f"India at a glance ({last_year})",
               "How big, how diverse and how complex India's export basket is today.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Goods exports", ui.fmt_usd(last["exports"]),
        delta=f"{(last['exports'] / prev['exports'] - 1):+.1%} vs {last_year - 1}",
        chart_data=(yearly["exports"] / 1e9).round(1).tolist(), chart_type="area",
        border=True, help="Total value of India's goods exports in the HS4 trade data.",
    )
    c2.metric(
        "Competitive products", f"{int(last['competitive']):,}",
        delta=f"{int(last['competitive'] - prev['competitive']):+d} vs {last_year - 1}",
        chart_data=yearly["competitive"].tolist(), chart_type="area", border=True,
        help=f"Products where India's 3-yr RCA ≥ 1 (out of {len(products):,}).",
    )
    c3.metric(
        "Economic Complexity (ECI)", f"{last['eci']:.3f}",
        delta=f"{last['eci'] - prev['eci']:+.3f} vs {last_year - 1}",
        chart_data=yearly["eci"].round(3).tolist(), chart_type="line", border=True,
        help=ui.GLOSSARY["ECI"],
    )
    top = None
    if predictions is not None and filters["model"] is not None and filters["year"] is not None:
        ranking = build_ranking(predictions, products, filters["model"], int(filters["year"]),
                                filters["categories"], 1)
        top = ranking.iloc[0] if not ranking.empty else None
    with c4:
        ui.text_card(
            f"Top opportunity ({model_name(filters['model']) if filters['model'] else '—'})",
            top["name"] if top is not None else "Choose a model in the sidebar",
            f"HS {top['product']} · rank score {top['rank_score']:.3f}" if top is not None else "",
        )

    # Three trend charts: one measure each (never two y-axes on one chart).
    t1, t2, t3 = st.columns(3)
    with t1:
        fig = go.Figure(go.Scatter(
            x=yearly["year"], y=yearly["exports"] / 1e9, mode="lines", fill="tozeroy",
            line=dict(color=ui.BLUE, width=2), fillcolor="rgba(37,125,224,0.12)",
            hovertemplate="%{x}: $%{y:,.1f}B<extra></extra>",
        ))
        fig.update_layout(title="Exports (US$ billions)", height=250, hovermode="x unified")
        ui.show_chart(fig, key="ov_exports")
    with t2:
        fig = go.Figure(go.Scatter(
            x=yearly["year"], y=yearly["competitive"], mode="lines",
            line=dict(color=ui.BLUE, width=2),
            hovertemplate="%{x}: %{y} products<extra></extra>",
        ))
        fig.update_layout(title="Products with 3-yr RCA ≥ 1", height=250, hovermode="x unified")
        ui.show_chart(fig, key="ov_competitive")
    with t3:
        fig = go.Figure(go.Scatter(
            x=yearly["year"], y=yearly["eci"], mode="lines",
            line=dict(color=ui.BLUE, width=2),
            hovertemplate="%{x}: ECI %{y:.3f}<extra></extra>",
        ))
        fig.update_layout(title="Economic Complexity Index", height=250, hovermode="x unified")
        ui.show_chart(fig, key="ov_eci")

    st.write("")
    ui.section("What India exports",
               "Box size = export value; colour = 3-yr RCA (darker = more competitive). "
               "Click a sector to zoom in, click the centre to zoom out.")
    years = sorted(india_rca["year"].unique())
    year = st.select_slider("Year", options=years, value=years[-1], key="ov_year")

    snap = india_rca.loc[india_rca["year"] == year, ["product", "export_value", "rca3"]]
    snap = snap.merge(products[["product", "name", "sector", "pci_latest"]], on="product")
    snap = snap[snap["export_value"] > 0].copy()
    snap["sector"] = snap["sector"].fillna("Unclassified")
    snap["label"] = snap["name"].fillna("(unnamed)").map(lambda s: short(s, 40)) + \
        " (" + snap["product"] + ")"
    snap["rca3_capped"] = snap["rca3"].clip(upper=3)

    fig = px.treemap(
        snap, path=[px.Constant(f"India {year}"), "sector", "label"], values="export_value",
        color="rca3_capped", color_continuous_scale=ui.BLUE_RAMP, range_color=(0, 3),
        custom_data=["product", "rca3", "pci_latest"],
    )
    fig.update_traces(
        hovertemplate="<b>%{label}</b><br>Exports: $%{value:,.0f}<br>"
                      "Share of parent: %{percentParent:.1%}<extra></extra>",
        marker=dict(line=dict(color="white", width=1.5)), root_color="#f6f8fb",
        tiling=dict(pad=2),
    )
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=10, b=0),
                      coloraxis_colorbar=dict(title="3-yr RCA", tickvals=[0, 1, 2, 3],
                                              ticktext=["0", "1", "2", "3+"], len=0.7))
    ui.show_chart(fig, key="ov_treemap")

    # Sector growth over the last five years of the chosen window.
    base_year = max(years[0], year - 5)
    base = india_rca.loc[india_rca["year"] == base_year, ["product", "export_value"]]
    growth = (
        snap.groupby("sector")["export_value"].sum().rename("now").to_frame()
        .join(base.merge(products[["product", "sector"]], on="product")
              .groupby("sector")["export_value"].sum().rename("then"))
    )
    growth["change"] = growth["now"] / growth["then"] - 1
    growth = growth.dropna().sort_values("change")
    fig = go.Figure(go.Bar(
        x=growth["change"], y=growth.index, orientation="h",
        marker=dict(color=[ui.BLUE if v >= 0 else ui.GRAY for v in growth["change"]],
                    cornerradius=4),
        customdata=growth[["then", "now"]].to_numpy(),
        hovertemplate="<b>%{y}</b><br>%{x:+.1%}<br>"
                      f"{base_year}: $%{{customdata[0]:,.0f}}<br>{year}: $%{{customdata[1]:,.0f}}"
                      "<extra></extra>",
    ))
    fig.update_layout(title=f"Export growth by sector, {base_year} → {year}",
                      height=max(360, 26 * len(growth)), xaxis_tickformat="+.0%",
                      yaxis=dict(gridcolor="rgba(0,0,0,0)"))
    fig.add_vline(x=0, line_color=ui.GRAY, line_width=1)
    ui.show_chart(fig, key="ov_growth")


# ---------------------------------------------------------------------------
# Opportunities (ranking)
# ---------------------------------------------------------------------------
def render_ranking_tab(
    predictions: pd.DataFrame | None,
    products: pd.DataFrame | None,
    metrics: pd.DataFrame | None,
    explanations: pd.DataFrame | None,
    known_years: set[int] | None,
    filters: dict,
    india_rca: pd.DataFrame | None = None,
    edges: pd.DataFrame | None = None,
) -> None:
    ui.section("Where should India go next?",
               "Products ranked by Feasibility × Complexity. Click any bar, dot or table row "
               "to open the product below.")
    if predictions is None or products is None:
        st.warning("Needs both valid predictions and products to be loaded.")
        return
    if filters["model"] is None or filters["year"] is None:
        st.info("Choose a model and as-of year in the sidebar.")
        return

    model, year, top_n = filters["model"], int(filters["year"]), filters["top_n"]
    full = build_ranking(predictions, products, model, year, filters["categories"], 10**9)
    if full.empty:
        st.info("No candidate products match the current filters.")
        return
    table = full.head(top_n).copy()

    if is_forecast(year, known_years):
        st.info(f"As-of {year} is a **forecast**: outcomes are not known yet. "
                "Atlas cog applies to this year.", icon="🔮")

    p20_text, p20_year = backtest_precision(metrics, model, year)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Candidate products", f"{len(full):,}", border=True,
              help="Products India does not export competitively yet, which the model scored.")
    with c2:
        ui.text_card("Top pick", table.iloc[0]["name"], f"HS {table.iloc[0]['product']}")
    c3.metric(f"Avg complexity of top {len(table)}", f"{table['pci_pct'].mean():.0%}",
              border=True, delta="PCI percentile", delta_color="off",
              help="Average PCI percentile of the shown products (100% = most complex).")
    p20_val, _, p20_ci = p20_text.partition(" ")
    c4.metric("Backtest Precision@20", p20_val, border=True,
              delta=(f"95% CI {p20_ci.strip('[]')} · {p20_year}" if p20_ci else
                     (f"from {p20_year}" if p20_year else None)), delta_color="off",
              help="How often this model's past top-20 for India came true.")

    # A new model / year / filter starts again from that ranking's top pick.
    context = (model, year, tuple(filters["categories"]))
    if st.session_state.get("opp_context") != context:
        st.session_state["opp_context"] = context
        st.session_state.pop(SEL, None)
    selected = st.session_state.get(SEL)
    if selected not in set(full["product"]):
        selected = table.iloc[0]["product"]
        st.session_state[SEL] = selected

    left, right = st.columns([1, 1], gap="large")
    with left:
        bars = table.head(25).iloc[::-1]
        colors = [NAVY if p == selected else ui.ORANGE for p in bars["product"]]
        fig = go.Figure(go.Bar(
            x=bars["rank_score"], y=bars["rank"].astype(str) + ". " + bars["name"].map(short),
            orientation="h", marker=dict(color=colors, cornerradius=4),
            customdata=bars[["product", "score", "pci_pct", "sector"]].to_numpy(),
            hovertemplate="<b>%{y}</b><br>HS %{customdata[0]} · %{customdata[3]}<br>"
                          "Feasibility %{customdata[1]:.3f} × PCI pct %{customdata[2]:.2f}"
                          "<br>= rank score %{x:.4f}<extra></extra>",
        ))
        fig.update_layout(
            title=f"Top {len(bars)} by rank score" + (" (first 25 shown)" if top_n > 25 else ""),
            height=max(360, 24 * len(bars) + 60), yaxis=dict(gridcolor="rgba(0,0,0,0)"),
            xaxis_title="rank score = Feasibility × PCI percentile", clickmode="event+select",
        )
        ui.show_chart(fig, key="opp_bars", on_select=lambda: _on_chart_select("opp_bars"),
                      selection_mode="points")

    with right:
        rest = full.iloc[len(table):]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=rest["score"], y=rest["pci_pct"], mode="markers", name="Other candidates",
            marker=dict(color=ui.GRAY, size=7, opacity=0.55),
            customdata=rest[["product", "name", "rank"]].to_numpy(),
            hovertemplate="<b>%{customdata[1]}</b><br>HS %{customdata[0]} · rank %{customdata[2]}"
                          "<br>Feasibility %{x:.3f} · PCI pct %{y:.2f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=table["score"], y=table["pci_pct"], mode="markers", name=f"Top {len(table)}",
            marker=dict(color=ui.ORANGE, size=11, line=dict(color="white", width=1.5)),
            customdata=table[["product", "name", "rank"]].to_numpy(),
            hovertemplate="<b>%{customdata[1]}</b><br>HS %{customdata[0]} · rank %{customdata[2]}"
                          "<br>Feasibility %{x:.3f} · PCI pct %{y:.2f}<extra></extra>",
        ))
        sel_row = full.loc[full["product"] == selected]
        fig.add_trace(go.Scatter(
            x=sel_row["score"], y=sel_row["pci_pct"], mode="markers+text", name="Selected",
            marker=dict(color=NAVY, size=16, line=dict(color="white", width=2)),
            text=sel_row["name"].map(lambda s: short(s, 28)), textposition="top center",
            textfont=dict(color=ui.TEXT, size=12),
            customdata=sel_row[["product", "name", "rank"]].to_numpy(), hoverinfo="skip",
        ))
        # Cut-off curve: every point on it has the same rank score as the last top-N product.
        cut = float(table["rank_score"].min())
        xmax = float(full["score"].max())
        if cut > 0 and xmax > cut:
            xs = np.linspace(cut, xmax, 80)
            fig.add_trace(go.Scatter(
                x=xs, y=np.minimum(cut / xs, 1.0), mode="lines", name="Top-N cut-off",
                line=dict(color=ui.TEXT_MUTED, width=1, dash="dot"), hoverinfo="skip",
            ))
        fig.update_layout(
            title="Feasibility vs complexity (all candidates)", height=max(360, 24 * min(len(table), 25) + 60),
            xaxis_title=f"Feasibility ({model_name(model)} score)",
            yaxis_title="PCI percentile", yaxis_tickformat=".0%", clickmode="event+select",
        )
        ui.show_chart(fig, key="opp_scatter", on_select=lambda: _on_chart_select("opp_scatter"),
                      selection_mode="points")

    # Table with search, selection and download.
    s1, s2 = st.columns([3, 1], vertical_alignment="bottom")
    query = s1.text_input("Search the ranking", placeholder="🔎 Name, HS code or sector…",
                          label_visibility="collapsed", key="opp_search")
    view = table
    if query:
        q = query.strip().lower()
        hay = (full["product"] + " " + full["name"].fillna("") + " " + full["sector"].fillna(""))
        view = full[hay.str.lower().str.contains(q, regex=False)].head(200)
        s1.caption(f"{len(view)} match(es) across all {len(full):,} candidates.")
    view = view.copy()
    view.insert(view.columns.get_loc("score"), "backtest_p20", p20_text)
    s2.download_button("⬇ Download CSV", view.to_csv(index=False).encode("utf-8"),
                       file_name=f"india_opportunities_{model}_{year}.csv", mime="text/csv",
                       width="stretch")

    st.session_state["opp_rows"] = view["product"].tolist()
    st.dataframe(
        view,
        hide_index=True,
        width="stretch",
        height=min(38 + 35 * len(view), 560),
        key="opp_table",
        on_select=lambda: _on_table_select("opp_table", "opp_rows"),
        selection_mode="single-row",
        column_config={
            "rank": st.column_config.NumberColumn("Rank", width="small"),
            "product": st.column_config.TextColumn("HS code", width="small"),
            "name": st.column_config.TextColumn("Product Name", width="large"),
            "sector": st.column_config.TextColumn("Sector"),
            "pci_latest": st.column_config.NumberColumn(
                "PCI", format="%.3f", help="Product Complexity Index (products_v1)"
            ),
            "backtest_p20": backtest_p20_column(model, p20_year),
            "score": st.column_config.ProgressColumn(
                "Feasibility",
                format="%.3f",
                min_value=0.0,
                max_value=max(1.0, float(full["score"].max())),
                help=f"Model score for {model}: {SCORE_MEANING.get(model, 'model score')}.",
            ),
            "pci_pct": st.column_config.ProgressColumn(
                "× PCI percentile",
                format="%.3f",
                min_value=0.0,
                max_value=1.0,
                help="Share of all products in products_v1 with PCI at or below this one.",
            ),
            "rank_score": st.column_config.NumberColumn(
                "= rank_score", format="%.4f", help="Feasibility × PCI percentile"
            ),
            "atlas_cog": st.column_config.NumberColumn(
                "Atlas cog",
                format="%.3f",
                help="Placeholder: Atlas complexity outlook gain, filled for the forecast year.",
            ),
        },
    )
    if model not in {"xgboost", "gnn", "no_graph"}:
        st.caption(f"Note: for **{model}**, Feasibility is {SCORE_MEANING[model]}, "
                   "not a probability.")

    st.write("")
    render_product_detail(st.session_state[SEL], full, model, year, explanations,
                          india_rca, edges, products)


def render_product_detail(
    product: str,
    full: pd.DataFrame,
    model: str,
    year: int,
    explanations: pd.DataFrame | None,
    india_rca: pd.DataFrame | None,
    edges: pd.DataFrame | None,
    products: pd.DataFrame,
) -> None:
    """Everything about one candidate: score breakdown, track record, why, neighbours."""
    row = full.loc[full["product"] == product].iloc[0]
    ui.section(f"Why {short(row['name'], 60)}?",
               "Score breakdown, India's track record and what the model saw.")

    left, right = st.columns([1, 1.35], gap="large")
    with left:
        ui.product_card(row["product"], row["name"], row["sector"])
        m1, m2, m3 = st.columns(3)
        m1.metric("Rank", f"#{int(row['rank'])}", delta=f"of {len(full):,}", delta_color="off")
        m2.metric("Feasibility", f"{row['score']:.3f}")
        m3.metric("PCI percentile", f"{row['pci_pct']:.0%}")
        ui.formula(
            f"rank score = Feasibility {row['score']:.3f} × PCI percentile "
            f"{row['pci_pct']:.3f} = <b>{row['rank_score']:.4f}</b>"
        )
        st.caption(f"Feasibility for **{model_name(model)}** = "
                   f"{SCORE_MEANING.get(model, 'model score')}. Product PCI: {row['pci_latest']:.3f}.")

    with right:
        if india_rca is not None:
            hist = india_rca.loc[india_rca["product"] == product, ["year", "rca3", "export_value"]]
            hist = hist.sort_values("year")
            fig = go.Figure()
            fig.add_hrect(y0=COMPETITIVE_RCA, y1=max(COMPETITIVE_RCA * 1.15, hist["rca3"].max() * 1.1),
                          fillcolor="rgba(10,138,42,0.06)", line_width=0)
            fig.add_hline(y=COMPETITIVE_RCA, line_dash="dash", line_color=ui.GRAY,
                          annotation_text="competitive (RCA = 1)", annotation_position="top left",
                          annotation_font=dict(color=ui.TEXT_MUTED, size=11))
            fig.add_vline(x=year, line_color=ui.ORANGE, line_width=1.5,
                          annotation_text=f"as-of {year}", annotation_position="top right",
                          annotation_font=dict(color=ui.ORANGE, size=11))
            fig.add_trace(go.Scatter(
                x=hist["year"], y=hist["rca3"], mode="lines+markers", name="3-yr RCA",
                line=dict(color=ui.BLUE, width=2), marker=dict(size=6),
                customdata=hist[["export_value"]].to_numpy(),
                hovertemplate="%{x}: RCA3 %{y:.3f}<br>Exports $%{customdata[0]:,.0f}<extra></extra>",
            ))
            fig.update_layout(title="India's 3-yr RCA in this product", height=300,
                              showlegend=False, hovermode="x unified")
            ui.show_chart(fig, key="detail_rca")

    why, near = st.columns(2, gap="large")
    with why:
        st.markdown("##### 🧠 What drives the prediction")
        _render_shap(product, model, year, explanations)
    with near:
        st.markdown("##### 🕸️ Related products India already exports")
        if edges is None or india_rca is None:
            st.info("Product-space network not available.")
        else:
            nb = neighbours(edges, product)
            asof = india_rca.loc[india_rca["year"] == year, ["product", "rca3"]]
            nb = nb.merge(asof, on="product", how="left")
            nb = nb[nb["rca3"] >= COMPETITIVE_RCA].head(8)
            nb = nb.merge(products[["product", "name"]], on="product", how="left")
            if nb.empty:
                st.info("India exported none of this product's product-space neighbours "
                        f"competitively in {year}. That makes it a long jump.")
            else:
                nb = nb.iloc[::-1]
                fig = go.Figure(go.Bar(
                    x=nb["phi"], y=nb["name"].map(lambda s: short(s, 34)), orientation="h",
                    marker=dict(color=ui.BLUE, cornerradius=4),
                    customdata=nb[["product", "rca3"]].to_numpy(),
                    hovertemplate="<b>%{y}</b> (HS %{customdata[0]})<br>Proximity φ %{x:.2f}"
                                  f"<br>India RCA3 in {year}: %{{customdata[1]:.2f}}<extra></extra>",
                ))
                fig.update_layout(height=60 + 30 * len(nb), xaxis_title="proximity φ (2010 network)",
                                  yaxis=dict(gridcolor="rgba(0,0,0,0)"), margin=dict(t=10))
                ui.show_chart(fig, key="detail_neigh")
                st.caption("Capabilities used for these products are likely to carry over. "
                           "That is the idea behind *density*.")


def _render_shap(product: str, model: str, year: int, explanations: pd.DataFrame | None) -> None:
    if model != "xgboost":
        st.info(f"SHAP explanations are available only for XGBoost. The selected model's "
                f"score represents {SCORE_MEANING.get(model, 'the model score')}.")
        return
    if explanations is None:
        st.info("No SHAP explanations found. Expected "
                + " or ".join(f"`{p}`" for p in EXPLANATION_FILES)
                + ". Run `src/explain_xgboost.py` to add them.")
        return
    match = explanations[(explanations["asof_year"] == year) & (explanations["product"] == product)]
    if match.empty:
        st.info(f"No SHAP explanation saved for product {product} in {year}.")
        return
    first = match.iloc[0]
    st.metric("XGBoost predicted probability", f"{first['probability']:.1%}")
    for _feature, direction, name, description in parse_reasons(first["top_3_reasons"]):
        if direction == "increases":
            badge = ":green-badge[▲ pushes up]"
        elif direction == "decreases":
            badge = ":red-badge[▼ pushes down]"
        else:
            badge = ":gray-badge[• influence]"
        with st.container(border=True):
            st.markdown(f"**{name}** {badge}")
            st.caption(description)
    st.caption("“Pushes up/down” is the feature's effect on the predicted probability, "
               "not whether the feature value itself went up or down.")


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
def render_backtest_tab(
    predictions: pd.DataFrame | None,
    products: pd.DataFrame | None,
    labels: pd.DataFrame | None,
    india_rca: pd.DataFrame | None,
    metrics: pd.DataFrame | None,
    known_years: set[int] | None,
    filters: dict,
) -> None:
    ui.section("Backtest: did the predictions come true?",
               f"The model's top {BACKTEST_TOP_K} for India, checked against what actually happened.")
    if predictions is None or products is None or labels is None:
        st.warning("Needs predictions, products and labels to be loaded.")
        return
    model, year = filters["model"], filters["year"]
    if model is None or year is None:
        st.info("Choose a model and as-of year in the sidebar.")
        return
    year = int(year)
    if is_forecast(year, known_years):
        st.info(
            f"As-of {year}: **{FORECAST_LABEL}**. Pick an earlier as-of year in the sidebar "
            "to compare predictions with outcomes.", icon="🔮",
        )
        return

    df = build_backtest(predictions, products, labels, india_rca, model, year)
    target = int(df["target_year"].dropna().iloc[0])
    top = df.head(BACKTEST_TOP_K).copy()
    hits = int(top["hit"].sum())
    actual = df[df["hit"]]
    p20_text, _ = backtest_precision(metrics, model, year)
    base_rate = len(actual) / len(df) if len(df) else float("nan")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Hits in top {BACKTEST_TOP_K}", f"{hits} / {len(top)}", border=True)
    p20_val, _, p20_ci = p20_text.partition(" ")
    c2.metric("Backtest Precision@20", p20_val, border=True,
              delta=f"95% CI {p20_ci.strip('[]')}" if p20_ci else None, delta_color="off")
    c3.metric(f"Reached by {target}", f"{len(actual)} / {len(df)}", border=True,
              help="All candidates that actually crossed RCA ≥ 1.")
    c4.metric("Random-pick hit rate", f"{base_rate:.1%}", border=True,
              delta=(f"model is {hits / len(top) / base_rate:.1f}× better" if base_rate and hits
                     else None), delta_color="normal",
              help="If you picked candidates at random, this share would be hits.")
    st.caption(
        f"Model **{model_name(model)}**, as of **{year}**, outcome in **{target}**. A hit is a "
        "product whose 3-yr RCA was below 0.25 through the as-of year and reached ≥ 1 by the "
        "target year (the labels_v1 rule). Ranked by raw model score, as Precision@20 is; the "
        "sector filter is ignored."
    )

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        bars = top.iloc[::-1]
        fig = go.Figure(go.Bar(
            x=bars["score"],
            y=bars["rank"].astype(str) + ". " + bars["name"].map(lambda s: short(s, 38))
            + np.where(bars["hit"], "  ✓", ""),
            orientation="h",
            marker=dict(color=np.where(bars["hit"], ui.GOOD, ui.GRAY).tolist(), cornerradius=4),
            customdata=np.column_stack([bars["product"], bars["rca3_target"].fillna(-1),
                                        np.where(bars["hit"], "✅ Hit", "Miss")]),
            hovertemplate="<b>%{y}</b><br>HS %{customdata[0]} · %{customdata[2]}<br>"
                          f"Feasibility %{{x:.3f}}<br>Actual RCA3 in {target}: %{{customdata[1]:.2f}}"
                          "<extra></extra>",
        ))
        fig.update_layout(title=f"Top {BACKTEST_TOP_K} picks (green ✓ = came true)",
                          height=60 + 26 * len(bars), yaxis=dict(gridcolor="rgba(0,0,0,0)"),
                          xaxis_title="Feasibility")
        ui.show_chart(fig, key="bt_bars")
    with right:
        fig = go.Figure()
        misses = df[~df["hit"]]
        fig.add_trace(go.Scatter(
            x=misses["rank"], y=misses["score"], mode="markers", name="Did not happen",
            marker=dict(color=ui.GRAY, size=6, opacity=0.5),
            customdata=misses[["product", "name"]].to_numpy(),
            hovertemplate="<b>%{customdata[1]}</b><br>rank %{x} · score %{y:.3f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=actual["rank"], y=actual["score"], mode="markers+text", name="Actually happened",
            marker=dict(color=ui.GOOD, size=13, symbol="diamond", line=dict(color="white", width=1.5)),
            text=actual["name"].map(lambda s: short(s, 22)), textposition="top center",
            textfont=dict(size=11, color=ui.TEXT),
            customdata=actual[["product", "name", "rca3_target"]].to_numpy(),
            hovertemplate="<b>%{customdata[1]}</b><br>model rank %{x} · score %{y:.3f}"
                          f"<br>RCA3 in {target}: %{{customdata[2]:.2f}}<extra></extra>",
        ))
        fig.add_vrect(x0=0.5, x1=BACKTEST_TOP_K + 0.5, fillcolor="rgba(244,114,48,0.08)", line_width=0,
                      annotation_text=f"top {BACKTEST_TOP_K}", annotation_position="top left",
                      annotation_font=dict(color=ui.ORANGE, size=11))
        fig.update_layout(title="Where the real winners ranked", height=60 + 26 * len(top),
                          xaxis=dict(title="model rank (log scale)", type="log",
                                     tickvals=[1, 2, 5, 10, 20, 50, 100, 200, 500]),
                          yaxis_title="Feasibility")
        ui.show_chart(fig, key="bt_scatter")

    with st.expander(f"📋 Top {BACKTEST_TOP_K} table", expanded=False):
        top["outcome"] = top["hit"].map({True: "✅ Hit", False: "—"})
        top.insert(top.columns.get_loc("score"), "backtest_p20", p20_text)
        view = top[["rank", "product", "name", "sector", "backtest_p20", "score",
                    "rca3_target", "outcome"]]
        styled = view.style.apply(
            lambda r: ["background-color: rgba(10, 138, 42, 0.14)" if top.loc[r.name, "hit"]
                       else "" for _ in r],
            axis=1,
        ).format({"score": "{:.3f}", "rca3_target": "{:.2f}"}, na_rep="—")
        st.dataframe(
            styled,
            hide_index=True,
            width="stretch",
            column_config={
                "rank": st.column_config.NumberColumn("Rank", width="small"),
                "product": st.column_config.TextColumn("HS code", width="small"),
                "name": st.column_config.TextColumn("Product Name", width="large"),
                "sector": st.column_config.TextColumn("Sector"),
                "backtest_p20": backtest_p20_column(model, year),
                "score": st.column_config.NumberColumn(
                    "Feasibility", help=SCORE_MEANING.get(model, "model score")
                ),
                "rca3_target": st.column_config.NumberColumn(
                    f"Actual 3-yr RCA ({target})", help="From trade_rca; ≥ 1 is a hit."
                ),
                "outcome": st.column_config.TextColumn("Outcome"),
            },
        )

    with st.expander(f"🎯 Every product India actually reached by {target}", expanded=True):
        if actual.empty:
            st.info("None. India reached no new products in this window.")
        else:
            st.dataframe(
                actual[["rank", "product", "name", "sector", "score", "rca3_target"]],
                hide_index=True,
                width="stretch",
                column_config={
                    "rank": st.column_config.NumberColumn(
                        f"Model rank (of {len(df)})", help=f"Inside the top {BACKTEST_TOP_K} = hit"
                    ),
                    "product": st.column_config.TextColumn("HS code"),
                    "name": st.column_config.TextColumn("Product Name", width="large"),
                    "sector": st.column_config.TextColumn("Sector"),
                    "score": st.column_config.NumberColumn("Feasibility", format="%.3f"),
                    "rca3_target": st.column_config.NumberColumn(
                        f"Actual 3-yr RCA ({target})", format="%.2f"
                    ),
                },
            )


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------
def ci_chart(df: pd.DataFrame, value: str, lo: str, hi: str, title: str,
             base_rate: bool = False) -> go.Figure:
    """Point estimate with 95% CI per model, grouped by as-of year."""
    fig = go.Figure()
    models = [m for m in MODEL_ORDER if m in set(df["model"])] + \
        sorted(set(df["model"]) - set(MODEL_ORDER))
    for model in models:
        d = df[df["model"] == model].sort_values("asof_year")
        fig.add_trace(go.Scatter(
            x=d["asof_year"].astype(str), y=d[value], mode="markers", name=model_name(model),
            marker=dict(color=model_color(model), size=12, line=dict(color="white", width=2)),
            error_y=dict(type="data", symmetric=False, array=(d[hi] - d[value]).clip(lower=0),
                         arrayminus=(d[value] - d[lo]).clip(lower=0), thickness=2, width=6,
                         color=model_color(model)),
            customdata=d[[lo, hi]].to_numpy(),
            hovertemplate=f"<b>{model_name(model)}</b> · %{{x}}<br>{title} %{{y:.3f}}"
                          "<br>95% CI [%{customdata[0]:.3f}–%{customdata[1]:.3f}]<extra></extra>",
        ))
    if base_rate and "base_rate" in df.columns:
        br = df.groupby("asof_year")["base_rate"].mean().reset_index()
        fig.add_trace(go.Scatter(
            x=br["asof_year"].astype(str), y=br["base_rate"], mode="markers",
            name="Random pick (base rate)",
            marker=dict(symbol="line-ew", size=26, line=dict(color=ui.TEXT_MUTED, width=2)),
            hovertemplate="Base rate %{y:.3f}<extra></extra>",
        ))
    fig.update_layout(title=title + " with 95% bootstrap CI", height=380,
                      xaxis=dict(title="As-of year", type="category"),
                      scattermode="group", scattergap=0.6)
    return fig


def render_comparison_tab(
    metrics: pd.DataFrame | None,
    predictions: pd.DataFrame | None,
    known_years: set[int] | None,
) -> None:
    ui.section("Model comparison", "How well each model ranked the products that later emerged.")
    if metrics is None:
        st.warning("Needs metrics to be loaded.")
        return

    subset = st.segmented_control(
        "Evaluated on", ["india", "peers", "all"], default="india", required=True,
        format_func={"india": "🇮🇳 India", "peers": "Peer countries", "all": "All countries"}.get,
        key="cmp_subset",
    )
    table = build_comparison(metrics, predictions, known_years, subset)
    backtested = table[table["status"] == "Backtest"].dropna(subset=["Precision@20"])

    if backtested.empty:
        st.info("No backtest metrics for this subset.")
    else:
        best = backtested.sort_values("lift", ascending=False).iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Models compared", backtested["model"].nunique(), border=True)
        c2.metric("Best lift over random", f"{best['lift']:.1f}×", border=True,
                  delta=f"{model_name(best['model'])}, {int(best['asof_year'])}", delta_color="off")
        c3.metric("Mean P@20", f"{backtested['Precision@20'].mean():.3f}", border=True)

        l, r = st.columns(2, gap="large")
        with l:
            ui.show_chart(ci_chart(backtested, "Precision@20", "P20_CI_lo", "P20_CI_hi",
                                   "Precision@20", base_rate=True), key="cmp_p20")
        with r:
            ui.show_chart(ci_chart(backtested, "PR-AUC", "PRAUC_CI_lo", "PRAUC_CI_hi", "PR-AUC",
                                   base_rate=True), key="cmp_prauc")

    st.dataframe(
        table[["asof_year", "model", "status", "P@20 [95% CI]", "Precision@10", "Recall@20",
               "PR-AUC [95% CI]", "base_rate", "lift"]],
        hide_index=True,
        width="stretch",
        column_config={
            "asof_year": st.column_config.NumberColumn("As-of year", format="%d"),
            "model": "Model",
            "status": "Status",
            "Precision@10": st.column_config.NumberColumn("P@10", format="%.2f"),
            "Recall@20": st.column_config.NumberColumn("Recall@20", format="%.2f"),
            "base_rate": st.column_config.NumberColumn(
                "Base rate", format="%.3f", help="Share of candidates that actually emerged"
            ),
            "lift": st.column_config.NumberColumn(
                "Lift", format="%.1f×", help="P@20 ÷ base rate"
            ),
        },
    )
    st.caption(
        "P@20 averages each country's top-20 hit rate; for India it is hits ÷ 20. "
        "CIs: 1,000 bootstrap resamples (seed 42). Wide CIs reflect very few positives "
        "per year, so overlapping intervals mean models are not reliably different. "
        "GNN and No-graph NN (src/train_gnn.py) are shown without CIs; their base rate and "
        "lift come from the same fold rows."
    )


# ---------------------------------------------------------------------------
# Product space
# ---------------------------------------------------------------------------
def render_product_space_tab(
    nodes: pd.DataFrame | None = None,
    edges: pd.DataFrame | None = None,
    india_rca: pd.DataFrame | None = None,
    predictions: pd.DataFrame | None = None,
    products: pd.DataFrame | None = None,
    filters: dict | None = None,
) -> None:
    ui.section("Product space",
               "Each dot is a product; lines join products that countries tend to export together. "
               "Blue = India already competitive, orange = predicted opportunity. "
               "Click a dot to see its neighbours.")
    if nodes is None or edges is None:
        _render_static_product_space()
        return

    filters = filters or {"model": None, "year": None, "categories": [], "top_n": 20}
    years = sorted(india_rca["year"].unique()) if india_rca is not None else []

    c1, c2, c3 = st.columns([1.3, 1, 1.6])
    rca_year = c1.select_slider("Colour by India's RCA in", options=years,
                                value=years[-1] if years else None, key="ps_year",
                                disabled=not years)
    phi_min = c2.slider("Show links with proximity ≥", 0.25, 1.0, 0.55, 0.05, key="ps_phi",
                        help="Higher = only the strongest links (less clutter).")
    labels = product_labels(nodes.sort_values("product"))
    focus = c3.selectbox("Find a product", list(labels), index=None, key="ps_focus",
                         format_func=lambda p: labels.get(p, p),
                         placeholder="🔎 Type a product name or HS code…")
    t1, t2 = st.columns(2)
    show_opps = t1.toggle(f"Highlight top-{filters['top_n']} opportunities", value=True,
                          key="ps_opps", disabled=predictions is None or filters["model"] is None)
    show_comp = t2.toggle("Highlight India's competitive products", value=True, key="ps_comp")

    pos = nodes.set_index("product")[["x", "y"]]
    nd = nodes.copy()
    if india_rca is not None and rca_year is not None:
        snap = india_rca.loc[india_rca["year"] == rca_year, ["product", "rca3", "export_value"]]
        nd = nd.merge(snap, on="product", how="left")
    else:
        nd["rca3"], nd["export_value"] = np.nan, np.nan
    nd["competitive"] = nd["rca3"] >= COMPETITIVE_RCA

    opp: set[str] = set()
    if show_opps and predictions is not None and filters["model"] is not None and products is not None:
        r = build_ranking(predictions, products, filters["model"], int(filters["year"]),
                          filters["categories"], filters["top_n"])
        opp = set(r["product"])
    nd["opportunity"] = nd["product"].isin(opp)
    in_scope = nd["sector"].isin(filters["categories"]) if filters["categories"] else \
        pd.Series(True, index=nd.index)

    fig = go.Figure()
    # Edges as one line trace (None breaks between segments).
    e = edges[edges["phi"] >= phi_min]
    e = e[e["product_i"].isin(pos.index) & e["product_j"].isin(pos.index)]
    if not e.empty:
        xi, yi = pos.loc[e["product_i"], "x"].to_numpy(), pos.loc[e["product_i"], "y"].to_numpy()
        xj, yj = pos.loc[e["product_j"], "x"].to_numpy(), pos.loc[e["product_j"], "y"].to_numpy()
        nan = np.full(len(e), np.nan)
        fig.add_trace(go.Scattergl(
            x=np.column_stack([xi, xj, nan]).ravel(), y=np.column_stack([yi, yj, nan]).ravel(),
            mode="lines", line=dict(color="#d9dee5", width=0.7), hoverinfo="skip",
            name="Links", showlegend=False,
        ))
    if focus:
        fe = neighbours(edges, focus)
        fe = fe[fe["product"].isin(pos.index)]
        if not fe.empty:
            fx, fy = pos.loc[focus, "x"], pos.loc[focus, "y"]
            nan = np.full(len(fe), np.nan)
            fig.add_trace(go.Scatter(
                x=np.column_stack([np.full(len(fe), fx), pos.loc[fe["product"], "x"], nan]).ravel(),
                y=np.column_stack([np.full(len(fe), fy), pos.loc[fe["product"], "y"], nan]).ravel(),
                mode="lines", line=dict(color=NAVY, width=1.4), hoverinfo="skip",
                name="Neighbour links", showlegend=False,
            ))

    hover = ("<b>%{customdata[1]}</b><br>HS %{customdata[0]} · %{customdata[2]}"
             "<br>PCI %{customdata[3]:.2f}"
             f"<br>India RCA3 ({rca_year}): %{{customdata[4]:.2f}}"
             "<br>Exports: $%{customdata[5]:,.0f}<extra></extra>")
    cols = ["product", "name", "sector", "pci", "rca3", "export_value"]

    def add_nodes(mask, name, color, size, opacity=1.0, line_color="white"):
        d = nd[mask]
        if d.empty:
            return
        fig.add_trace(go.Scatter(
            x=d["x"], y=d["y"], mode="markers", name=f"{name} ({len(d)})",
            marker=dict(color=color, size=size, opacity=opacity,
                        line=dict(color=line_color, width=1)),
            customdata=d[cols].fillna({"rca3": 0, "export_value": 0}).to_numpy(),
            hovertemplate=hover,
        ))

    comp = nd["competitive"] & show_comp & ~nd["opportunity"]
    oppm = nd["opportunity"]
    other = ~comp & ~oppm
    add_nodes(other & ~in_scope, "Other sectors", ui.GRAY_LIGHT, 6, 0.7)
    add_nodes(other & in_scope, "Other products", ui.GRAY, 7, 0.85)
    add_nodes(comp & ~in_scope, "Competitive, other sectors", "#b6d5f8", 7)
    add_nodes(comp & in_scope, f"India competitive ({rca_year})", ui.BLUE, 9)
    add_nodes(oppm, "Predicted opportunity", ui.ORANGE, 12)

    if focus:
        f = nd[nd["product"] == focus]
        fig.add_trace(go.Scatter(
            x=f["x"], y=f["y"], mode="markers+text", name="Selected",
            marker=dict(color=NAVY, size=18, line=dict(color="white", width=2.5)),
            text=f["name"].map(lambda s: short(s, 30)), textposition="top center",
            textfont=dict(size=13, color=ui.TEXT),
            customdata=f[cols].fillna({"rca3": 0, "export_value": 0}).to_numpy(),
            hovertemplate=hover, showlegend=False,
        ))

    fig.update_layout(
        height=720, dragmode="pan", clickmode="event+select", hovermode="closest",
        xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
        legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, xanchor="left"),
        margin=dict(l=0, r=0, t=30, b=0), plot_bgcolor="#fbfcfd",
    )
    ui.show_chart(fig, key="ps_chart", on_select=lambda: _on_chart_select("ps_chart", "ps_focus"),
                  selection_mode="points", config={**ui.PLOTLY_CONFIG, "scrollZoom": True})
    st.caption("Scroll to zoom, drag to pan, double-click to reset. "
               "Layout: 2010 network from P4 (`src/day7_bootstrap_ci_and_network.py`).")

    # Summary + neighbours of the focused product.
    if india_rca is not None and rca_year is not None:
        yearly = india_yearly(india_rca).set_index("year")
        past = max(years[0], rca_year - 10)
        n_now = int(nd["competitive"].sum())
        m1, m2, m3 = st.columns(3)
        m1.metric(f"Competitive products ({rca_year})", f"{n_now:,} / {len(nd):,}", border=True,
                  delta=f"{n_now - int(yearly.loc[past, 'competitive']):+d} vs {past}")
        m2.metric("Share of the product space", f"{n_now / len(nd):.1%}", border=True)
        m3.metric("Opportunities highlighted", f"{len(opp)}", border=True,
                  delta=(f"{model_name(filters['model'])}, as-of {filters['year']}"
                         if opp else None), delta_color="off")

    if focus:
        nb = neighbours(edges, focus).merge(
            nd[["product", "name", "sector", "rca3"]], on="product", how="left").head(15)
        nb["status"] = np.where(nb["rca3"] >= COMPETITIVE_RCA, "🔵 competitive", "—")
        st.markdown(f"**Closest products to {labels.get(focus, focus)}**")
        st.dataframe(
            nb[["product", "name", "sector", "phi", "rca3", "status"]], hide_index=True,
            width="stretch",
            column_config={
                "product": st.column_config.TextColumn("HS code", width="small"),
                "name": st.column_config.TextColumn("Product", width="large"),
                "sector": "Sector",
                "phi": st.column_config.ProgressColumn("Proximity φ", min_value=0.0, max_value=1.0,
                                                       format="%.2f"),
                "rca3": st.column_config.NumberColumn(f"India RCA3 ({rca_year})", format="%.2f"),
                "status": "India",
            },
        )

    with st.expander("Original P4 figure (static HTML)"):
        _render_static_product_space()


def _render_static_product_space() -> None:
    path = ROOT / NETWORK_HTML
    if not path.is_file():
        st.warning(f"Missing file for **product space**: expected `{NETWORK_HTML}`")
        return
    st.caption("P4 interactive network for as-of 2010. Plotly loads from its CDN, "
               "so an internet connection is needed.")
    # Our own P4 artifact (trusted), embedded as HTML so its Plotly JS can run.
    if hasattr(st, "iframe"):  # Streamlit >= 1.52
        st.iframe(path, height=940)
    else:
        import streamlit.components.v1 as components

        components.html(_read_text(str(path)), height=940, scrolling=True)


# ---------------------------------------------------------------------------
# RCA explorer
# ---------------------------------------------------------------------------
MEASURES = {
    "rca3": ("3-yr RCA", ".2f"),
    "rca": ("Yearly RCA", ".2f"),
    "export_value": ("Export value (US$)", ",.0f"),
}


def render_rca_trend_tab(
    india_rca: pd.DataFrame | None, products: pd.DataFrame | None, categories: list[str]
) -> None:
    ui.section("RCA explorer",
               "Compare up to four products: how India's competitiveness changed over time.")
    if india_rca is None or products is None:
        st.warning("Needs both trade_rca and products to be loaded.")
        return

    catalog = products[products["product"].isin(india_rca["product"].unique())]
    if categories:
        catalog = catalog[catalog["sector"].isin(categories)]
    if catalog.empty:
        st.info("No products in the selected categories.")
        return
    catalog = catalog.sort_values("product")
    labels = product_labels(catalog)

    last_year = int(india_rca["year"].max())
    latest = india_rca.loc[(india_rca["year"] == last_year)
                           & india_rca["product"].isin(catalog["product"])]
    default = latest.nlargest(3, "export_value")["product"].tolist()
    if st.session_state.get("rca_cats") != categories:  # reset picks when the filter changes
        st.session_state["rca_cats"] = list(categories)
        st.session_state["rca_products"] = default

    c1, c2 = st.columns([3, 1.2], vertical_alignment="bottom")
    chosen = c1.multiselect("Products", list(labels), format_func=lambda p: labels.get(p, p),
                            max_selections=4, key="rca_products",
                            placeholder="Pick up to 4 products…")
    measure = c2.segmented_control("Measure", list(MEASURES), default="rca3", required=True,
                                   format_func=lambda m: MEASURES[m][0], key="rca_measure")
    years = sorted(india_rca["year"].unique())
    y0, y1 = st.slider("Years", min_value=int(years[0]), max_value=int(years[-1]),
                       value=(int(years[0]), int(years[-1])), key="rca_years")
    if not chosen:
        st.info("Pick at least one product above.")
        return

    data = india_rca.loc[india_rca["product"].isin(chosen)
                         & india_rca["year"].between(y0, y1),
                         ["product", "year", "rca", "rca3", "export_value"]]
    label, fmt = MEASURES[measure]
    fig = go.Figure()
    if measure != "export_value":
        fig.add_hline(y=COMPETITIVE_RCA, line_dash="dash", line_color=ui.GRAY,
                      annotation_text="RCA = 1 (competitive)", annotation_position="top left",
                      annotation_font=dict(size=11, color=ui.TEXT_MUTED))
    for i, p in enumerate(chosen):
        d = data[data["product"] == p].sort_values("year")
        if d.empty:
            continue
        name = short(catalog.loc[catalog["product"] == p, "name"].iloc[0], 30)
        color = ui.SERIES[i]
        fig.add_trace(go.Scatter(
            x=d["year"], y=d[measure], mode="lines+markers", name=f"{p} · {name}",
            line=dict(color=color, width=2), marker=dict(size=5),
            hovertemplate=f"<b>{name}</b> %{{x}}: %{{y:{fmt}}}<extra></extra>",
        ))
        # Direct label at the line end (identity not by colour alone).
        fig.add_annotation(x=d["year"].iloc[-1], y=d[measure].iloc[-1], text=f" {p}",
                           showarrow=False, xanchor="left", font=dict(size=11, color=ui.TEXT))
    fig.update_layout(height=440, yaxis_title=label, hovermode="x unified",
                      margin=dict(r=50, t=40))
    if measure == "export_value":
        fig.update_layout(yaxis_tickprefix="$", yaxis_tickformat="~s")
    ui.show_chart(fig, key="rca_chart")

    # One summary row per product, with a sparkline of its whole history.
    rows = []
    for p in chosen:
        h = india_rca.loc[india_rca["product"] == p].sort_values("year")
        comp_years = h.loc[h["rca3"] >= COMPETITIVE_RCA, "year"]
        info = catalog.loc[catalog["product"] == p].iloc[0]
        rows.append({
            "product": p, "name": info["name"], "sector": info["sector"],
            "pci": info["pci_latest"], "trend": h["rca3"].round(3).tolist(),
            "rca3": h["rca3"].iloc[-1], "exports": h["export_value"].iloc[-1],
            "years_comp": f"{len(comp_years)} / {len(h)}",
            "first_comp": int(comp_years.iloc[0]) if len(comp_years) else None,
        })
    st.dataframe(
        pd.DataFrame(rows), hide_index=True, width="stretch",
        column_config={
            "product": st.column_config.TextColumn("HS code", width="small"),
            "name": st.column_config.TextColumn("Product", width="large"),
            "sector": "Sector",
            "pci": st.column_config.NumberColumn("PCI", format="%.2f"),
            "trend": st.column_config.LineChartColumn("3-yr RCA, 1995–2024", width="medium"),
            "rca3": st.column_config.NumberColumn(f"RCA3 {last_year}", format="%.2f"),
            "exports": st.column_config.NumberColumn(f"Exports {last_year}", format="dollar"),
            "years_comp": st.column_config.TextColumn("Years RCA3 ≥ 1"),
            "first_comp": st.column_config.NumberColumn("First competitive", format="%d"),
        },
    )
    st.download_button("⬇ Download these series (CSV)", data.to_csv(index=False).encode("utf-8"),
                       file_name="india_rca_series.csv", mime="text/csv")


# ---------------------------------------------------------------------------
# Data checks
# ---------------------------------------------------------------------------
def render_data_checks_tab(data: dict[str, pd.DataFrame | None]) -> None:
    ui.section("Data checks", "Which input files loaded, and whether predictions match the contract.")
    rows = []
    for name, df in data.items():
        source = "outputs/predictions_*.parquet" if name == "predictions" else CONTRACT_FILES[name][0]
        found = _resolve(CONTRACT_FILES[name]) if name in CONTRACT_FILES else None
        if found is not None:
            source = found.relative_to(ROOT).as_posix()
        rows.append({
            "status": "✅ Loaded" if df is not None else "⚠️ Missing",
            "dataset": name, "file": source,
            "rows": len(df) if df is not None else None,
            "columns": len(df.columns) if df is not None else None,
        })
    st.dataframe(
        pd.DataFrame(rows), hide_index=True, width="stretch",
        column_config={
            "status": st.column_config.TextColumn("Status", width="small"),
            "dataset": "Dataset", "file": "File",
            "rows": st.column_config.NumberColumn("Rows", format="localized"),
            "columns": st.column_config.NumberColumn("Columns"),
        },
    )
    st.markdown("##### Smoke test")
    if data["predictions"] is None:
        st.error("Smoke test skipped: predictions could not be loaded.")
    else:
        show_smoke_test(data["predictions"])


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="India Economic Complexity", page_icon="🧭", layout="wide",
                       initial_sidebar_state="expanded")
    ui.inject_css()

    with st.spinner("Loading data…"):
        data = {
            "products": load_contract_file("products"),
            # Only India's rows are needed; filtering at read time skips ~6M rows.
            "trade_rca": load_contract_file("trade_rca", (("country", "==", INDIA),)),
            "metrics": load_contract_file("metrics"),
            "labels": load_contract_file("labels", (("country", "==", INDIA),)),
            "predictions": load_predictions(),
        }
        metrics = normalise_metrics(data["metrics"])
        for neural in ("gnn", "no_graph"):
            extra = load_neural_metrics(neural)
            if extra is not None:
                metrics = extra if metrics is None else pd.concat(
                    [metrics, extra], ignore_index=True, sort=False)
        explanations = load_explanations()
        nodes, edges = load_network()
        sector_trends = load_sector_trends()
        geo_features = load_geo_features()
    known_years = outcome_years(data["labels"])

    # Surface a failed smoke test above the tabs, not only inside Data checks.
    predictions = data["predictions"]
    if predictions is not None and validate_predictions(predictions):
        st.error("Predictions failed the smoke test. See the Data checks tab.")
        predictions = None  # don't drive the UI from data that breaks the contract

    filters = render_sidebar(predictions, data["products"], known_years)

    rca = data["trade_rca"]
    span = f"{int(rca['year'].min())}–{int(rca['year'].max())}" if rca is not None else "—"
    models = sorted(predictions["model"].unique()) if predictions is not None else []
    ui.hero(
        "What should India export next?",
        "Explore India's export basket, the products it is closest to, and which new products "
        "the models think India can become competitive in.",
        [f"📅 Trade data {span}",
         f"📦 {len(data['products']):,} HS4 products" if data["products"] is not None else "📦 —",
         "🤖 " + (", ".join(model_name(m) for m in models) or "no models"),
         f"🎯 As-of {filters['year']}" if filters["year"] is not None else "🎯 —"],
    )

    # Context shared by the live news panel and the Trade News tab.
    news_context = None
    if render_news_tab is not None:
        ranked_preview = None
        if (predictions is not None and data["products"] is not None
                and filters["model"] is not None and filters["year"] is not None):
            ranked_preview = build_ranking(predictions, data["products"], filters["model"],
                                           int(filters["year"]), filters["categories"],
                                           max(10, min(20, filters["top_n"])))
        news_context = dict(
            model=filters["model"],
            asof_year=int(filters["year"]) if filters["year"] is not None else None,
            ranked_df=ranked_preview, metrics=metrics, labels=data["labels"],
            products=data["products"], india_rca=rca,
            sector_trends=sector_trends, geo_features=geo_features,
        )
        # Always-visible news pulse above the tabs.
        render_visible_news_panel(filters["categories"], **news_context)

    (overview_tab, ranking_tab, space_tab, rca_tab,
     backtest_tab, compare_tab, news_tab, checks_tab) = st.tabs(
        ["🏠 Overview", "🚀 Opportunities", "🕸️ Product Space", "📈 RCA Explorer",
         "🎯 Backtest", "⚖️ Model Comparison", "📰 Trade News", "🧪 Data checks"]
    )
    with overview_tab:
        render_overview_tab(rca, data["products"], predictions, filters)
    with ranking_tab:
        render_ranking_tab(predictions, data["products"], metrics, explanations, known_years,
                           filters, rca, edges)
    with space_tab:
        render_product_space_tab(nodes, edges, rca, predictions, data["products"], filters)
    with rca_tab:
        render_rca_trend_tab(rca, data["products"], filters["categories"])
    with backtest_tab:
        render_backtest_tab(predictions, data["products"], data["labels"], rca,
                            metrics, known_years, filters)
    with compare_tab:
        render_comparison_tab(
            metrics,
            predictions[predictions["country"] == INDIA] if predictions is not None else None,
            known_years,
        )
    with news_tab:
        if news_context is None:
            st.warning("Trade News needs the `requests` package: "
                       "`pip install -r requirements-dashboard.txt`.")
        else:
            render_news_tab(filters["categories"], **news_context)
    with checks_tab:
        render_data_checks_tab(data)


if __name__ == "__main__":
    main()
