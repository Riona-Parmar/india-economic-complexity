# P5 dashboard: how to run it

The dashboard is a Streamlit app that reads the files P1–P4 already put in
`data/processed/` and `outputs/`.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dashboard.txt
streamlit run src/app.py
```

The app opens at http://localhost:8501.

## Files

| File | What it holds |
|---|---|
| `src/app.py` | Data loading, the data contract, model logic and all tabs |
| `src/dashboard_ui.py` | Colours, the Plotly chart theme, page CSS, small layout helpers |
| `src/news_feed.py`, `src/news_panel.py` | Live trade news (from the `feature/geopolitical-simulator` branch) |
| `.streamlit/config.toml` | Streamlit theme (light, orange accent) |
| `requirements-dashboard.txt` | Libraries the dashboard needs |

## Tabs

| Tab | What you can do |
|---|---|
| Overview | India's exports, number of competitive products and ECI over time. Treemap of the export basket for any year (click a sector to zoom in). Export growth by sector. |
| Opportunities | Ranked products for the chosen model and as-of year. Click a bar, a dot or a table row to open that product: score breakdown, India's RCA history, SHAP reasons (XGBoost) and related products India already exports. Search box and CSV download. |
| Product Space | Interactive 2010 network. Colour by India's RCA in any year, highlight the top-N opportunities, filter links by proximity, search a product or click a node to see its neighbours. |
| RCA Explorer | Compare up to 4 products over time (3-yr RCA, yearly RCA or export value). |
| Backtest | Top-20 picks against what actually happened, and where the real winners ranked. |
| Model Comparison | Precision@20 and PR-AUC with 95% CI per model and year, compared with the random-pick base rate. |
| Trade News | Live India trade headlines (Google News, Livemint, Business Standard RSS) matched to the predicted products and sectors, plus project signals. Cached for 15 minutes, with an offline fallback. A news pulse panel also sits above the tabs. |
| Data checks | Which files loaded, and the predictions smoke test. |

## Models

| Model | Predictions file | How to rebuild it |
|---|---|---|
| XGBoost | `outputs/predictions_xgboost_v1.parquet` | P3 scripts |
| GNN | `outputs/predictions_gnn_v1.parquet` | `python src/train_gnn.py` |
| No-graph NN | `outputs/predictions_no_graph_v1.parquet` | `python src/train_gnn.py --no-graph` |

The no-graph NN is the GNN with the product-space propagation step removed
(same features, layers and training), so comparing the two shows what the graph adds.
Training needs `torch` and `scikit-learn`; it runs on CPU in a few minutes.

## Adding a model

Write `outputs/predictions_<name>.parquet` with the columns
`asof_year, country, product, model, score`. The `model` value must be one of
`rca_persistence`, `proximity`, `xgboost`, `gnn` or `no_graph`. It appears in the sidebar
automatically, and each model keeps a fixed colour in the comparison charts.
