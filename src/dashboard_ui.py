"""Shared look-and-feel for the P5 Streamlit dashboard (src/app.py).

Keeps styling out of app.py: colour roles, the Plotly chart template, page CSS
and a few small layout helpers. Colours follow one rule each:

* BLUE    - the main data colour (single series, sequential magnitude)
* ORANGE  - the accent: predicted opportunities / the selected item
* GRAY    - context marks (everything not in focus)
* GOOD/BAD- status only (backtest hit / miss), always with an icon or label
"""

from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ---------------------------------------------------------------------------
# Colour roles (validated categorical slots 1-4, light surface)
# ---------------------------------------------------------------------------
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
YELLOW = "#f2a600"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]  # fixed order, never cycled past 4
GRAY = "#b9bfc7"
GRAY_LIGHT = "#e6e9ed"
GOOD = "#0a8a2a"
BAD = "#d1393a"
TEXT = "#1d2433"
TEXT_MUTED = "#5b6475"
SURFACE = "#ffffff"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

# ---------------------------------------------------------------------------
# Plotly template: recessive grid, thin marks, readable hover labels
# ---------------------------------------------------------------------------
_template = go.layout.Template()
_template.layout = go.Layout(
    font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=13, color=TEXT),
    paper_bgcolor="#ffffff",
    plot_bgcolor="#ffffff",
    colorway=SERIES,
    margin=dict(l=10, r=16, t=44, b=10),
    hoverlabel=dict(bgcolor="white", bordercolor=GRAY_LIGHT, font=dict(color=TEXT, size=13)),
    hovermode="closest",
    # Legend under the plot, so it never collides with the title.
    legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0,
                bgcolor="rgba(0,0,0,0)", title=None),
    xaxis=dict(showgrid=False, linecolor=GRAY_LIGHT, ticks="outside", tickcolor=GRAY_LIGHT,
               zeroline=False, automargin=True, title=dict(font=dict(color=TEXT_MUTED, size=12))),
    yaxis=dict(gridcolor="#eef0f3", zeroline=False, linecolor="rgba(0,0,0,0)", automargin=True,
               title=dict(font=dict(color=TEXT_MUTED, size=12))),
    title=dict(font=dict(size=15, color=TEXT), x=0, xanchor="left"),
    bargap=0.25,
)
pio.templates["india_dash"] = _template
pio.templates.default = "india_dash"

PLOTLY_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}


def show_chart(fig: go.Figure, key: str | None = None, config: dict | None = None, **kwargs):
    """Render a Plotly figure with the dashboard's config (no Streamlit re-theme)."""
    # Set backgrounds on the figure itself: Streamlit's frontend may swap the template.
    if fig.layout.plot_bgcolor is None:
        fig.update_layout(plot_bgcolor=SURFACE)
    if fig.layout.paper_bgcolor is None:
        fig.update_layout(paper_bgcolor=SURFACE)
    return st.plotly_chart(fig, theme=None, config=config or PLOTLY_CONFIG, key=key, **kwargs)


# ---------------------------------------------------------------------------
# Page CSS
# ---------------------------------------------------------------------------
_CSS = """
<style>
.block-container {padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1500px;}

/* Hero banner */
.hero {
  background: linear-gradient(120deg, #0e3d7e 0%, #1b64be 55%, #257de0 100%);
  border-radius: 18px; padding: 26px 30px 22px; margin-bottom: 18px; color: #fff;
  position: relative; overflow: hidden;
}
.hero::after {
  content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px;
  border-radius: 50%; background: radial-gradient(circle, rgba(244,114,48,.55), rgba(244,114,48,0) 70%);
}
.hero h1 {color: #fff; font-size: 1.95rem; margin: 0 0 4px; padding: 0; font-weight: 700;}
.hero p {color: rgba(255,255,255,.86); margin: 0; font-size: 1.02rem; max-width: 820px;}
.hero .chips {margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap;}
.hero .chip {
  background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25);
  padding: 3px 11px; border-radius: 999px; font-size: .82rem; color: #fff;
}

/* Section heading with a short accent bar */
.sec-title {display: flex; align-items: center; gap: 10px; margin: 6px 0 2px;}
.sec-title .bar {width: 5px; height: 22px; border-radius: 3px; background: #f47230;}
.sec-title h3 {margin: 0; padding: 0; font-size: 1.28rem;}
.sec-sub {color: #5b6475; margin: 0 0 12px 15px; font-size: .93rem;}

/* Metric cards */
[data-testid="stMetric"] {
  background: #fff; border-radius: 14px; padding: 14px 16px 10px;
  box-shadow: 0 1px 2px rgba(16,24,40,.04);
}
[data-testid="stMetricLabel"] p {color: #5b6475; font-weight: 600; font-size: .86rem;}
[data-testid="stMetricValue"] {font-weight: 700;}

/* Text card: same look as a metric, for a value that is a name */
.tcard {border: 1px solid #e6e9ed; border-radius: 14px; padding: 14px 16px; background: #fff;
  height: 100%; min-height: 128px;}
.tcard .l {color: #5b6475; font-weight: 600; font-size: .86rem; margin-bottom: 6px;}
.tcard .v {font-weight: 700; font-size: 1.12rem; line-height: 1.3; color: #1d2433;
  display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;}
.tcard .s {margin-top: 8px; display: inline-block; background: #fdeee6; color: #b5501c;
  border-radius: 999px; padding: 2px 10px; font-size: .8rem; font-weight: 600;}

/* Tabs: pill style */
.stTabs [data-baseweb="tab-list"] {gap: 4px; border-bottom: 1px solid #e6e9ed;}
.stTabs [data-baseweb="tab"] {
  padding: 8px 16px; border-radius: 10px 10px 0 0; font-weight: 600;
}
.stTabs [aria-selected="true"] {background: #eef5fd;}

/* Product detail card */
.pcard {border: 1px solid #e6e9ed; border-radius: 14px; padding: 16px 18px; background: #fff;}
.pcard .code {font-family: ui-monospace, Consolas, monospace; color: #5b6475; font-size: .85rem;}
.pcard .name {font-size: 1.12rem; font-weight: 700; margin: 2px 0 6px;}
.pcard .tag {
  display: inline-block; background: #eef5fd; color: #1757ac; border-radius: 999px;
  padding: 2px 10px; font-size: .78rem; font-weight: 600;
}
.formula {
  background: #f6f8fb; border-radius: 10px; padding: 10px 14px; font-size: .92rem;
  margin: 10px 0 4px; color: #1d2433;
}
.formula b {color: #f47230;}

/* Sidebar */
[data-testid="stSidebar"] .brand {display: flex; align-items: center; gap: 10px; margin-bottom: 6px;}
[data-testid="stSidebar"] .brand .logo {
  width: 36px; height: 36px; border-radius: 10px; display: grid; place-items: center;
  background: linear-gradient(135deg, #f47230, #257de0); color: #fff; font-weight: 800;
}
[data-testid="stSidebar"] .brand .t {font-weight: 700; line-height: 1.1;}
[data-testid="stSidebar"] .brand .s {color: #5b6475; font-size: .8rem;}
</style>
"""


def inject_css() -> None:
    st.html(_CSS)


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------
def hero(title: str, subtitle: str, chips: list[str]) -> None:
    chip_html = "".join(f'<span class="chip">{html.escape(c)}</span>' for c in chips)
    st.html(
        f'<div class="hero"><h1>{html.escape(title)}</h1>'
        f"<p>{html.escape(subtitle)}</p>"
        f'<div class="chips">{chip_html}</div></div>'
    )


def section(title: str, subtitle: str | None = None) -> None:
    st.html(
        f'<div class="sec-title"><span class="bar"></span><h3>{html.escape(title)}</h3></div>'
        + (f'<p class="sec-sub">{html.escape(subtitle)}</p>' if subtitle else "")
    )


def sidebar_brand() -> None:
    st.sidebar.html(
        '<div class="brand"><div class="logo">IN</div>'
        '<div><div class="t">India Export Compass</div>'
        '<div class="s">What should India export next?</div></div></div>'
    )


def product_card(code: str, name: str, sector: str, extra: str = "") -> None:
    st.html(
        f'<div class="pcard"><div class="code">HS {html.escape(str(code))}</div>'
        f'<div class="name">{html.escape(str(name))}</div>'
        f'<span class="tag">{html.escape(str(sector))}</span>{extra}</div>'
    )


def text_card(label: str, value: str, sub: str = "", tooltip: str = "") -> None:
    """A card like st.metric, for values that are names (they wrap instead of truncating)."""
    st.html(
        f'<div class="tcard" title="{html.escape(tooltip or value)}">'
        f'<div class="l">{html.escape(label)}</div><div class="v">{html.escape(value)}</div>'
        + (f'<span class="s">{html.escape(sub)}</span>' if sub else "") + "</div>"
    )


def formula(text_html: str) -> None:
    """Small shaded box for a formula; caller passes trusted, already-escaped HTML."""
    st.html(f'<div class="formula">{text_html}</div>')


def fmt_usd(value: float) -> str:
    """Compact dollar amount: $416.5B, $3.2M."""
    if value is None or value != value:
        return "—"
    for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(value) >= div:
            return f"${value / div:,.1f}{unit}"
    return f"${value:,.0f}"


GLOSSARY = {
    "RCA": "Revealed Comparative Advantage. India's share of a product in its exports ÷ "
           "the world's share. RCA ≥ 1 means India exports it competitively.",
    "RCA3": "RCA averaged over three years, to smooth out one-off spikes.",
    "PCI": "Product Complexity Index. Higher = the product needs rarer, more sophisticated "
           "capabilities to make.",
    "ECI": "Economic Complexity Index of a country: how diverse and complex its export basket is.",
    "Density": "How close a product is to what India already exports, using the product space.",
    "Feasibility": "The model's score that India will gain RCA in the product.",
    "Precision@20": "Of the model's top-20 picks, the share that actually came true.",
    "Product space": "Network of products; two products are linked when countries tend to "
                     "export both.",
}
