"""UI components for the live India Trade & Sector News panel and Newsroom tab."""

from __future__ import annotations

from datetime import datetime, timezone
import html

import altair as alt
import pandas as pd
import streamlit as st

try:
    from news_feed import (
        SECTOR_PROFILES,
        SIGNAL_META,
        NewsArticle,
        annotate_product_matches,
        build_sector_context,
        extract_product_keywords,
        fetch_live_news,
        filter_articles,
        format_relative_time,
        generate_project_news,
        product_short_name,
    )
except ImportError:
    from src.news_feed import (
        SECTOR_PROFILES,
        SIGNAL_META,
        NewsArticle,
        annotate_product_matches,
        build_sector_context,
        extract_product_keywords,
        fetch_live_news,
        filter_articles,
        format_relative_time,
        generate_project_news,
        product_short_name,
    )

NEWS_CSS = """
<style>
@keyframes newsPulse {
    0% { box-shadow: 0 0 0 0 rgba(22, 163, 74, 0.65); }
    70% { box-shadow: 0 0 0 7px rgba(22, 163, 74, 0); }
    100% { box-shadow: 0 0 0 0 rgba(22, 163, 74, 0); }
}

@keyframes newsTicker {
    0% { transform: translateX(0); }
    100% { transform: translateX(-50%); }
}

.news-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    border: 1px solid rgba(148, 163, 184, 0.28);
    background: rgba(148, 163, 184, 0.09);
}

.news-dot-live {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #16a34a;
    display: inline-block;
    animation: newsPulse 2s infinite;
}

.news-dot-cached {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #d97706;
    display: inline-block;
}

.news-dot-offline {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #dc2626;
    display: inline-block;
}

.news-ticker-shell {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 7px 12px;
    margin: 4px 0 10px 0;
    border-radius: 10px;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: linear-gradient(90deg, rgba(37, 99, 235, 0.08), rgba(16, 185, 129, 0.06));
    overflow: hidden;
}

.news-ticker-label {
    flex-shrink: 0;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 3px 8px;
    border-radius: 6px;
    background: rgba(37, 99, 235, 0.16);
    color: #3b82f6;
    white-space: nowrap;
}

.news-ticker-viewport {
    overflow: hidden;
    flex: 1;
    mask-image: linear-gradient(to right, transparent, black 3%, black 97%, transparent);
    -webkit-mask-image: linear-gradient(to right, transparent, black 3%, black 97%, transparent);
}

.news-ticker-track {
    display: inline-flex;
    align-items: center;
    gap: 28px;
    white-space: nowrap;
    width: max-content;
    animation: newsTicker 52s linear infinite;
}

.news-ticker-shell:hover .news-ticker-track {
    animation-play-state: paused;
}

.news-ticker-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.84rem;
    text-decoration: none;
    color: inherit;
    opacity: 0.92;
}

.news-ticker-item:hover {
    opacity: 1;
    text-decoration: underline;
}

.news-ticker-meta {
    font-size: 0.75rem;
    opacity: 0.65;
}

.news-card {
    position: relative;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 188px;
    padding: 13px 14px 12px 14px;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.24);
    background: rgba(148, 163, 184, 0.05);
    transition: transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
    overflow: hidden;
    margin-bottom: 10px;
}

.news-card:hover {
    transform: translateY(-2px);
    border-color: rgba(59, 130, 246, 0.45);
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
}

.news-card-accent {
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
}

.news-card-top {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 8px;
}

.news-card-meta-col {
    display: flex;
    flex-direction: column;
    gap: 4px;
    min-width: 0;
}

.news-signal-badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    width: fit-content;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
}

.news-source-line {
    font-size: 0.75rem;
    opacity: 0.72;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.news-thumb {
    width: 54px;
    height: 54px;
    border-radius: 8px;
    object-fit: cover;
    flex-shrink: 0;
    border: 1px solid rgba(148, 163, 184, 0.25);
}

.news-headline {
    font-size: 0.94rem;
    font-weight: 650;
    line-height: 1.35;
    margin-bottom: 6px;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}

.news-headline a {
    color: inherit;
    text-decoration: none;
}

.news-headline a:hover {
    color: #3b82f6;
    text-decoration: underline;
}

.news-summary {
    font-size: 0.81rem;
    line-height: 1.42;
    opacity: 0.78;
    margin-bottom: 10px;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}

.news-footer {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    padding-top: 8px;
    border-top: 1px dashed rgba(148, 163, 184, 0.22);
    font-size: 0.73rem;
}

.news-chip {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 2px 7px;
    border-radius: 6px;
    background: rgba(148, 163, 184, 0.13);
    font-weight: 600;
}

.news-chip-pos {
    color: #16a34a;
    background: rgba(22, 163, 74, 0.12);
}

.news-chip-neg {
    color: #dc2626;
    background: rgba(220, 38, 38, 0.12);
}
</style>
"""


@st.cache_data(ttl=900, show_spinner=False)
def get_cached_news(
    selected_sectors: tuple[str, ...],
    custom_query: str = "",
    product_queries: tuple[str, ...] = (),
) -> dict[str, object]:
    """Cached wrapper around live RSS news fetch (15-minute TTL)."""
    return fetch_live_news(
        selected_sectors=selected_sectors,
        custom_query=custom_query,
        product_queries=product_queries,
    )


def _top_product_queries(ranked_df: pd.DataFrame | None) -> tuple[str, ...]:
    if ranked_df is None or ranked_df.empty or "name" not in ranked_df.columns:
        return ()
    queries: list[str] = []
    for name in ranked_df["name"].head(2):
        kws = extract_product_keywords(str(name))
        if kws:
            queries.append(" ".join(kws[:2]))
    return tuple(queries)


def _inject_news_css() -> None:
    st.markdown(NEWS_CSS, unsafe_allow_html=True)


def _status_badge_html(status: str, fetched_at: float) -> str:
    dot_class = {
        "live": "news-dot-live",
        "cached": "news-dot-cached",
        "offline": "news-dot-offline",
    }.get(status, "news-dot-cached")
    label = {"live": "Live Feed", "cached": "Cached Feed", "offline": "Offline"}.get(
        status, "Feed"
    )
    age = format_relative_time(fetched_at)
    return (
        f'<span class="news-status-pill">'
        f'<span class="{dot_class}"></span>'
        f'{html.escape(label)} · {html.escape(age)}'
        f"</span>"
    )


def _render_ticker(articles: list[NewsArticle]) -> None:
    if not articles:
        return
    now_ts = datetime.now(timezone.utc).timestamp()
    top_items = articles[:10]
    chunks: list[str] = []
    for art in top_items:
        sig = SIGNAL_META.get(art.signal, SIGNAL_META["Market Pulse"])
        age = "live model" if art.kind == "project" else format_relative_time(art.published_ts, now_ts)
        inner = (
            f'<span style="color:{sig["color"]};font-weight:700;">{html.escape(sig["icon"])}</span>'
            f'<span>{html.escape(art.title)}</span>'
            f'<span class="news-ticker-meta">({html.escape(art.source)} · {html.escape(age)})</span>'
        )
        if art.url:
            chunks.append(
                f'<a class="news-ticker-item" href="{html.escape(art.url, quote=True)}" '
                f'target="_blank" rel="noopener noreferrer">{inner}</a>'
            )
        else:
            chunks.append(f'<span class="news-ticker-item">{inner}</span>')
    joined = "".join(chunks)
    # Duplicate sequence so CSS translateX(-50%) loops seamlessly.
    ticker_html = (
        '<div class="news-ticker-shell">'
        '<span class="news-ticker-label">Trade Pulse</span>'
        '<div class="news-ticker-viewport">'
        f'<div class="news-ticker-track">{joined}{joined}</div>'
        "</div></div>"
    )
    st.html(ticker_html)


def _article_card_html(
    article: NewsArticle,
    sector_context: dict[str, dict[str, float]],
    now_ts: float,
    compact: bool = False,
) -> str:
    sig = SIGNAL_META.get(article.signal, SIGNAL_META["Market Pulse"])
    age = (
        "Project Signal"
        if article.kind == "project"
        else format_relative_time(article.published_ts, now_ts)
    )
    thumb_html = (
        f'<img class="news-thumb" src="{html.escape(article.image_url, quote=True)}" alt="" loading="lazy" />'
        if article.image_url
        else ""
    )

    summary_text = article.summary
    if not summary_text:
        if article.sectors:
            short_names = ", ".join(
                str(SECTOR_PROFILES.get(s, {}).get("short", s)) for s in article.sectors[:2]
            )
            summary_text = f"Live coverage linked to India export sector: {short_names}."
        else:
            summary_text = f"India trade, industrial policy, and macro update reported by {article.source}."

    footer_chips: list[str] = []
    if article.metric_badge:
        footer_chips.append(
            f'<span class="news-chip" style="color:{sig["color"]};background:{sig["bg"]};">'
            f'📊 {html.escape(article.metric_badge)}</span>'
        )
    if article.kind != "project" and article.matched_products:
        footer_chips.append(
            f'<span class="news-chip" style="color:#0891b2;background:rgba(8,145,178,0.14);">'
            f'🎯 {html.escape(article.matched_products[0])}</span>'
        )
    if article.sectors:
        primary_sector = article.sectors[0]
        short_name = str(SECTOR_PROFILES.get(primary_sector, {}).get("short", primary_sector))
        footer_chips.append(f'<span class="news-chip">📦 {html.escape(short_name)}</span>')
        metrics = sector_context.get(primary_sector, {})
        if "export_change_pct" in metrics and not article.metric_badge:
            pct = metrics["export_change_pct"]
            cls = "news-chip-pos" if pct >= 0 else "news-chip-neg"
            footer_chips.append(
                f'<span class="news-chip {cls}">5Y Exports {pct:+.1f}%</span>'
            )
        if not compact and "avg_geo_exposure" in metrics and not article.metric_badge:
            footer_chips.append(
                f'<span class="news-chip">Geo Risk {metrics["avg_geo_exposure"]:.2f}</span>'
            )
    elif not footer_chips:
        footer_chips.append('<span class="news-chip">🇮🇳 India Macro &amp; Trade</span>')

    if article.url:
        headline_html = (
            f'<a href="{html.escape(article.url, quote=True)}" '
            f'target="_blank" rel="noopener noreferrer">{html.escape(article.title)}</a>'
        )
    else:
        headline_html = html.escape(article.title)

    min_height = "188px" if compact else "204px"
    return (
        f'<div class="news-card" style="min-height:{min_height};">'
        f'<div class="news-card-accent" style="background:{sig["color"]};"></div>'
        '<div>'
        '<div class="news-card-top">'
        '<div class="news-card-meta-col">'
        f'<span class="news-signal-badge" style="color:{sig["color"]};background:{sig["bg"]};">'
        f'{html.escape(sig["icon"])} {html.escape(article.signal)}'
        '</span>'
        f'<span class="news-source-line">{html.escape(article.source)} · {html.escape(age)}</span>'
        '</div>'
        f'{thumb_html}'
        '</div>'
        f'<div class="news-headline">{headline_html}</div>'
        f'<div class="news-summary">{html.escape(summary_text)}</div>'
        '</div>'
        f'<div class="news-footer">{"".join(footer_chips)}</div>'
        '</div>'
    )


def _render_card_grid(
    articles: list[NewsArticle],
    sector_context: dict[str, dict[str, float]],
    columns: int = 3,
    compact: bool = False,
) -> None:
    now_ts = datetime.now(timezone.utc).timestamp()
    for start in range(0, len(articles), columns):
        cols = st.columns(columns, gap="small")
        for idx, art in enumerate(articles[start : start + columns]):
            with cols[idx]:
                st.html(_article_card_html(art, sector_context, now_ts, compact=compact))


def _assemble_combined_feed(
    *,
    selected_sectors: list[str],
    model: str | None = None,
    asof_year: int | None = None,
    ranked_df: pd.DataFrame | None = None,
    metrics: pd.DataFrame | None = None,
    labels: pd.DataFrame | None = None,
    products: pd.DataFrame | None = None,
    india_rca: pd.DataFrame | None = None,
    sector_trends: pd.DataFrame | None = None,
    geo_features: pd.DataFrame | None = None,
    custom_query: str = "",
) -> tuple[list[NewsArticle], str, float]:
    sector_tuple = tuple(sorted(selected_sectors))
    product_queries = _top_product_queries(ranked_df)
    payload = get_cached_news(
        sector_tuple, custom_query=custom_query, product_queries=product_queries
    )
    live_articles: list[NewsArticle] = payload["articles"]  # type: ignore[assignment]
    status = str(payload["status"])
    fetched_at = float(payload["fetched_at"])  # type: ignore[arg-type]

    annotated_live = annotate_product_matches(live_articles, ranked_df)
    project_briefs = generate_project_news(
        model=model,
        asof_year=asof_year,
        selected_sectors=selected_sectors,
        ranked_df=ranked_df,
        metrics=metrics,
        labels=labels,
        products=products,
        india_rca=india_rca,
        sector_trends=sector_trends,
        geo_features=geo_features,
    )
    return project_briefs + annotated_live, status, fetched_at


@st.fragment(run_every=300)
def render_visible_news_panel(
    selected_sectors: list[str],
    *,
    model: str | None = None,
    asof_year: int | None = None,
    ranked_df: pd.DataFrame | None = None,
    metrics: pd.DataFrame | None = None,
    labels: pd.DataFrame | None = None,
    products: pd.DataFrame | None = None,
    india_rca: pd.DataFrame | None = None,
    sector_trends: pd.DataFrame | None = None,
    geo_features: pd.DataFrame | None = None,
) -> None:
    """Render an always-visible, auto-updating India trade & model news panel above tabs."""
    _inject_news_css()
    sector_context = build_sector_context(sector_trends, geo_features)

    with st.container(border=True):
        h_left, h_mid, h_right = st.columns([3.0, 4.2, 1.8], vertical_alignment="center")

        all_articles, status, fetched_at = _assemble_combined_feed(
            selected_sectors=selected_sectors,
            model=model,
            asof_year=asof_year,
            ranked_df=ranked_df,
            metrics=metrics,
            labels=labels,
            products=products,
            india_rca=india_rca,
            sector_trends=sector_trends,
            geo_features=geo_features,
        )

        with h_left:
            scope_parts = []
            if model and asof_year is not None:
                scope_parts.append(f"{model} · {asof_year}")
            scope_parts.append(
                f"{len(selected_sectors)} sector(s)" if selected_sectors else "All 20 sectors"
            )
            st.markdown(
                f"**India Trade & Model News** &nbsp; {_status_badge_html(status, fetched_at)}",
                unsafe_allow_html=True,
            )
            st.caption("Synced to " + " · ".join(scope_parts))

        with h_mid:
            topic_options = ["Project + Live", "Project Signals"]
            if selected_sectors:
                topic_options.append("Selected Sectors")
            topic_options.extend(["Exports & Deals", "Policy & PLI", "Geo & Risk"])
            topic = st.segmented_control(
                "News topic",
                topic_options,
                default=topic_options[0],
                label_visibility="collapsed",
                key="news_panel_topic",
            )
            if topic is None:
                topic = topic_options[0]

        with h_right:
            b1, b2 = st.columns(2)
            with b1:
                if st.button("↻ Refresh", key="news_panel_refresh", width="stretch"):
                    get_cached_news.clear()
                    st.rerun(scope="fragment")
            with b2:
                show_six = st.toggle("6 cards", value=False, key="news_panel_expand")

        topic_mapped = "Geo & Supply Risk" if topic == "Geo & Risk" else topic
        filtered = filter_articles(
            all_articles,
            topic=topic_mapped,
            selected_sectors=selected_sectors,
        )

        if not filtered:
            st.info(
                "No stories match this filter yet. Try switching to **Project + Live** "
                "or click **Refresh** once online."
            )
            return

        _render_ticker(filtered)

        limit = 6 if show_six else 3
        _render_card_grid(filtered[:limit], sector_context, columns=3, compact=True)

        proj_n = sum(1 for a in filtered if a.kind == "project")
        prod_match_n = sum(1 for a in filtered if a.kind != "project" and a.matched_products)
        boost_n = sum(1 for a in filtered if a.signal in {"Export Boost", "RCA Momentum"})
        risk_n = sum(1 for a in filtered if a.signal == "Geo & Supply Risk")
        st.caption(
            f"Showing {min(limit, len(filtered))} of {len(filtered)} stories "
            f"(◈ {proj_n} Project Signals · 🎯 {prod_match_n} Predicted-Product Matches · "
            f"▲ {boost_n} Positive/Momentum · ⚠ {risk_n} Geo/Supply Risk). "
            "Open the **Trade News** tab for full search & sector heatmap."
        )


def _build_sector_news_summary(
    articles: list[NewsArticle],
    sector_context: dict[str, dict[str, float]],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for art in articles:
        for sector in art.sectors:
            short = str(SECTOR_PROFILES.get(sector, {}).get("short", sector))
            metrics = sector_context.get(sector, {})
            rows.append(
                {
                    "sector": sector,
                    "short_sector": short,
                    "signal": art.signal,
                    "export_change_pct": metrics.get("export_change_pct"),
                    "avg_geo_exposure": metrics.get("avg_geo_exposure"),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def render_news_tab(
    selected_sectors: list[str],
    *,
    model: str | None = None,
    asof_year: int | None = None,
    ranked_df: pd.DataFrame | None = None,
    metrics: pd.DataFrame | None = None,
    labels: pd.DataFrame | None = None,
    products: pd.DataFrame | None = None,
    india_rca: pd.DataFrame | None = None,
    sector_trends: pd.DataFrame | None = None,
    geo_features: pd.DataFrame | None = None,
) -> None:
    """Render the dedicated Trade News & Project Intelligence tab."""
    _inject_news_css()
    sector_context = build_sector_context(sector_trends, geo_features)

    st.subheader("India Trade News & Project Intelligence")
    st.caption(
        "Combines dynamic insights from the active diversification model & RCA momentum "
        "with live India trade headlines matched to predicted products and 20 HS sectors."
    )

    c_search, c_kind, c_sig, c_src, c_ref = st.columns(
        [2.2, 1.2, 1.3, 1.3, 0.85], vertical_alignment="bottom"
    )
    with c_search:
        search_text = st.text_input(
            "Search news or predicted product",
            placeholder="e.g., nickel, washing machine, pharma, tariff, FTA...",
            key="news_tab_search",
        )
    with c_kind:
        feed_kind = st.selectbox(
            "Feed",
            ["All (Project + Live)", "Project Signals", "Live External"],
            key="news_tab_kind",
        )
    with c_sig:
        signal_filter = st.selectbox(
            "Signal",
            ["All", *SIGNAL_META.keys()],
            key="news_tab_signal",
        )

    all_articles, _, _ = _assemble_combined_feed(
        selected_sectors=selected_sectors,
        model=model,
        asof_year=asof_year,
        ranked_df=ranked_df,
        metrics=metrics,
        labels=labels,
        products=products,
        india_rca=india_rca,
        sector_trends=sector_trends,
        geo_features=geo_features,
        custom_query=search_text,
    )
    sources = sorted({a.source for a in all_articles if a.source})

    with c_src:
        source_filter = st.selectbox("Source", ["All", *sources], key="news_tab_source")
    with c_ref:
        if st.button("↻ Refresh", key="news_tab_refresh", width="stretch"):
            get_cached_news.clear()
            st.rerun()

    # Quick-click pills for top-ranked opportunities from the active Ranking view
    if ranked_df is not None and not ranked_df.empty:
        pill_map: dict[str, str] = {}
        for _, row in ranked_df.head(5).iterrows():
            code = str(row["product"])
            name = str(row["name"])
            label = f"HS {code} · {product_short_name(name, 26)}"
            kws = extract_product_keywords(name)
            pill_map[label] = kws[0] if kws else code

        picked = st.pills(
            "Quick filter by current top-ranked predicted products",
            list(pill_map.keys()),
            selection_mode="single",
            key="news_tab_opp_pill",
        )
        if picked and not search_text:
            search_text = pill_map[picked]

    matched_sectors = sorted({s for a in all_articles for s in a.sectors})
    sector_pick = st.multiselect(
        "Filter by matched export sector (defaults to sidebar selection if empty)",
        matched_sectors,
        default=[s for s in selected_sectors if s in matched_sectors],
        key="news_tab_sectors",
    )
    active_sectors = sector_pick if sector_pick else selected_sectors

    topic_arg = (
        "Project Signals"
        if feed_kind == "Project Signals"
        else ("Selected Sectors" if sector_pick else "All Trade")
    )
    filtered = filter_articles(
        all_articles,
        topic=topic_arg,
        selected_sectors=active_sectors,
        search_text=search_text,
        signal_filter=signal_filter,
        source_filter=source_filter,
    )
    if feed_kind == "Live External":
        filtered = [a for a in filtered if a.kind != "project"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Matching stories", len(filtered))
    k2.metric("◈ Project Signals", sum(1 for a in filtered if a.kind == "project"))
    k3.metric("🎯 Product Matches", sum(1 for a in filtered if a.kind != "project" and a.matched_products))
    k4.metric("⚠ Geo / Supply Risk", sum(1 for a in filtered if a.signal == "Geo & Supply Risk"))

    if not filtered:
        st.info("No stories match the current news filters. Try clearing the search box or signal filter.")
        return

    with st.expander("Sector News Pulse vs. Project Export Metrics", expanded=True):
        summary_df = _build_sector_news_summary(filtered, sector_context)
        if summary_df.empty:
            st.caption("No sector-specific tags matched in the current filtered subset.")
        else:
            left_col, right_col = st.columns([1.3, 1.0])
            with left_col:
                counts = (
                    summary_df.groupby(["short_sector", "signal"], as_index=False)
                    .size()
                    .rename(columns={"size": "articles"})
                )
                color_scale = alt.Scale(
                    domain=list(SIGNAL_META.keys()),
                    range=[SIGNAL_META[k]["color"] for k in SIGNAL_META],
                )
                chart = (
                    alt.Chart(counts)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        y=alt.Y("short_sector:N", sort="-x", title=None),
                        x=alt.X("articles:Q", title="Matched news stories"),
                        color=alt.Color("signal:N", title="Signal", scale=color_scale),
                        tooltip=["short_sector", "signal", "articles"],
                    )
                    .properties(height=240)
                )
                st.altair_chart(chart, width="stretch")

            with right_col:
                sector_table = (
                    summary_df.groupby("sector", as_index=False)
                    .agg(
                        Stories=("signal", "count"),
                        Export_5Y=("export_change_pct", "first"),
                        Geo_Risk=("avg_geo_exposure", "first"),
                    )
                    .sort_values("Stories", ascending=False)
                )
                st.dataframe(
                    sector_table,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "sector": st.column_config.TextColumn("Sector", width="large"),
                        "Stories": st.column_config.NumberColumn("Stories", width="small"),
                        "Export_5Y": st.column_config.NumberColumn(
                            "5Y Export Δ%", format="%+.1f%%"
                        ),
                        "Geo_Risk": st.column_config.NumberColumn(
                            "Avg Geo Risk", format="%.2f"
                        ),
                    },
                )

    st.markdown(f"**Latest Headlines ({len(filtered)})**")
    _render_card_grid(filtered[:24], sector_context, columns=2, compact=False)
