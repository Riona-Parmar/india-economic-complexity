"""Live India trade, sector, and geopolitical news aggregator for the dashboard.

Fetches RSS feeds from Indian business publications and Google News India RSS
in parallel, classifies stories against the project's 20 HS export sectors and
trade-signal categories, enriches them with project sector metrics, and caches
results locally so the dashboard remains responsive even offline.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import html
import json
from pathlib import Path
import re
from typing import Iterable
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / "outputs" / "news_cache.json"
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}

# Maps each official sector in products_v1.parquet to matching keywords and a
# concise Google News query used when that sector is active in the sidebar.
SECTOR_PROFILES: dict[str, dict[str, object]] = {
    "Agriculture, live animals and plant products": {
        "short": "Agriculture & Agri",
        "query": "India agriculture rice spices marine exports",
        "keywords": [
            "agriculture", "agri", "rice", "wheat", "spices", "sugar",
            "cotton", "tea", "coffee", "seafood", "marine", "grain", "farm",
        ],
    },
    "Arms and ammunition": {
        "short": "Defence & Aerospace",
        "query": "India defence exports manufacturing",
        "keywords": ["defence", "defense", "ammunition", "arms", "hal", "drdo", "missile"],
    },
    "Basic metals and fabricated metal products": {
        "short": "Metals & Steel",
        "query": "India steel aluminium metals exports tariff",
        "keywords": ["steel", "aluminium", "aluminum", "copper", "iron", "metal", "zinc", "alloy"],
    },
    "Chemicals and petrochemicals": {
        "short": "Chemicals",
        "query": "India chemical petrochemical specialty exports",
        "keywords": ["chemical", "petrochemical", "specialty chemical", "fertilizer", "agrochemical", "dye"],
    },
    "Electrical machinery, electronics and electrical equipment": {
        "short": "Electronics & Chips",
        "query": "India electronics semiconductor solar PLI exports",
        "keywords": [
            "electronics", "semiconductor", "chip", "smartphone", "iphone",
            "solar", "battery", "ev", "transformer", "electrical", "telecom", "pcb",
        ],
    },
    "Food and animal products, beverages, fats, oils and tobacco": {
        "short": "Food & Beverages",
        "query": "India processed food beverage edible oil exports",
        "keywords": ["processed food", "beverage", "edible oil", "palm oil", "tobacco", "fmcg", "dairy"],
    },
    "Footwear, headgear and related products": {
        "short": "Footwear",
        "query": "India footwear manufacturing exports",
        "keywords": ["footwear", "shoe", "shoes", "sneaker"],
    },
    "Furniture, toys, miscellaneous manufactures and special goods": {
        "short": "Toys & Furniture",
        "query": "India toys furniture manufacturing exports",
        "keywords": ["furniture", "toy", "toys", "handicraft"],
    },
    "Industrial machinery and mechanical equipment": {
        "short": "Industrial Machinery",
        "query": "India engineering goods machinery capital goods exports",
        "keywords": [
            "machinery", "machine tool", "engineering goods", "capital goods",
            "turbine", "pump", "compressor", "equipment", "industrial",
        ],
    },
    "Leather, hides, furs and related products": {
        "short": "Leather",
        "query": "India leather exports trade",
        "keywords": ["leather", "tannery", "hide"],
    },
    "Medical devices, optical and precision instruments": {
        "short": "MedTech & Optics",
        "query": "India medical devices medtech exports",
        "keywords": ["medical device", "medtech", "diagnostic", "optical", "surgical", "instrument"],
    },
    "Mining and non-fuel mineral products": {
        "short": "Minerals & Mining",
        "query": "India critical minerals mining iron ore exports",
        "keywords": ["mining", "mineral", "iron ore", "bauxite", "critical mineral", "lithium", "rare earth"],
    },
    "Petroleum, coal and refined fuels": {
        "short": "Petroleum & Fuels",
        "query": "India refined petroleum fuel crude oil exports",
        "keywords": ["petroleum", "crude oil", "refinery", "refined fuel", "diesel", "lng", "coal", "fuel"],
    },
    "Pharmaceuticals and medicinal products": {
        "short": "Pharmaceuticals",
        "query": "India pharmaceutical API medicine exports",
        "keywords": ["pharma", "pharmaceutical", "api", "bulk drug", "generic", "vaccine", "medicine", "usfda"],
    },
    "Plastics and rubber products": {
        "short": "Plastics & Rubber",
        "query": "India plastics polymer rubber tyre exports",
        "keywords": ["plastic", "polymer", "rubber", "tyre", "tire", "pvc", "packaging"],
    },
    "Precious metals, gems and jewellery": {
        "short": "Gems & Jewellery",
        "query": "India gems jewellery diamond gold exports",
        "keywords": ["gem", "gems", "jewellery", "jewelry", "diamond", "gold", "silver", "bullion"],
    },
    "Stone, ceramics, glass, cement and related products": {
        "short": "Ceramics & Cement",
        "query": "India ceramic tiles glass cement exports",
        "keywords": ["ceramic", "tile", "tiles", "glass", "cement", "marble", "granite"],
    },
    "Textiles, apparel and textile articles": {
        "short": "Textiles & Apparel",
        "query": "India textile apparel garment exports",
        "keywords": ["textile", "apparel", "garment", "readymade", "yarn", "fabric", "tiruppur"],
    },
    "Transport equipment": {
        "short": "Auto & Transport",
        "query": "India automobile auto components EV exports",
        "keywords": ["auto", "automobile", "car export", "two-wheeler", "vehicle", "auto component", "shipbuilding", "railway"],
    },
    "Wood, pulp, paper and printing products": {
        "short": "Wood & Paper",
        "query": "India paper pulp wood timber trade",
        "keywords": ["paper", "pulp", "wood", "timber", "plywood"],
    },
}

SIGNAL_META: dict[str, dict[str, str]] = {
    "Model Signal": {"icon": "◈", "color": "#0891b2", "bg": "rgba(8, 145, 178, 0.15)"},
    "RCA Momentum": {"icon": "⚡", "color": "#059669", "bg": "rgba(5, 150, 105, 0.15)"},
    "Export Boost": {"icon": "▲", "color": "#16a34a", "bg": "rgba(22, 163, 74, 0.14)"},
    "Policy & Tariff": {"icon": "⚖", "color": "#2563eb", "bg": "rgba(37, 99, 235, 0.14)"},
    "Geo & Supply Risk": {"icon": "⚠", "color": "#dc2626", "bg": "rgba(220, 38, 38, 0.14)"},
    "Market Pulse": {"icon": "●", "color": "#7c3aed", "bg": "rgba(124, 58, 237, 0.14)"},
}

_BOOST_KEYWORDS = {
    "export", "exports", "surge", "rise", "rises", "growth", "boost", "record",
    "record high", "seven-month high", "deal", "fta", "pli", "expansion",
    "investment", "outperform", "jump", "jumps", "gain", "gains", "order",
    "orders", "manufacturing hub", "opens", "lift", "edge", "milestone",
}
_RISK_KEYWORDS = {
    "tariff", "tariffs", "sanction", "sanctions", "ban", "restrict", "restriction",
    "shortage", "disruption", "geopolitical", "conflict", "red sea", "war",
    "slowdown", "slump", "drop", "falls", "decline", "dumping", "anti-dumping",
    "retaliatory", "headwind", "concern", "risk", "risks", "tension",
    "uncertainty", "inflation", "deficit",
}
_POLICY_KEYWORDS = {
    "policy", "customs", "duty", "duties", "rbi", "commerce ministry", "dgft",
    "scheme", "subsidy", "incentive", "budget", "gst", "cbam", "wto", "bilateral",
    "agreement", "pact", "negotiation", "cabinet", "clears", "approves", "reform",
}
_TRADE_RELEVANCE_TERMS = {
    "india", "export", "exports", "import", "imports", "trade", "manufacturing",
    "pli", "tariff", "fta", "supply chain", "factory", "pmi", "gdp", "industry",
    "commerce", "rupee", "forex", "port", "logistics", "shipment", "cargo",
}

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_ALPHA_RE = re.compile(r"[^a-z0-9\s]+")


@dataclass
class NewsArticle:
    """Normalized news item enriched with India trade sector, product, and signal tags."""

    id: str
    title: str
    url: str
    source: str
    published_ts: float
    published_display: str
    summary: str
    image_url: str
    sectors: list[str]
    signal: str
    relevance_score: float
    kind: str = "live"
    matched_products: list[str] = field(default_factory=list)
    metric_badge: str = ""


def _clean_text(raw: str | None) -> str:
    if not raw:
        return ""
    text = html.unescape(raw)
    text = _TAG_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def _safe_url(url: str | None) -> str:
    if not url:
        return ""
    cleaned = url.strip()
    if cleaned.startswith(("https://", "http://")):
        return cleaned
    return ""


def _parse_pubdate(raw: str | None) -> tuple[float, str]:
    if not raw:
        now = datetime.now(timezone.utc)
        return now.timestamp(), "Recent"
    try:
        dt = parsedate_to_datetime(raw.strip())
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        utc_dt = dt.astimezone(timezone.utc)
        return utc_dt.timestamp(), utc_dt.strftime("%d %b %Y, %H:%M UTC")
    except Exception:
        now = datetime.now(timezone.utc)
        return now.timestamp(), raw.strip()[:24]


def format_relative_time(published_ts: float, now_ts: float | None = None) -> str:
    """Human-friendly relative age string like '18m ago' or '2d ago'."""
    ref = now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp()
    diff = max(0, int(ref - published_ts))
    if diff < 60:
        return "just now"
    if diff < 3600:
        return f"{diff // 60}m ago"
    if diff < 86400:
        return f"{diff // 3600}h ago"
    days = diff // 86400
    return f"{days}d ago"


def _match_sectors(text_lower: str) -> list[str]:
    matched: list[tuple[int, str]] = []
    for sector, profile in SECTOR_PROFILES.items():
        hits = sum(
            1
            for kw in profile["keywords"]  # type: ignore[index]
            if re.search(rf"\b{re.escape(str(kw))}\b", text_lower)
        )
        if hits:
            matched.append((hits, sector))
    matched.sort(key=lambda item: (-item[0], item[1]))
    return [sector for _, sector in matched[:3]]


def _classify_signal(text_lower: str) -> str:
    risk_hits = sum(1 for kw in _RISK_KEYWORDS if kw in text_lower)
    policy_hits = sum(1 for kw in _POLICY_KEYWORDS if kw in text_lower)
    boost_hits = sum(1 for kw in _BOOST_KEYWORDS if kw in text_lower)

    if risk_hits >= 2 or (risk_hits >= 1 and risk_hits > boost_hits):
        return "Geo & Supply Risk"
    if policy_hits >= 2 or (policy_hits >= 1 and policy_hits >= boost_hits):
        return "Policy & Tariff"
    if boost_hits >= 1:
        return "Export Boost"
    return "Market Pulse"


def _relevance_score(text_lower: str, sectors: list[str], published_ts: float) -> float:
    now_ts = datetime.now(timezone.utc).timestamp()
    age_hours = max(0.0, (now_ts - published_ts) / 3600.0)
    recency_bonus = max(0.0, 48.0 - age_hours) / 12.0  # up to +4.0 for fresh stories
    trade_hits = sum(1 for term in _TRADE_RELEVANCE_TERMS if term in text_lower)
    sector_bonus = 2.0 * len(sectors)
    return round(trade_hits * 1.2 + sector_bonus + recency_bonus, 2)


def _google_news_url(query: str) -> str:
    return (
        "https://news.google.com/rss/search?q="
        f"{quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    )


_PRODUCT_STOPWORDS = {
    "other", "than", "those", "heading", "including", "whether", "similar",
    "thereof", "parts", "articles", "products", "goods", "items", "machines",
    "machinery", "apparatus", "equipment", "materials", "forms", "types",
    "manufactured", "prepared", "worked", "unworked", "semi", "with", "from",
    "used", "solely", "principally", "fitted", "having", "which", "their",
    "such", "this", "that", "more", "less", "like", "kind", "kinds",
}


def product_short_name(name: str, max_len: int = 44) -> str:
    """Shorten a verbose HS product description to a clean readable title."""
    text = str(name or "").strip()
    if not text:
        return "Unnamed product"
    head = text.split(";")[0].split("(")[0].strip()
    if len(head) > max_len:
        head = head[: max_len - 1].rstrip(" ,;:-") + "…"
    return head


def extract_product_keywords(name: str) -> list[str]:
    """Extract clean, high-signal search keywords from an HS product description."""
    head = str(name or "").split(";")[0].split("(")[0].lower()
    tokens = [
        tok
        for tok in re.findall(r"[a-z]{4,}", head)
        if tok not in _PRODUCT_STOPWORDS
    ]
    seen: set[str] = set()
    out: list[str] = []
    for tok in tokens:
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out[:3]


def _build_feed_specs(
    selected_sectors: Iterable[str],
    custom_query: str = "",
    product_queries: Iterable[str] = (),
) -> list[tuple[str, str]]:
    """Return (feed_label, url) pairs combining core trade feeds and active filters."""
    feeds: list[tuple[str, str]] = [
        ("Livemint", "https://www.livemint.com/rss/economy"),
        ("Business Standard", "https://www.business-standard.com/rss/economy-policy-102.rss"),
        ("Google News", _google_news_url("India exports trade manufacturing PLI")),
        ("Google News", _google_news_url("India bilateral trade deal tariff supply chain")),
    ]

    for sector in list(selected_sectors)[:2]:
        profile = SECTOR_PROFILES.get(sector)
        if profile:
            feeds.append(("Google News", _google_news_url(str(profile["query"]))))

    for pq in list(product_queries)[:2]:
        cleaned_pq = pq.strip()
        if cleaned_pq:
            feeds.append(("Google News", _google_news_url(f"India {cleaned_pq} exports trade")))

    cleaned_query = custom_query.strip()
    if cleaned_query:
        feeds.append(("Google News", _google_news_url(f"India {cleaned_query} trade exports")))

    return feeds


def parse_rss_items(xml_text: str, default_source: str) -> list[NewsArticle]:
    """Parse an RSS 2.0 XML payload into normalized NewsArticle objects."""
    root = ET.fromstring(xml_text)
    mrss_ns = "{http://search.yahoo.com/mrss/}"
    articles: list[NewsArticle] = []

    for item in root.findall("./channel/item"):
        raw_title = _clean_text(item.findtext("title"))
        link = _safe_url(item.findtext("link"))
        if not raw_title or not link:
            continue

        source_el = item.find("source")
        source = _clean_text(source_el.text if source_el is not None else "") or default_source

        title = raw_title
        if default_source == "Google News" and " - " in raw_title:
            head, tail = raw_title.rsplit(" - ", 1)
            if len(head) > 18 and len(tail) <= 45:
                title = head.strip()
                if source == "Google News":
                    source = tail.strip()

        raw_desc = _clean_text(item.findtext("description"))
        # Google News descriptions repeat "<title> <source>"; omit redundant clones.
        if default_source == "Google News" and (
            not raw_desc or raw_desc.lower().startswith(title[:30].lower())
        ):
            summary = ""
        else:
            summary = raw_desc

        image_url = ""
        media = item.find(f"{mrss_ns}content")
        if media is not None:
            image_url = _safe_url(media.attrib.get("url"))

        pub_ts, pub_display = _parse_pubdate(item.findtext("pubDate"))
        combined_lower = f"{title} {summary}".lower()
        sectors = _match_sectors(combined_lower)
        signal = _classify_signal(combined_lower)
        relevance = _relevance_score(combined_lower, sectors, pub_ts)

        norm_key = _ALPHA_RE.sub("", title.lower()).strip()
        article_id = hashlib.sha1(norm_key.encode("utf-8")).hexdigest()[:12]

        articles.append(
            NewsArticle(
                id=article_id,
                title=title,
                url=link,
                source=source,
                published_ts=pub_ts,
                published_display=pub_display,
                summary=summary,
                image_url=image_url,
                sectors=sectors,
                signal=signal,
                relevance_score=relevance,
            )
        )

    return articles


def _fetch_single_feed(feed_label: str, url: str, timeout: int = 6) -> list[NewsArticle]:
    resp = requests.get(url, headers=REQUEST_HEADERS, timeout=timeout)
    resp.raise_for_status()
    return parse_rss_items(resp.text, feed_label)


def _deduplicate_articles(articles: list[NewsArticle]) -> list[NewsArticle]:
    seen_ids: set[str] = set()
    seen_prefixes: set[str] = set()
    unique: list[NewsArticle] = []

    # Sort newest + highest relevance first before deduplication so best version wins.
    ordered = sorted(
        articles,
        key=lambda a: (a.published_ts, a.relevance_score, bool(a.summary)),
        reverse=True,
    )
    for art in ordered:
        prefix = _ALPHA_RE.sub("", art.title.lower())[:48].strip()
        if art.id in seen_ids or (prefix and prefix in seen_prefixes):
            continue
        seen_ids.add(art.id)
        if prefix:
            seen_prefixes.add(prefix)
        unique.append(art)
    return unique


def _save_disk_cache(articles: list[NewsArticle], fetched_at: float) -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fetched_at": fetched_at,
            "articles": [asdict(a) for a in articles[:80]],
        }
        CACHE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def _load_disk_cache() -> tuple[list[NewsArticle], float | None]:
    if not CACHE_PATH.is_file():
        return [], None
    try:
        payload = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        fetched_at = float(payload.get("fetched_at", 0.0)) or None
        articles = [NewsArticle(**row) for row in payload.get("articles", [])]
        return articles, fetched_at
    except Exception:
        return [], None


def fetch_live_news(
    selected_sectors: tuple[str, ...] = (),
    custom_query: str = "",
    product_queries: tuple[str, ...] = (),
    max_items: int = 80,
) -> dict[str, object]:
    """Fetch, enrich, and return live India trade & sector news with cache fallback."""
    feed_specs = _build_feed_specs(selected_sectors, custom_query, product_queries)
    collected: list[NewsArticle] = []
    errors: list[str] = []

    with ThreadPoolExecutor(max_workers=min(6, len(feed_specs))) as pool:
        futures = {
            pool.submit(_fetch_single_feed, label, url): label for label, url in feed_specs
        }
        for fut in as_completed(futures):
            label = futures[fut]
            try:
                collected.extend(fut.result())
            except Exception as exc:
                errors.append(f"{label}: {type(exc).__name__}")

    now_ts = datetime.now(timezone.utc).timestamp()
    if collected:
        deduped = _deduplicate_articles(collected)[:max_items]
        _save_disk_cache(deduped, now_ts)
        return {
            "articles": deduped,
            "status": "live",
            "fetched_at": now_ts,
            "errors": errors,
        }

    cached_articles, cached_ts = _load_disk_cache()
    if cached_articles:
        return {
            "articles": cached_articles[:max_items],
            "status": "cached",
            "fetched_at": cached_ts or now_ts,
            "errors": errors,
        }

    return {
        "articles": [],
        "status": "offline",
        "fetched_at": now_ts,
        "errors": errors,
    }


def build_sector_context(
    sector_trends: pd.DataFrame | None,
    geo_features: pd.DataFrame | None,
) -> dict[str, dict[str, float]]:
    """Map each sector name to its 5-year export growth (%) and avg geopolitical risk."""
    context: dict[str, dict[str, float]] = {}
    if sector_trends is not None and not sector_trends.empty:
        for _, row in sector_trends.iterrows():
            sector = str(row.get("sector_name", "")).strip()
            if not sector:
                continue
            context[sector] = {
                "export_change_pct": float(row.get("export_change_pct", 0.0)),
                "recent_exports_bn": float(row.get("recent_exports", 0.0)) / 1e9,
            }

    if geo_features is not None and not geo_features.empty and "sector" in geo_features.columns:
        geo_avg = (
            geo_features.groupby("sector", as_index=True)["geopolitical_exposure"]
            .mean()
            .to_dict()
        )
        for sector, gpr in geo_avg.items():
            entry = context.setdefault(str(sector), {})
            entry["avg_geo_exposure"] = float(gpr)

    return context


def annotate_product_matches(
    articles: list[NewsArticle],
    ranked_df: pd.DataFrame | None,
    max_candidates: int = 10,
) -> list[NewsArticle]:
    """Tag live articles that mention keywords from the top predicted products."""
    if ranked_df is None or ranked_df.empty:
        return articles

    candidates: list[tuple[str, str, list[str]]] = []
    for _, row in ranked_df.head(max_candidates).iterrows():
        code = str(row.get("product", "")).strip()
        name = str(row.get("name", "")).strip()
        kws = extract_product_keywords(name)
        if code and kws:
            candidates.append((code, product_short_name(name, 30), kws))

    if not candidates:
        return articles

    out: list[NewsArticle] = []
    for art in articles:
        if art.kind == "project":
            out.append(art)
            continue
        text_lower = f"{art.title} {art.summary}".lower()
        matches: list[str] = []
        for code, short, kws in candidates:
            if any(re.search(rf"\b{re.escape(kw)}\b", text_lower) for kw in kws):
                matches.append(f"HS {code} · {short}")
        if matches:
            updated = NewsArticle(**{**asdict(art), "matched_products": matches[:2], "relevance_score": round(art.relevance_score + 2.5 * len(matches), 2)})
            out.append(updated)
        else:
            out.append(art)
    return out


def generate_project_news(
    *,
    model: str | None = None,
    asof_year: int | None = None,
    selected_sectors: list[str] | None = None,
    ranked_df: pd.DataFrame | None = None,
    metrics: pd.DataFrame | None = None,
    labels: pd.DataFrame | None = None,
    products: pd.DataFrame | None = None,
    india_rca: pd.DataFrame | None = None,
    sector_trends: pd.DataFrame | None = None,
    geo_features: pd.DataFrame | None = None,
) -> list[NewsArticle]:
    """Synthesize dynamic intelligence news briefs directly from project models & data."""
    now_ts = datetime.now(timezone.utc).timestamp()
    now_display = datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC")
    active_sectors = list(selected_sectors or [])
    briefs: list[NewsArticle] = []

    def _add_brief(
        key: str,
        title: str,
        summary: str,
        signal: str,
        source: str,
        sectors: list[str],
        offset_sec: int,
        relevance: float,
        matched_products: list[str] | None = None,
        metric_badge: str = "",
    ) -> None:
        briefs.append(
            NewsArticle(
                id=hashlib.sha1(key.encode("utf-8")).hexdigest()[:12],
                title=title,
                url="",
                source=source,
                published_ts=now_ts - offset_sec,
                published_display=now_display,
                summary=summary,
                image_url="",
                sectors=sectors,
                signal=signal,
                relevance_score=relevance,
                kind="project",
                matched_products=matched_products or [],
                metric_badge=metric_badge,
            )
        )

    # 1. Top predicted opportunity & Top-3 basket for current sidebar filters
    if ranked_df is not None and not ranked_df.empty and model and asof_year is not None:
        top1 = ranked_df.iloc[0]
        p1_code = str(top1["product"])
        p1_short = product_short_name(str(top1.get("name", p1_code)), 46)
        p1_sector = str(top1.get("sector", ""))
        scope = "Filtered Sector" if active_sectors else "All India"
        _add_brief(
            key=f"proj-top1-{model}-{asof_year}-{p1_code}",
            title=f"{model.upper()} #1 Pick ({asof_year}): {p1_short} leads India diversification",
            summary=(
                f"HS {p1_code} ({p1_sector}) ranks #1 ({scope}) with feasibility "
                f"{float(top1['score']):.3f}, PCI {float(top1['pci_latest']):.2f}, and "
                f"rank_score {float(top1['rank_score']):.4f}."
            ),
            signal="Model Signal",
            source=f"Model · {model}",
            sectors=[p1_sector] if p1_sector else [],
            offset_sec=120,
            relevance=18.0,
            matched_products=[f"HS {p1_code} · {p1_short}"],
            metric_badge=f"Rank #1 · Score {float(top1['score']):.3f}",
        )

        if len(ranked_df) >= 3:
            top3 = ranked_df.head(3)
            basket = "; ".join(
                f"#{int(r['rank'])} HS {r['product']} ({product_short_name(str(r['name']), 24)}, {float(r['score']):.2f})"
                for _, r in top3.iterrows()
            )
            sectors_top3 = list(dict.fromkeys(str(s) for s in top3["sector"].dropna()))[:2]
            _add_brief(
                key=f"proj-top3-{model}-{asof_year}-{'-'.join(top3['product'].astype(str))}",
                title=f"Top-3 Predicted Basket ({model}, {asof_year}): {p1_short} & peers",
                summary=f"Leading diversification candidates by rank_score: {basket}.",
                signal="Model Signal",
                source=f"Ranking · {asof_year}",
                sectors=sectors_top3,
                offset_sec=600,
                relevance=15.5,
                matched_products=[f"HS {r['product']} · {product_short_name(str(r['name']), 24)}" for _, r in top3.iloc[:2].iterrows()],
                metric_badge=f"Top-3 avg score {float(top3['score'].mean()):.3f}",
            )

    # 2. Backtest precision, lift & actual emerged hits
    if metrics is not None and not metrics.empty and model and asof_year is not None:
        m_rows = metrics[
            (metrics["model"] == model)
            & (metrics["subset"] == "india")
            & (metrics["asof_year"] <= int(asof_year))
        ].sort_values("asof_year")
        if not m_rows.empty:
            mr = m_rows.iloc[-1]
            eval_yr = int(mr["asof_year"])
            lift_val = float(mr.get("lift", 0.0))
            p20_val = float(mr.get("Precision@20", 0.0))
            prauc_val = float(mr.get("PR-AUC", 0.0))
            hits_note = ""
            hit_sectors: list[str] = []
            if labels is not None and products is not None:
                pos = labels[(labels["asof_year"] == eval_yr) & (labels["label"] == 1)]
                if not pos.empty:
                    pos_named = pos.merge(products[["product", "name", "sector"]], on="product", how="left")
                    sample_hits = ", ".join(
                        f"HS {r['product']} ({product_short_name(str(r['name']), 20)})"
                        for _, r in pos_named.head(2).iterrows()
                    )
                    hits_note = f" Emerged hits in window: {sample_hits}."
                    hit_sectors = list(dict.fromkeys(str(s) for s in pos_named["sector"].dropna()))[:2]
            _add_brief(
                key=f"proj-backtest-{model}-{eval_yr}",
                title=f"{model.upper()} delivers {lift_val:.1f}× lift over base rate in {eval_yr} India backtest",
                summary=f"India validation metrics: Precision@20 = {p20_val:.2f}, PR-AUC = {prauc_val:.3f}.{hits_note}",
                signal="Policy & Tariff" if lift_val < 5 else "Model Signal",
                source="Backtest Audit",
                sectors=hit_sectors,
                offset_sec=1200,
                relevance=14.0,
                metric_badge=f"{lift_val:.1f}× Lift · P@20 {p20_val:.2f}",
            )

    # 3. Latest India RCA3 momentum mover (e.g., 2021 -> 2024)
    if india_rca is not None and not india_rca.empty and products is not None:
        latest_yr = int(india_rca["year"].max())
        prev_yr = latest_yr - 3
        now_df = india_rca[india_rca["year"] == latest_yr].set_index("product")
        prev_df = india_rca[india_rca["year"] == prev_yr].set_index("product")
        if not now_df.empty and not prev_df.empty:
            movers = now_df[["rca3", "export_value"]].join(
                prev_df[["rca3"]], lsuffix="_now", rsuffix="_prev"
            ).dropna()
            movers["rca3_gain"] = movers["rca3_now"] - movers["rca3_prev"]
            movers = movers.reset_index().merge(products[["product", "name", "sector"]], on="product", how="left")
            if active_sectors:
                sub = movers[movers["sector"].isin(active_sectors)]
                if not sub.empty:
                    movers = sub
            movers = movers.sort_values("rca3_gain", ascending=False)
            if not movers.empty:
                mv = movers.iloc[0]
                mv_short = product_short_name(str(mv.get("name", mv["product"])), 40)
                mv_sector = str(mv.get("sector", ""))
                _add_brief(
                    key=f"proj-rca-mover-{latest_yr}-{mv['product']}",
                    title=f"{latest_yr} RCA Momentum: {mv_short} surged +{float(mv['rca3_gain']):.2f} in 3-yr RCA",
                    summary=(
                        f"HS {mv['product']} ({mv_sector}) climbed from RCA3 {float(mv['rca3_prev']):.2f} "
                        f"in {prev_yr} to {float(mv['rca3_now']):.2f} in {latest_yr}."
                    ),
                    signal="RCA Momentum",
                    source=f"Trade RCA · {latest_yr}",
                    sectors=[mv_sector] if mv_sector else [],
                    offset_sec=900,
                    relevance=16.0,
                    matched_products=[f"HS {mv['product']} · {mv_short}"],
                    metric_badge=f"RCA3 +{float(mv['rca3_gain']):.2f}",
                )

    # 4. 5-Year Sector Export Trend highlight
    if sector_trends is not None and not sector_trends.empty:
        st_df = sector_trends.copy()
        if active_sectors:
            sub = st_df[st_df["sector_name"].isin(active_sectors)]
            if not sub.empty:
                st_df = sub
        leader = st_df.sort_values("export_change_pct", ascending=False).iloc[0]
        sec_name = str(leader["sector_name"])
        sec_short = str(SECTOR_PROFILES.get(sec_name, {}).get("short", sec_name))
        pct = float(leader["export_change_pct"])
        rec_bn = float(leader["recent_exports"]) / 1e9
        _add_brief(
            key=f"proj-sector-lead-{sec_name}",
            title=f"5-Year Sector Leader: {sec_short} exports expanded {pct:+.1f}%",
            summary=(
                f"Recent 5-year average exports in {sec_name} reached ${rec_bn:.1f}B "
                f"({pct:+.1f}% vs. prior 5-year window)."
            ),
            signal="Export Boost" if pct >= 0 else "Geo & Supply Risk",
            source="Sector Tracker",
            sectors=[sec_name],
            offset_sec=1800,
            relevance=13.5,
            metric_badge=f"${rec_bn:.1f}B · {pct:+.1f}%",
        )

    # 5. Geopolitical partner exposure watch
    if geo_features is not None and not geo_features.empty:
        gf = geo_features.copy()
        if active_sectors:
            sub = gf[gf["sector"].isin(active_sectors)]
            if not sub.empty:
                gf = sub
        top_geo = gf.sort_values("geopolitical_exposure", ascending=False).iloc[0]
        g_code = str(top_geo["product"])
        g_short = product_short_name(str(top_geo.get("name", g_code)), 40)
        g_sec = str(top_geo.get("sector", ""))
        gpr = float(top_geo["geopolitical_exposure"])
        partner = str(top_geo.get("top_importer_country", "Top partner"))
        share = float(top_geo.get("top_importer_share", 0.0))
        _add_brief(
            key=f"proj-geo-{g_code}",
            title=f"Partner Geo Risk Watch: {g_short} records {gpr:.1f} GPR exposure",
            summary=(
                f"HS {g_code} ({g_sec}) carries elevated import-partner geopolitical risk; "
                f"{partner} represents {share:.1%} of global import demand."
            ),
            signal="Geo & Supply Risk",
            source="GPR Exposure",
            sectors=[g_sec] if g_sec else [],
            offset_sec=2400,
            relevance=13.0,
            matched_products=[f"HS {g_code} · {g_short}"],
            metric_badge=f"GPR {gpr:.1f} · {partner} {share:.0%}",
        )

    return briefs


def filter_articles(
    articles: list[NewsArticle],
    topic: str,
    selected_sectors: list[str],
    search_text: str = "",
    signal_filter: str = "All",
    source_filter: str = "All",
) -> list[NewsArticle]:
    """Apply interactive UI filters and rank articles for display."""
    out = list(articles)

    if topic == "Project Signals":
        out = [a for a in out if a.kind == "project"]
    elif topic == "Selected Sectors" and selected_sectors:
        sel = set(selected_sectors)
        sector_matched = [a for a in out if sel.intersection(a.sectors)]
        if sector_matched:
            out = sector_matched
    elif topic == "Exports & Deals":
        out = [a for a in out if a.signal in {"Export Boost", "RCA Momentum"}]
    elif topic == "Policy & PLI":
        out = [a for a in out if a.signal == "Policy & Tariff"]
    elif topic == "Geo & Supply Risk":
        out = [a for a in out if a.signal == "Geo & Supply Risk"]

    if signal_filter != "All":
        out = [a for a in out if a.signal == signal_filter]

    if source_filter != "All":
        out = [a for a in out if a.source == source_filter]

    q = search_text.strip().lower()
    if q:
        out = [
            a
            for a in out
            if q in a.title.lower()
            or q in a.summary.lower()
            or any(q in s.lower() for s in a.sectors)
            or any(q in mp.lower() for mp in a.matched_products)
        ]

    # Prioritize sidebar sector matches, predicted-product matches, and recency/relevance.
    sel_set = set(selected_sectors)
    out.sort(
        key=lambda a: (
            1 if sel_set and sel_set.intersection(a.sectors) else 0,
            1 if a.matched_products else 0,
            a.published_ts + a.relevance_score * 1800.0,
        ),
        reverse=True,
    )

    # In "Project + Live" mode, interleave top project signals and top live stories
    # so the visible 3-card row always showcases both project predictions and live news.
    if topic == "Project + Live":
        proj = [a for a in out if a.kind == "project"]
        live = [a for a in out if a.kind != "project"]
        blended: list[NewsArticle] = []
        max_len = max(len(proj), len(live))
        for i in range(max_len):
            if i < len(proj):
                blended.append(proj[i])
            if i < len(live):
                blended.append(live[i])
        return blended

    return out
