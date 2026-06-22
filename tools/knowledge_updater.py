#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
knowledge_updater.py — self-improving knowledge pipeline for ai-model-quantization-pruning (idea #199).

This script keeps SECOND-KNOWLEDGE-BRAIN.md current by:
  1. Querying ArXiv Atom feeds for cs.LG / cs.AR / cs.CV papers.
  2. Optionally running WebSearch via configured providers (Serper, Bing) or a
     DuckDuckGo scraper fallback.
  3. Fetching authoritative domain pages (TensorRT, ARM, MLCommons, MLSys).
  4. Parsing title, authors, date, URL/DOI, abstract/snippet.
  5. Scoring entries by recency and domain-keyword relevance.
  6. Appending scored, de-duplicated, date-stamped entries to the brain.

Recommended schedule: weekly cron.
Graceful degradation: if optional dependencies or network are unavailable, the
script logs a warning and exits 0, leaving the existing brain intact.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import logging
import os
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

DEFAULT_BRAIN = Path(__file__).resolve().parent.parent / "SECOND-KNOWLEDGE-BRAIN.md"

ARXIV_CATEGORIES = ["cs.LG", "cs.AR", "cs.CV"]
ARXIV_FEED_URL = (
    "https://export.arxiv.org/api/query?search_query={query}"
    "&sortBy=submittedDate&sortOrder=descending&max_results={max_results}"
)

DOMAIN_SOURCES = [
    "https://arxiv.org/list/cs.LG/recent",
    "https://mlsys.org/",
    "https://developer.nvidia.com/tensorrt",
    "https://www.arm.com/developer",
    "https://mlcommons.org/",
]

DEFAULT_SEARCH_QUERIES = [
    "INT4 quantization LLM accuracy",
    "structured pruning hardware speedup",
    "knowledge distillation edge deployment",
    "mixed precision quantization aware training",
]

RELEVANCE_KEYWORDS = [
    "quantization",
    "pruning",
    "sparsity",
    "distillation",
    "knowledge distillation",
    "int8",
    "int4",
    "edge",
    "latency",
    "memory",
    "energy",
    "hardware",
    "mlperf",
    "roofline",
]

# HTTP client shim
USER_AGENT = "ai-model-quantization-pruning-knowledge-updater/1.0"

# ---------------------------------------------------------------------------
# Data structures and low-level helpers
# ---------------------------------------------------------------------------

@dataclass
class Entry:
    title: str
    authors: str
    date: str  # ISO-8601 date or YYYY-MM-DD
    url: str
    abstract: str
    source: str = "unknown"


def _url_hash(url: str) -> str:
    """Stable 16-char hex hash for de-duplication; trailing slashes ignored."""
    normalized = url.strip().lower().rstrip("/")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _existing_hashes(text: str) -> Set[str]:
    return set(re.findall(r"\u003c!--hash:([0-9a-f]{16})--\u003e", text))


def _http_get(url: str, timeout: float = 30.0, retries: int = 2) -> str:
    """Fetch a URL, preferring requests when installed, falling back to urllib."""
    try:
        import requests  # type: ignore
        for attempt in range(retries + 1):
            try:
                resp = requests.get(
                    url,
                    timeout=timeout,
                    headers={"User-Agent": USER_AGENT},
                )
                resp.raise_for_status()
                return resp.text
            except Exception as exc:
                if attempt == retries:
                    raise exc
                time.sleep(1.5 * (attempt + 1))
    except ImportError:
        pass

    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return response.read().decode("utf-8", errors="replace")
        except urllib.error.URLError as exc:
            if attempt == retries:
                raise exc
            time.sleep(1.5 * (attempt + 1))
    return ""


# ---------------------------------------------------------------------------
# Source implementations
# ---------------------------------------------------------------------------

class Source(ABC):
    """Abstract knowledge source."""

    @abstractmethod
    def fetch(self) -> List[Entry]:
        ...


class ArxivSource(Source):
    """Fetch recent papers from ArXiv Atom API."""

    def __init__(self, categories: Optional[List[str]] = None, max_results: int = 50):
        self.categories = categories or ARXIV_CATEGORIES
        self.max_results = max_results

    def fetch(self) -> List[Entry]:
        query = "+OR+".join(f"cat:{c}" for c in self.categories)
        url = ARXIV_FEED_URL.format(query=query, max_results=self.max_results)
        try:
            text = _http_get(url, timeout=30.0)
        except Exception as exc:
            logger.warning("ArXiv fetch failed: %s", exc)
            return []

        try:
            import feedparser  # type: ignore
            feed = feedparser.parse(text)
            entries: List[Entry] = []
            for item in feed.entries[: self.max_results]:
                link = item.get("link", "")
                if not link:
                    continue
                authors = ", ".join(a.get("name", "") for a in item.get("authors", [])) or "-"
                entries.append(
                    Entry(
                        title=item.get("title", "").strip().replace("\n", " "),
                        authors=authors,
                        date=item.get("published", "")[:10] or datetime.date.today().isoformat(),
                        url=link,
                        abstract=item.get("summary", "").strip()[:800],
                        source="arxiv",
                    )
                )
            return entries
        except ImportError:
            logger.info("feedparser not installed; using built-in Atom XML parser")

        try:
            return self._parse_atom(text)
        except Exception as exc:
            logger.warning("ArXiv Atom parsing failed: %s", exc)
            return []

    def _parse_atom(self, text: str) -> List[Entry]:
        root = ET.fromstring(text.encode("utf-8"))
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        entries: List[Entry] = []
        for entry in root.findall("atom:entry", ns):
            title_el = entry.find("atom:title", ns)
            link_el = entry.find("atom:link", ns)
            published_el = entry.find("atom:published", ns)
            summary_el = entry.find("atom:summary", ns)
            authors_els = entry.findall("atom:author/atom:name", ns)
            title = (title_el.text or "").strip().replace("\n", " ") if title_el is not None else ""
            link = link_el.attrib.get("href", "") if link_el is not None else ""
            date = (published_el.text or "")[:10] if published_el is not None else datetime.date.today().isoformat()
            summary = (summary_el.text or "").strip()[:800] if summary_el is not None else ""
            authors = ", ".join(a.text or "" for a in authors_els if a.text) or "-"
            if link:
                entries.append(
                    Entry(
                        title=title,
                        authors=authors,
                        date=date,
                        url=link,
                        abstract=summary,
                        source="arxiv",
                    )
                )
        return entries

class DomainSource(Source):
    """Fetch a small set of authoritative domain pages and record title + snippet."""

    def __init__(self, urls: Optional[List[str]] = None):
        self.urls = urls or DOMAIN_SOURCES

    def fetch(self) -> List[Entry]:
        entries: List[Entry] = []
        for url in self.urls:
            try:
                text = _http_get(url, timeout=20.0)
            except Exception as exc:
                logger.warning("Domain fetch failed for %s: %s", url, exc)
                continue
            title = self._extract_title(text) or url
            snippet = self._extract_description(text) or text[:400]
            entries.append(
                Entry(
                    title=title,
                    authors="-",
                    date=datetime.date.today().isoformat(),
                    url=url,
                    abstract=snippet.strip(),
                    source="domain",
                )
            )
        return entries

    @staticmethod
    def _extract_title(html: str) -> Optional[str]:
        m = re.search(r"\u003ctitle[^\u003e]*\u003e(.*?)\u003c/title\u003e", html, re.IGNORECASE | re.DOTALL)
        if m:
            return re.sub(r"\s+", " ", m.group(1).strip())
        return None

    @staticmethod
    def _extract_description(html: str) -> Optional[str]:
        patterns = [
            r'\u003cmeta[^\u003e]*name=["\']description["\'][^\u003e]*content=["\']([^"\']+)["\']',
            r'\u003cmeta[^\u003e]*content=["\']([^"\']+)["\'][^\u003e]*name=["\']description["\']',
        ]
        for pat in patterns:
            m = re.search(pat, html, re.IGNORECASE | re.DOTALL)
            if m:
                return re.sub(r"\s+", " ", m.group(1).strip())[:500]
        return None

class WebSearchSource(Source):
    """Run WebSearch via configured providers, falling back to DuckDuckGo HTML scraping."""

    def __init__(self, queries: Optional[List[str]] = None, max_results_per_query: int = 5):
        self.queries = queries or DEFAULT_SEARCH_QUERIES
        self.max_results_per_query = max_results_per_query

    def fetch(self) -> List[Entry]:
        providers: List[Tuple[str, Any]] = [
            ("serper", os.environ.get("SERPER_API_KEY")),
            ("bing", os.environ.get("BING_API_KEY")),
        ]
        for name, key in providers:
            if key:
                try:
                    return self._search_provider(name, key)
                except Exception as exc:
                    logger.warning("%s search failed: %s", name, exc)
                    continue
        try:
            return self._duckduckgo_fallback()
        except Exception as exc:
            logger.warning("DuckDuckGo fallback failed: %s", exc)
        return []

    def _search_provider(self, name: str, api_key: str) -> List[Entry]:
        entries: List[Entry] = []
        for q in self.queries:
            if name == "serper":
                url = "https://google.serper.dev/search"
                payload = {"q": q, "num": self.max_results_per_query}
                headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}
                import requests  # type: ignore
                resp = requests.post(url, json=payload, headers=headers, timeout=20.0)
                resp.raise_for_status()
                data = resp.json()
                for item in data.get("organic", [])[: self.max_results_per_query]:
                    entries.append(
                        Entry(
                            title=item.get("title", ""),
                            authors="-",
                            date=datetime.date.today().isoformat(),
                            url=item.get("link", ""),
                            abstract=item.get("snippet", "")[:500],
                            source="serper",
                        )
                    )
            elif name == "bing":
                url = "https://api.bing.microsoft.com/v7.0/search"
                for q in self.queries:
                    resp = _http_get(
                        f"{url}?q={urllib.parse.quote(q)}&count={self.max_results_per_query}",
                        timeout=20.0,
                    )
                    import json
                    data = json.loads(resp)
                    for item in data.get("webPages", {}).get("value", [])[: self.max_results_per_query]:
                        entries.append(
                            Entry(
                                title=item.get("name", ""),
                                authors="-",
                                date=datetime.date.today().isoformat(),
                                url=item.get("url", ""),
                                abstract=item.get("snippet", "")[:500],
                                source="bing",
                            )
                        )
        return entries

    def _duckduckgo_fallback(self) -> List[Entry]:
        """Best-effort DuckDuckGo HTML scraping. No API key required."""
        import urllib.parse
        entries: List[Entry] = []
        for q in self.queries:
            url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(q)
            try:
                html = _http_get(url, timeout=15.0)
            except Exception as exc:
                logger.warning("DuckDuckGo query failed for '%s': %s", q, exc)
                continue
            for m in re.finditer(
                r'class="result__a"[^\u003e]*href="([^"]+)"[^\u003e]*\u003e(.*?)\u003c/a\u003e',
                html,
                re.IGNORECASE | re.DOTALL,
            ):
                raw_href = m.group(1)
                title = re.sub(r"\u003c[^\u003e]+\u003e", "", m.group(2)).strip()
                # DuckDuckGo redirects via /l/?uddg=
                real_url = raw_href
                if "/l/?uddg=" in raw_href:
                    real_url = urllib.parse.unquote(raw_href.split("uddg=")[-1])
                entries.append(
                    Entry(
                        title=title,
                        authors="-",
                        date=datetime.date.today().isoformat(),
                        url=real_url,
                        abstract="",
                        source="duckduckgo",
                    )
                )
                if len(entries) >= self.max_results_per_query * len(self.queries):
                    break
        return entries

# ---------------------------------------------------------------------------
# Relevance scoring and append logic
# ---------------------------------------------------------------------------

def _parse_iso_date(date_str: str) -> Optional[datetime.date]:
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            return datetime.datetime.strptime(date_str.strip()[:19], fmt).date()
        except ValueError:
            continue
    return None


def relevance_score(entry: Entry) -> float:
    """Return a 0-1 score combining keyword relevance and recency."""
    blob = (entry.title + " " + entry.abstract).lower()
    hits = 0
    for kw in RELEVANCE_KEYWORDS:
        if kw.lower() in blob:
            hits += 1
    keyword_score = min(1.0, hits / max(1, len(RELEVANCE_KEYWORDS) * 0.25))

    parsed = _parse_iso_date(entry.date)
    if parsed:
        days_old = (datetime.date.today() - parsed).days
        recency_score = max(0.0, 1.0 - days_old / 365.0)
    else:
        recency_score = 0.5

    return round(0.6 * keyword_score + 0.4 * recency_score, 3)


def append_entries(brain_path: Path, entries: Iterable[Entry], dry_run: bool = False) -> Tuple[int, int]:
    """Append scored, de-duplicated entries. Returns (considered, appended)."""
    text = brain_path.read_text(encoding="utf-8") if brain_path.exists() else ""
    seen = _existing_hashes(text)
    today = datetime.date.today().isoformat()
    considered = 0
    appended = 0
    lines: List[str] = []

    for entry in entries:
        if not entry.url:
            continue
        considered += 1
        h = _url_hash(entry.url)
        if h in seen:
            continue
        seen.add(h)
        rel = relevance_score(entry)
        if rel < 0.05:
            continue
        lines.append(
            f"\n### [{today}] {entry.title}\n"
            f"- Authors: {entry.authors}\n"
            f"- Date: {entry.date}\n"
            f"- Venue/Source: {entry.url}\n"
            f"- Source type: {entry.source}\n"
            f"- Key finding: {entry.abstract[:300].strip()}\n"
            f"- Relevance score: {rel}\n"
            f"\u003c!--hash:{h}--\u003e\n"
        )
        appended += 1

    if appended and not dry_run:
        with open(brain_path, "a", encoding="utf-8") as f:
            f.write(f"\n\u003c!-- crawl {today}: +{appended} entries --\u003e\n")
            f.write("".join(lines))

    return considered, appended


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_update(
    brain_path: Path,
    queries: List[str],
    max_arxiv: int = 50,
    dry_run: bool = False,
) -> Dict[str, int]:
    """Run all sources and append new entries."""
    sources: List[Source] = [
        ArxivSource(max_results=max_arxiv),
        DomainSource(),
        WebSearchSource(queries=queries),
    ]
    all_entries: List[Entry] = []
    for source in sources:
        try:
            all_entries.extend(source.fetch())
        except Exception as exc:
            logger.warning("Source %s raised: %s", source.__class__.__name__, exc)

    considered, appended = append_entries(brain_path, all_entries, dry_run=dry_run)
    return {
        "fetched": len(all_entries),
        "considered": considered,
        "appended": appended,
        "brain": str(brain_path),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Knowledge brain updater")
    parser.add_argument("--brain", type=Path, default=DEFAULT_BRAIN, help="Path to SECOND-KNOWLEDGE-BRAIN.md")
    parser.add_argument("--max-arxiv", type=int, default=50, help="Max ArXiv entries to fetch")
    parser.add_argument("--dry-run", action="store_true", help="Do not write to brain")
    parser.add_argument("--query", action="append", help="Additional search query (can repeat)")
    parser.add_argument("--verbose", action="store_true", help="Debug logging")
    parser.add_argument("--offline", action="store_true", help="Skip all network calls (smoke test)")
    args = parser.parse_args(argv)

    if args.offline:
        logging.basicConfig(level=logging.INFO)
        logger.info("Offline smoke test: no network calls made.")
        return 0

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
    )

    queries = list(DEFAULT_SEARCH_QUERIES)
    if args.query:
        queries.extend(args.query)

    if not args.brain.exists():
        logger.error("Brain not found: %s", args.brain)
        return 1

    stats = run_update(args.brain, queries=queries, max_arxiv=args.max_arxiv, dry_run=args.dry_run)
    logger.info("Update stats: %s", stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
