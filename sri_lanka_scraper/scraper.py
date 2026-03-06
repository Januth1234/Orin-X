"""
Sri Lanka Multi-Source Scraper
==============================
Scrapes ~100 sources: news, government, Wikipedia, education, archives.
Output: dataset.jsonl for model training / RAG.
Handles Sinhala, Tamil, English. Polite rate limiting, resume support.
"""

import re
import json
import time
import hashlib
import logging
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from sources import SOURCES, CONTENT_SELECTORS


def _normalize_source(s) -> dict:
    """Accept tuple (url, name, cat, lang) or dict."""
    if isinstance(s, dict):
        return s
    if isinstance(s, (list, tuple)) and len(s) >= 4:
        return {"url": s[0], "name": s[1], "category": s[2], "lang": s[3]}
    return s

SOURCES_NORM = [_normalize_source(s) for s in SOURCES]

# ---------------------------------------------------------------------------
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
DATASET_FILE = OUTPUT_DIR / "sri_lanka_dataset.jsonl"
STATS_FILE = OUTPUT_DIR / "sri_lanka_stats.json"
SEEN_FILE = OUTPUT_DIR / ".seen_urls.txt"

DELAY_SEC = 2.5
REQUEST_TIMEOUT = 25
MAX_ARTICLE_LINKS = 8
MIN_TEXT_LEN = 150
CHUNK_SIZE = 350
CHUNK_OVERLAP = 50

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; SriLankaEduBot/1.0; +https://github.com/srilanka-ai-scraper)"
    ),
    "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en,si,ta;q=0.9",
}

# Content selectors by site type (try in order)
NEWS_SELECTORS = [
    "article", ".article-body", ".article-content", ".post-content", ".story-body",
    ".content-body", ".entry-content", ".news-content", ".main-content",
    "[itemprop='articleBody']", ".article__body", ".news-detail", ".story-content",
    "#article-body", "#content-body", ".articleBody", ".news-body",
    "main article", ".single-post", ".news-article",
]
GOV_SELECTORS = [
    "main", ".main-content", "#content", ".content", "article",
    ".page-content", ".body-content", "#main", ".gov-content",
]
WIKI_SELECTORS = ["#mw-content-text", ".mw-parser-output"]
GENERIC_SELECTORS = ["main", "article", "#content", ".content", "body"]

# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

OUTPUT_DIR.mkdir(exist_ok=True)


def load_seen() -> set:
    if SEEN_FILE.exists():
        return set(SEEN_FILE.read_text(encoding="utf-8").splitlines())
    return set()


def mark_seen(url: str, seen: set):
    seen.add(url)
    with open(SEEN_FILE, "a", encoding="utf-8") as f:
        f.write(url + "\n")


def write_pair(pair: dict):
    with open(DATASET_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(pair, ensure_ascii=False) + "\n")


def clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    return text.strip()


def safe_get(url: str) -> requests.Response | None:
    try:
        r = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        r.encoding = r.apparent_encoding or "utf-8"
        return r
    except Exception as e:
        log.warning(f"  GET failed: {url[:60]}... - {e}")
        return None


def extract_content(soup: BeautifulSoup, selectors: list[str]) -> str:
    for sel in selectors:
        els = soup.select(sel)
        for el in els:
            # Remove script, style, nav
            for tag in el.find_all(["script", "style", "nav", "footer", "aside", "form"]):
                tag.decompose()
            text = el.get_text(separator=" ", strip=True)
            if len(text) >= MIN_TEXT_LEN:
                return clean(text)
    return ""


def get_selectors(category: str) -> list[str]:
    if category == "news":
        return NEWS_SELECTORS + GENERIC_SELECTORS
    if category == "gov":
        return GOV_SELECTORS + GENERIC_SELECTORS
    if category == "wiki":
        return WIKI_SELECTORS + GENERIC_SELECTORS
    return GENERIC_SELECTORS


def is_same_domain(url: str, base: str) -> bool:
    try:
        return urlparse(url).netloc == urlparse(base).netloc
    except Exception:
        return False


def extract_article_links(soup: BeautifulSoup, base_url: str, limit: int = MAX_ARTICLE_LINKS) -> list[str]:
    """Find likely article links from a homepage."""
    seen = set()
    links = []
    for a in soup.find_all("a", href=True):
        href = a.get("href", "").strip()
        if not href or href.startswith("#") or href.startswith("javascript:"):
            continue
        full = urljoin(base_url, href)
        if full in seen:
            continue
        if not is_same_domain(full, base_url):
            continue
        # Skip common non-article paths
        lower = full.lower()
        if any(x in lower for x in ["/tag/", "/category/", "/author/", "/login", "/register", "/search", ".pdf", ".jpg", ".png"]):
            continue
        text = (a.get_text() or "").strip()
        if len(text) < 15:
            continue
        seen.add(full)
        links.append(full)
        if len(links) >= limit:
            break
    return links


def chunk_text(text: str) -> list[str]:
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = " ".join(words[i : i + CHUNK_SIZE])
        if len(chunk.strip()) > 80:
            chunks.append(chunk.strip())
        i += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def make_qa(instruction: str, output: str, lang: str, source: str, subject: str = "general") -> dict:
    return {
        "instruction": instruction[:500],
        "input": "",
        "output": output,
        "lang": lang,
        "subject": subject,
        "source": source,
    }


def scrape_page(url: str, category: str, lang: str, source_name: str) -> int:
    """Scrape a single page and write chunks to dataset. Returns count of pairs written."""
    r = safe_get(url)
    if not r:
        return 0
    soup = BeautifulSoup(r.text, "html.parser")
    selectors = get_selectors(category)
    content = extract_content(soup, selectors)
    if not content:
        return 0
    count = 0
    title = ""
    for h in soup.find_all(["h1", "h2"]):
        t = (h.get_text() or "").strip()
        if len(t) > 10:
            title = t[:200]
            break
    if not title:
        title = source_name
    for chunk in chunk_text(content):
        pair = make_qa(
            instruction=f"{title} - summarize or explain.",
            output=chunk,
            lang=lang,
            source=url,
            subject=category,
        )
        write_pair(pair)
        count += 1
    return count


def run_fetch(max_sources: int | None = None, max_articles_per_source: int = 5):
    """Fetch all sources and build dataset."""
    seen = load_seen()
    total = 0
    stats = {"total": 0, "by_lang": {}, "by_category": {}, "sources_done": 0, "sources_failed": 0}

    sources = SOURCES_NORM[:max_sources] if max_sources else SOURCES_NORM
    for i, s in enumerate(sources):
        url = s["url"]
        name = s["name"]
        category = s["category"]
        lang = s.get("lang", "english")

        if url in seen:
            log.info(f"[{i+1}/{len(sources)}] Skip (seen): {name[:50]}")
            continue

        log.info(f"[{i+1}/{len(sources)}] Fetching: {name[:50]}...")
        r = safe_get(url)
        if not r:
            stats["sources_failed"] += 1
            time.sleep(DELAY_SEC)
            continue

        soup = BeautifulSoup(r.text, "html.parser")
        selectors = get_selectors(category)
        content = extract_content(soup, selectors)

        page_count = 0
        if content:
            title = name
            for h in soup.find_all(["h1", "h2"]):
                t = (h.get_text() or "").strip()
                if len(t) > 10:
                    title = t[:200]
                    break
            for chunk in chunk_text(content):
                pair = make_qa(
                    instruction=f"{title} - summarize or explain.",
                    output=chunk,
                    lang=lang,
                    source=url,
                    subject=category,
                )
                write_pair(pair)
                page_count += 1
                total += 1
                stats["total"] += 1
                stats["by_lang"][lang] = stats["by_lang"].get(lang, 0) + 1
                stats["by_category"][category] = stats["by_category"].get(category, 0) + 1

        # Optionally follow article links (for news)
        if category == "news" and page_count == 0:
            article_links = extract_article_links(soup, url, limit=max_articles_per_source)
            for alink in article_links:
                if alink in seen:
                    continue
                time.sleep(DELAY_SEC)
                c = scrape_page(alink, category, lang, name)
                if c > 0:
                    mark_seen(alink, seen)
                    total += c
                    stats["total"] += c
                    stats["by_lang"][lang] = stats["by_lang"].get(lang, 0) + c
                    stats["by_category"][category] = stats["by_category"].get(category, 0) + c

        mark_seen(url, seen)
        if page_count > 0:
            stats["sources_done"] += 1
        else:
            stats["sources_failed"] += 1

        time.sleep(DELAY_SEC)

    STATS_FILE.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    log.info(f"DONE - {total} chunks | by lang: {stats['by_lang']} | by category: {stats['by_category']}")
    return total


def run_list():
    """List all sources."""
    import sys
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    for i, s in enumerate(SOURCES_NORM, 1):
        print(f"{i:3}. [{s['category']:6}] [{s.get('lang','en'):7}] {s['url']}")


def run_stats():
    """Print dataset stats."""
    if not DATASET_FILE.exists():
        print("No dataset yet. Run --fetch first.")
        return
    stats = {"total": 0, "by_lang": {}, "by_subject": {}}
    with open(DATASET_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            stats["total"] += 1
            stats["by_lang"][obj.get("lang", "?")] = stats["by_lang"].get(obj.get("lang", "?"), 0) + 1
            stats["by_subject"][obj.get("subject", "?")] = stats["by_subject"].get(obj.get("subject", "?"), 0) + 1
    print(json.dumps(stats, indent=2, ensure_ascii=False))


def main():
    import argparse
    p = argparse.ArgumentParser(description="Sri Lanka Multi-Source Scraper")
    p.add_argument("--fetch", action="store_true", help="Fetch all sources and build dataset")
    p.add_argument("--list", action="store_true", help="List all sources")
    p.add_argument("--stats", action="store_true", help="Show dataset stats")
    p.add_argument("--max", type=int, default=None, help="Max sources to fetch (default: all)")
    p.add_argument("--articles", type=int, default=5, help="Max article links per news source")
    args = p.parse_args()

    if args.list:
        run_list()
        return
    if args.stats:
        run_stats()
        return
    if args.fetch:
        run_fetch(max_sources=args.max, max_articles_per_source=args.articles)
        return
    p.print_help()


if __name__ == "__main__":
    main()
