# Sri Lanka Multi-Source Scraper

Scrapes ~100 sources (news, government, Wikipedia, education, archives) for Sinhala, Tamil, and English content. Output: `dataset.jsonl` for AI model training / RAG.

## Sources (100+ URLs)

| Category | Count | Examples |
|----------|-------|----------|
| **News** | 30+ | Ada Derana, Hiru, Lankadeepa, Virakesari, BBC Sinhala/Tamil, Daily Mirror |
| **Government** | 16 | gov.lk, Parliament, CBSL, MOE, E-Thaksalawa, Tamil Nadu gov |
| **Wikipedia** | 9 | Sinhala/Tamil Wikipedia, Wiktionary, Wikisource, Wikibooks |
| **Education** | 8 | NIE, Tamil Virtual Academy, Universities, UGC |
| **Archives** | 14 | Project Madurai, Thirukkural, Internet Archive, SilvaLeela |
| **Social** | 4 | Reddit r/Sinhala, r/Tamil, Quora |

## Setup

```bash
cd sri_lanka_scraper
pip install -r requirements.txt
```

## Usage

```bash
# List all 100 sources
python scraper.py --list

# Fetch all sources and build dataset (polite: 2.5s delay between requests)
python scraper.py --fetch

# Fetch only first 10 sources (for testing)
python scraper.py --fetch --max 10

# Fetch more article links per news source (default: 5)
python scraper.py --fetch --articles 8

# Show dataset stats
python scraper.py --stats
```

## Output

- **`output/sri_lanka_dataset.jsonl`** – One JSON object per line: `instruction`, `output`, `lang`, `subject`, `source`
- **`output/sri_lanka_stats.json`** – Total chunks, by language, by category
- **`output/.seen_urls.txt`** – Resume support (skips already-fetched URLs)

## Features

- **Polite scraping**: 2.5s delay, standard User-Agent
- **Resume support**: Skips URLs in `.seen_urls.txt`
- **Site-type extractors**: News, gov, wiki use different content selectors
- **Article discovery**: For news homepages, follows article links (up to 5–8 per source)
- **Domain overrides**: Per-site CSS selectors in `sources.CONTENT_SELECTORS`
- **Sinhala/Tamil/English**: UTF-8 throughout

## Merge with NIE Dataset

To combine with the NIE education scraper output:

```bash
# After running both scrapers
type nie_scraper\output\nie_dataset.jsonl sri_lanka_scraper\output\sri_lanka_dataset.jsonl > combined_dataset.jsonl
```
