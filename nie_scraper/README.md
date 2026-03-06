# NIE (nie.lk) Education Materials Scraper

Scrapes **English**, **Sinhala**, and **Tamil** education materials from **www.nie.lk** (National Institute of Education, Sri Lanka).  
**Grade 1 and Grade 2 content is excluded** from the link list and dataset.

## Setup

```bash
cd nie_scraper
pip install -r requirements.txt
```

## Usage

- **List all links** (no Grade 1 & 2):
  ```bash
  python nie_edu_scraper.py --list
  ```

- **Download PDFs and build dataset** (`output/nie_dataset.jsonl`):
  ```bash
  python nie_edu_scraper.py --fetch
  ```

- **Show dataset stats**:
  ```bash
  python nie_edu_scraper.py --stats
  ```

## Output

- `output/nie_dataset.jsonl` – One JSON object per line: `instruction`, `input`, `output`, `lang`, `subject`, `source`. Ready for fine-tuning or RAG indexing.
- `output/nie_stats.json` – Counts by language and subject.
- `output/pdf_cache/` – Cached PDFs (by URL hash).

## FlipHTML5 links

Links to `online.fliphtml5.com` are listed in the script but **not downloaded** (they require JavaScript). You can add a browser-based scraper later or use the PDF list only.

## Base domain

All PDF URLs use base domain: **https://www.nie.lk**
