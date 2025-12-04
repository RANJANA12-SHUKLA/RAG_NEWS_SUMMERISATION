# step2_collect_and_preprocess.py

import feedparser
from newspaper import Article
from bs4 import BeautifulSoup
import requests
import re
import json
import time
from pathlib import Path

# ---------- CONFIG ----------
OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)

RAW_JSON = OUTPUT_DIR / "raw_articles.json"
CHUNKED_JSON = OUTPUT_DIR / "chunked_articles.json"

CHUNK_SIZE = 500  # ~500 words per chunk
CHUNK_OVERLAP = 50

RSS_FEEDS = [
    "https://timesofindia.indiatimes.com/rssfeedstopstories.cms",
    "https://feeds.bbci.co.uk/news/world/rss.xml",
    "https://indianexpress.com/section/india/feed/",
    "https://www.thehindu.com/news/national/feeder/default.rss"
]

# ---------- FUNCTIONS ----------

def fetch_full_article(url, retries=2, delay=2):
    """Try to fetch full article text; fallback to HTML <p> tags if newspaper3k fails."""
    try:
        article = Article(url)
        article.download()
        article.parse()
        if article.text.strip():
            return article.text
    except Exception:
        pass

    # Retry fallback
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
            paragraphs = [p.get_text() for p in soup.find_all("p")]
            if paragraphs:
                return "\n".join(paragraphs)
        except Exception:
            time.sleep(delay)

    return None


def clean_text(text):
    """Remove unwanted characters, multiple spaces, and normalize."""
    text = re.sub(r"\s+", " ", text)  # collapse whitespace
    text = text.strip()
    return text


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping chunks for embeddings."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += size - overlap
    return chunks


def fetch_rss_articles(rss_urls):
    """Fetch and clean articles from RSS feeds, try full text if possible."""
    articles = []
    for rss_url in rss_urls:
        print(f"\n📡 Fetching RSS feed: {rss_url}")
        feed = feedparser.parse(rss_url)

        for entry in feed.entries:
            url = entry.link
            title = entry.title
            print(f"   → Processing: {title}")

            # Try full text
            full_text = fetch_full_article(url)
            if not full_text:
                print(f"      Using RSS summary instead (failed full text).")
                full_text = getattr(entry, "summary", "")

            full_text = clean_text(full_text)
            if full_text:
                articles.append({
                    "title": clean_text(title),
                    "url": url,
                    "published": getattr(entry, "published", ""),
                    "source": rss_url,
                    "content": full_text
                })
    return articles


# ---------- MAIN PIPELINE ----------

if __name__ == "__main__":
    all_articles = fetch_rss_articles(RSS_FEEDS)

    print(f"\n Total articles collected: {len(all_articles)}")

    # Save raw articles
    with open(RAW_JSON, "w", encoding="utf-8") as f:
        json.dump(all_articles, f, ensure_ascii=False, indent=2)
    print(f" Saved cleaned articles → {RAW_JSON}")

    # Create chunked version
    chunked_data = []
    for art in all_articles:
        chunks = chunk_text(art["content"])
        for i, chunk in enumerate(chunks):
            chunked_data.append({
                "title": art["title"],
                "url": art["url"],
                "published": art["published"],
                "source": art["source"],
                "chunk_id": i + 1,
                "content": chunk
            })

    with open(CHUNKED_JSON, "w", encoding="utf-8") as f:
        json.dump(chunked_data, f, ensure_ascii=False, indent=2)
    print(f" Saved chunked articles → {CHUNKED_JSON}")
