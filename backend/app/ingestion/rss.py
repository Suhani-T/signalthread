
import re
import requests
import feedparser
from html import unescape

from datetime import datetime, timezone
from sqlmodel import Session, select

from backend.app.database.connection import engine
from backend.app.database.models import Article


RSS_FEEDS = {
    "Hugging Face": "https://huggingface.co/blog/feed.xml"
}


def clean_text(text):
    if not text:
        return None

    text = unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def parse_date(entry):
    published = entry.get("published_parsed")

    if published:
        return datetime(
            *published[:6],
            tzinfo=timezone.utc
        )

    return None


def ingest_rss_feed(source, feed_url):
    response = requests.get(
        feed_url,
        timeout=20,
        headers={"User-Agent": "SignalThread/1.0"}
    )
    response.raise_for_status()

    feed = feedparser.parse(response.content)

    if feed.bozo and not feed.entries:
        raise ValueError(f"Invalid RSS feed: {feed_url}")

    feed_title = feed.feed.get("title", source)

    added = 0
    skipped = 0
    seen_urls = set()

    with Session(engine) as session:

        for entry in feed.entries:
            title = clean_text(entry.get("title"))
            url = entry.get("link")

            if not title or not url:
                skipped += 1
                continue

            if url in seen_urls:
                skipped += 1
                continue

            seen_urls.add(url)

            existing = session.exec(
                select(Article).where(Article.url == url)
            ).first()

            if existing:
                skipped += 1
                continue

            description = clean_text(
                entry.get("summary", "")
            )

            content = None

            if entry.get("content"):
                content = clean_text(
                    entry.content[0].get("value", "")
                )

            article = Article(
                title=title,
                description=description,
                content=content,
                url=url,
                source=feed_title,
                published_at=parse_date(entry)
            )

            session.add(article)
            added += 1

        session.commit()

    return {
        "source": feed_title,
        "fetched": len(feed.entries),
        "added": added,
        "skipped": skipped
    }


def ingest_all_rss_feeds():
    results = []

    for source, feed_url in RSS_FEEDS.items():
        try:
            result = ingest_rss_feed(source, feed_url)
            results.append(result)

        except Exception as e:
            print(f"Error ingesting {source}: {e}")

    return results


if __name__ == "__main__":
    results = ingest_all_rss_feeds()

    for result in results:
        print(result)
