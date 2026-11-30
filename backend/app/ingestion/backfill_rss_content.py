
import time
import requests
import trafilatura

from sqlmodel import Session, select
from sqlalchemy import or_

from backend.app.database.connection import engine
from backend.app.database.models import Article


BATCH_SIZE = 100
MIN_CONTENT_LENGTH = 300
REQUEST_DELAY = 3

SOURCE = "Hugging Face - Blog"

HEADERS = {
    "User-Agent": "SignalThread/1.0"
}


def get_articles():

    with Session(engine) as session:
        articles = session.exec(
            select(Article)
            .where(
                Article.source == SOURCE,
                or_(
                    Article.content.is_(None),
                    Article.content == ""
                )
            )
            .order_by(Article.published_at.desc())
            .limit(BATCH_SIZE)
        ).all()

        return [
            {
                "id": article.id,
                "title": article.title,
                "url": article.url
            }
            for article in articles
        ]


def extract_article(session_http, url):

    response = session_http.get(
        url,
        headers=HEADERS,
        timeout=30
    )

    response.raise_for_status()

    content = trafilatura.extract(
        response.text,
        include_comments=False,
        include_tables=True,
        favor_recall=True
    )

    if not content:
        return None

    content = content.strip()

    if len(content) < MIN_CONTENT_LENGTH:
        return None

    return content


def save_updates(updates):

    if not updates:
        return 0

    updated = 0

    with Session(engine) as session:

        for article_id, content in updates:

            article = session.get(Article, article_id)

            if not article:
                continue

            # Never overwrite content that already exists.
            if article.content and article.content.strip():
                continue

            article.content = content
            session.add(article)
            updated += 1

        session.commit()

    return updated


def backfill_rss_content():

    articles = get_articles()

    if not articles:
        print("No articles require content extraction.")
        return

    print(f"\nArticles selected: {len(articles)}")
    print(f"Source: {SOURCE}")
    print("=" * 60)

    successful = 0
    failed = 0
    updates = []

    with requests.Session() as http:

        for index, article in enumerate(articles, start=1):

            print(
                f"\n[{index}/{len(articles)}] "
                f"{article['title']}"
            )

            try:
                content = extract_article(
                    http,
                    article["url"]
                )

                if not content:
                    print("FAILED: Empty or suspiciously short extraction.")
                    failed += 1
                    continue

                updates.append((article["id"], content))

                print(f"Extracted: {len(content)} characters")
                successful += 1

            except requests.RequestException as e:
                print(f"REQUEST ERROR: {e}")
                failed += 1

                if isinstance(e, requests.HTTPError):
                    if e.response is not None and e.response.status_code == 429:
                        print("Rate limited. Waiting 60 seconds...")
                        time.sleep(60)

            except Exception as e:
                print(f"ERROR: {e}")
                failed += 1

            # Save every 10 successful extractions.
            if len(updates) >= 10:
                saved = save_updates(updates)
                print(f"Saved {saved} articles to database.")
                updates.clear()

            time.sleep(REQUEST_DELAY)

    # Save remaining successful extractions.
    saved = save_updates(updates)

    print("\n" + "=" * 60)
    print("BACKFILL COMPLETE")
    print(f"Articles attempted: {len(articles)}")
    print(f"Successful extractions: {successful}")
    print(f"Failed extractions: {failed}")
    print(f"Articles saved in final batch: {saved}")
    print("=" * 60)


if __name__ == "__main__":
    backfill_rss_content()
