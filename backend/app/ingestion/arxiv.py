import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from sqlmodel import Session, select

from backend.app.database.connection import engine
from backend.app.database.models import Article


BASE_URL = "https://export.arxiv.org/api/query"

ATOM_NAMESPACE = {
    "atom": "http://www.w3.org/2005/Atom"
}

CATEGORIES = [
    "cat:cs.AI",
    "cat:cs.LG",
    "cat:cs.CL"
]


def fetch_arxiv_feed(limit=20):
    query = " OR ".join(CATEGORIES)

    params = {
        "search_query": query,
        "start": 0,
        "max_results": limit,
        "sortBy": "submittedDate",
        "sortOrder": "descending"
    }

    url = f"{BASE_URL}?{urlencode(params)}"

    request = Request(
        url,
        headers={
            "User-Agent": "SignalThread/0.1"
        }
    )

    with urlopen(request, timeout=30) as response:
        xml_data = response.read()

    return ET.fromstring(xml_data)


def normalize_article(entry):
    title = entry.findtext(
        "atom:title",
        default="",
        namespaces=ATOM_NAMESPACE
    ).strip()

    summary = entry.findtext(
        "atom:summary",
        default="",
        namespaces=ATOM_NAMESPACE
    ).strip()

    published = entry.findtext(
        "atom:published",
        default=None,
        namespaces=ATOM_NAMESPACE
    )

    article_id = entry.findtext(
        "atom:id",
        default="",
        namespaces=ATOM_NAMESPACE
    ).strip()

    if not title or not article_id or not published:
        return None

    # extract the arXiv identifier from the entry URL.
    arxiv_id = article_id.rstrip("/").split("/abs/")[-1]

    # remove the version suffix so different versions
    # of the same paper use one canonical URL.
    arxiv_id = re.sub(r"v\d+$", "", arxiv_id)

    url = f"https://arxiv.org/abs/{arxiv_id}"

    published_at = datetime.fromisoformat(
        published.replace("Z", "+00:00")
    ).astimezone(timezone.utc)

    # clean extra whitespace in titles and abstracts.
    title = " ".join(title.split())
    summary = " ".join(summary.split())

    return {
        "title": title,
        "description": summary or None,
        "content": None,
        "url": url,
        "source": "arxiv",
        "published_at": published_at
    }


def fetch_arxiv_articles(limit=20):
    root = fetch_arxiv_feed(limit)

    entries = root.findall(
        "atom:entry",
        ATOM_NAMESPACE
    )

    articles = []

    for entry in entries:
        try:
            article = normalize_article(entry)

            if article:
                articles.append(article)

        except Exception as e:
            print(f"Failed to normalize an arXiv entry: {e}")

    return articles


def save_articles(articles):
    inserted = 0
    skipped = 0

    if not articles:
        return inserted, skipped

    urls = [article["url"] for article in articles]

    with Session(engine) as session:
        existing_urls = set(
            session.exec(
                select(Article.url).where(
                    Article.url.in_(urls)
                )
            ).all()
        )

        for data in articles:
            if data["url"] in existing_urls:
                skipped += 1
                continue

            session.add(Article(**data))
            existing_urls.add(data["url"])
            inserted += 1

        session.commit()

    return inserted, skipped


if __name__ == "__main__":
    articles = fetch_arxiv_articles(limit=20)

    print(f"\nFetched {len(articles)} arXiv papers")

    inserted, skipped = save_articles(articles)

    print(f"Inserted: {inserted}")
    print(f"Skipped: {skipped}")