import json
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.request import Request, urlopen

from sqlmodel import Session, select

from backend.app.database.connection import engine
from backend.app.database.models import Article


BASE_URL = "https://hacker-news.firebaseio.com/v0"

class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    def get_text(self):
        return " ".join(self.parts).strip()


def clean_html(text):
    if not text:
        return None

    parser = TextExtractor()
    parser.feed(text)

    return parser.get_text()

def fetch_top_story_ids(limit=20):
    url = f"{BASE_URL}/topstories.json"

    request = Request(
        url,
        headers={"User-Agent": "SignalThread/0.1"}
    )

    with urlopen(request, timeout=15) as response:
        story_ids = json.loads(response.read().decode("utf-8"))

    return story_ids[:limit]

def fetch_story(story_id):
    url = f"{BASE_URL}/item/{story_id}.json"

    request = Request(
        url,
        headers={"User-Agent": "SignalThread/0.1"}
    )

    with urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))

def normalize_story(item):
    if not item:
        return None

    if item.get("type") != "story":
        return None

    if item.get("deleted") or item.get("dead"):
        return None

    title = item.get("title")

    if not title:
        return None

    url = item.get("url")

    if not url:
        url = (
            f"https://news.ycombinator.com/item"
            f"?id={item['id']}"
        )

    description = clean_html(item.get("text"))

    published_at = datetime.fromtimestamp(
        item["time"],
        tz=timezone.utc
    ) if item.get("time") else None

    return {
        "title": title,
        "description": description,
        "content": None,
        "url": url,
        "source": "hackernews",
        "published_at": published_at
    }

def fetch_hacker_news(limit=20):
    story_ids = fetch_top_story_ids(limit)

    articles = []

    for story_id in story_ids:
        try:
            item = fetch_story(story_id)
            article = normalize_story(item)

            if article:
                articles.append(article)

        except Exception as e:
            print(f"Failed to fetch story {story_id}: {e}")

    return articles

def save_articles(articles):
    inserted = 0
    skipped = 0

    if not articles:
        return inserted, skipped

    urls = [data["url"] for data in articles]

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
    articles = fetch_hacker_news(limit=20)

    print(f"\nFetched {len(articles)} articles")

    inserted, skipped = save_articles(articles)

    print(f"Inserted: {inserted}")
    print(f"Skipped: {skipped}")