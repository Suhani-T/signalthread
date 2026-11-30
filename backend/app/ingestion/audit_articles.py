from collections import defaultdict
from urllib.parse import urlparse

from sqlmodel import Session, select

from backend.app.database.connection import engine
from backend.app.database.models import Article


def is_valid_url(url):
    if not url:
        return False

    try:
        parsed = urlparse(url)

        return (
            parsed.scheme in ("http", "https")
            and bool(parsed.netloc)
            and " " not in url
        )

    except Exception:
        return False


# def get_embedding_text(article):
#     title = (article.title or "").strip()
#     description = (article.description or "").strip()

#     return f"{title}. {description}".strip(" .")

def get_embedding_text(article):
    title = (article.title or "").strip()
    description = (article.description or "").strip()
    content = (article.content or "").strip()

    return f"{title}. {description}. {content}".strip(" .")


def audit_articles():
    with Session(engine) as session:
        articles = session.exec(
            select(Article).order_by(Article.id)
        ).all()

    total = len(articles)

    duplicate_urls = defaultdict(list)

    missing_titles = []
    missing_descriptions = []
    invalid_urls = []
    missing_timestamps = []
    naive_timestamps = []
    whitespace_issues = []
    short_text_articles = []
    title_only_articles = []

    source_counts = defaultdict(int)

    for article in articles:
        source_counts[article.source] += 1

        # 1. Check duplicate URLs across all sources.
        if article.url:
            duplicate_urls[article.url].append(article)

        # 2. Check missing or empty titles.
        if not article.title or not article.title.strip():
            missing_titles.append(article)

        # 3. Check missing or empty descriptions.
        if not article.description or not article.description.strip():
            missing_descriptions.append(article)

        # 4. Check URL validity.
        if not is_valid_url(article.url):
            invalid_urls.append(article)

        # 5. Check publication timestamps.
        if article.published_at is None:
            missing_timestamps.append(article)

        elif article.published_at.tzinfo is None:
            naive_timestamps.append(article)

        # 6. Check text formatting.
        if article.title and article.title != " ".join(article.title.split()):
            whitespace_issues.append(article)

        if (
            article.description
            and article.description
            != " ".join(article.description.split())
        ):
            whitespace_issues.append(article)

        # 7. Check text available for embeddings.
        embedding_text = get_embedding_text(article)

        if len(embedding_text) < 50:
            short_text_articles.append(article)

        # if (
        #     article.title
        #     and article.title.strip()
        #     and not (article.description or "").strip()
        # ):
        #     title_only_articles.append(article)

        if (
            article.title
            and article.title.strip()
            and not (article.description or "").strip()
            and not (article.content or "").strip()
        ):
            title_only_articles.append(article)

    duplicate_groups = {
        url: records
        for url, records in duplicate_urls.items()
        if len(records) > 1
    }

    # Print overall summary.
    print("\n========== ARTICLE AUDIT ==========\n")

    print(f"Total articles: {total}")

    print("\nArticles by source:")

    for source, count in sorted(source_counts.items()):
        print(f"  {source}: {count}")

    print("\n========== DATA QUALITY ==========\n")

    print(f"Duplicate URL groups: {len(duplicate_groups)}")
    print(f"Articles with missing titles: {len(missing_titles)}")
    print(f"Articles with missing descriptions: {len(missing_descriptions)}")
    print(f"Articles with invalid URLs: {len(invalid_urls)}")
    print(f"Articles with missing timestamps: {len(missing_timestamps)}")
    print(f"Articles with naive timestamps: {len(naive_timestamps)}")
    print(f"Articles with whitespace issues: {len(whitespace_issues)}")
    print(f"Articles with short embedding text (<50 chars): {len(short_text_articles)}")
    print(f"Articles with title but no description: {len(title_only_articles)}")

    # Print duplicate URL details.
    if duplicate_groups:
        print("\n========== DUPLICATE URL DETAILS ==========\n")

        for url, records in duplicate_groups.items():
            print(f"\nURL: {url}")

            for article in records:
                print(
                    f"  ID: {article.id} | "
                    f"Source: {article.source} | "
                    f"Title: {article.title}"
                )

    # Print records that need investigation.
    def print_articles(label, records):
        if not records:
            return

        print(f"\n========== {label} ==========\n")

        for article in records[:20]:
            print(
                f"ID: {article.id} | "
                f"Source: {article.source} | "
                f"Title: {article.title}"
            )

        if len(records) > 20:
            print(f"... and {len(records) - 20} more")

    print_articles("MISSING TITLES", missing_titles)
    print_articles("INVALID URLS", invalid_urls)
    print_articles("MISSING TIMESTAMPS", missing_timestamps)
    print_articles("NAIVE TIMESTAMPS", naive_timestamps)
    print_articles("WHITESPACE ISSUES", whitespace_issues)
    print_articles("SHORT EMBEDDING TEXT", short_text_articles)

    print("\n========== AUDIT COMPLETE ==========\n")


if __name__ == "__main__":
    audit_articles()