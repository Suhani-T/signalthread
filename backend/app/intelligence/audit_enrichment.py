
import re
from collections import Counter, defaultdict

from sqlmodel import Session, select

from backend.app.database.connection import engine
from backend.app.database.models import Article


# Topics that are useful in some contexts but too broad
# to provide much personalization value on their own.
GENERIC_TOPICS = {
    "llms",
    "open source ai",
    "machine learning",
    "cloud computing",
}

# Detect quantities with units in article titles.
# Example: 180B, 32GB, 0.5B, 75%.
QUANTITY_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s?(?:B|M|K|GB|MB|TB|%)\b",
    re.IGNORECASE,
)


def get_summary_word_count(summary):
    return len(summary.split()) if summary else 0


def audit_article(article):
    issues = []

    summary = article.summary or ""
    topics = article.topics or []
    entities = article.entities or []

    word_count = get_summary_word_count(summary)

    # Completeness checks
    if not summary.strip():
        issues.append("Missing summary")

    if not topics:
        issues.append("Missing topics")

    if not entities:
        issues.append("Missing entities")

    # Summary length checks
    if summary and word_count < 25:
        issues.append(f"Very short summary ({word_count} words)")

    if word_count > 180:
        issues.append(f"Very long summary ({word_count} words)")

    # Duplicate metadata checks
    normalized_topics = [topic.strip().lower() for topic in topics]
    normalized_entities = [entity.strip().lower() for entity in entities]

    if len(normalized_topics) != len(set(normalized_topics)):
        issues.append("Duplicate topics")

    if len(normalized_entities) != len(set(normalized_entities)):
        issues.append("Duplicate entities")

    # Generic topic checks
    generic_topics = [
        topic for topic in topics
        if topic.strip().lower() in GENERIC_TOPICS
    ]

    if len(generic_topics) >= 2:
        issues.append(
            f"Multiple generic topics: {', '.join(generic_topics)}"
        )

    # Importance score validation
    if article.importance_score is None:
        issues.append("Missing importance score")
    elif not 0.0 <= article.importance_score <= 1.0:
        issues.append("Importance score outside 0-1")

    # Check whether quantities in the title appear in the summary.
    # This is a warning heuristic, not proof of an error.
    title_quantities = QUANTITY_PATTERN.findall(article.title or "")

    for quantity in title_quantities:
        if quantity.lower() not in summary.lower():
            issues.append(
                f"Title quantity may be missing from summary: {quantity}"
            )

    return {
        "id": article.id,
        "source": article.source,
        "title": article.title,
        "word_count": word_count,
        "importance": article.importance_score,
        "topics": topics,
        "issues": issues,
    }


def main():
    print("=" * 80)
    print("SIGNALTHREAD - ENRICHMENT QUALITY AUDIT")
    print("=" * 80)

    with Session(engine) as session:
        articles = session.exec(
            select(Article)
            .where(Article.summary.is_not(None))
            .order_by(Article.id)
        ).all()

        if not articles:
            print("\nNo enriched articles found.")
            return

        source_counts = Counter()
        source_flagged = Counter()
        topic_counts = Counter()
        topic_labels = {}
        importance_scores = []
        flagged_articles = []

        for article in articles:
            source_counts[article.source] += 1

            result = audit_article(article)

            for topic in result["topics"]:
                normalized = topic.strip().casefold()
                topic_counts[normalized] += 1
                topic_labels.setdefault(normalized, topic.strip())

            if result["importance"] is not None:
                importance_scores.append(result["importance"])

            if result["issues"]:
                flagged_articles.append(result)
                source_flagged[article.source] += 1

        # Overall statistics
        print(f"\nTotal enriched articles: {len(articles)}")
        print(f"Articles flagged for review: {len(flagged_articles)}")
        print(
            f"Articles with no automated warnings: "
            f"{len(articles) - len(flagged_articles)}"
        )

        # Source distribution
        print("\n" + "-" * 80)
        print("SOURCE DISTRIBUTION")
        print("-" * 80)

        for source, count in sorted(source_counts.items()):
            flagged = source_flagged[source]
            print(
                f"{source}: {count} enriched, "
                f"{flagged} flagged"
            )

        # Topic frequency
        print("\n" + "-" * 80)
        print("TOP 15 MOST FREQUENT TOPICS")
        print("-" * 80)

        for topic, count in topic_counts.most_common(15):
            print(f"{topic_labels[topic]}: {count}")

        print("\n" + "-" * 80)
        print("GENERIC TOPIC FREQUENCY")
        print("-" * 80)

        for topic in sorted(GENERIC_TOPICS):
            print(f"{topic}: {topic_counts[topic]}")

        # Importance distribution
        print("\n" + "-" * 80)
        print("IMPORTANCE SCORE DISTRIBUTION")
        print("-" * 80)

        if importance_scores:
            average = sum(importance_scores) / len(importance_scores)

            print(f"Minimum: {min(importance_scores):.2f}")
            print(f"Maximum: {max(importance_scores):.2f}")
            print(f"Average: {average:.2f}")

            buckets = {
                "0.0 - 0.2": 0,
                "0.2 - 0.4": 0,
                "0.4 - 0.6": 0,
                "0.6 - 0.8": 0,
                "0.8 - 1.0": 0,
            }

            for score in importance_scores:
                if score < 0.2:
                    buckets["0.0 - 0.2"] += 1
                elif score < 0.4:
                    buckets["0.2 - 0.4"] += 1
                elif score < 0.6:
                    buckets["0.4 - 0.6"] += 1
                elif score < 0.8:
                    buckets["0.6 - 0.8"] += 1
                else:
                    buckets["0.8 - 1.0"] += 1

            for bucket, count in buckets.items():
                print(f"{bucket}: {count}")

        # Manual review queue
        print("\n" + "=" * 80)
        print("MANUAL REVIEW QUEUE")
        print("=" * 80)

        if not flagged_articles:
            print("\nNo automated warnings detected.")
        else:
            for result in flagged_articles:
                print("\n" + "-" * 80)
                print(f"Article ID: {result['id']}")
                print(f"Source: {result['source']}")
                print(f"Title: {result['title']}")
                print(f"Summary words: {result['word_count']}")
                print(f"Importance: {result['importance']}")

                for issue in result["issues"]:
                    print(f"  [REVIEW] {issue}")

        print("\n" + "=" * 80)
        print("AUDIT COMPLETED - DATABASE WAS NOT MODIFIED")
        print("=" * 80)


if __name__ == "__main__":
    main()
