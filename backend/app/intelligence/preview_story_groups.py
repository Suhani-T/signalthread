
from collections import defaultdict

from sqlmodel import Session, select
from sqlalchemy import func

from backend.app.database.connection import engine
from backend.app.database.models import Article


# Manually reviewed relationships.
# Format: (article_id_a, article_id_b, relationship_type)

REVIEWED_RELATIONSHIPS = [
    (230, 231, "duplicate"),
    (587, 595, "related"),
    (902, 900, "new_development"),
    (346, 329, "new_development"),
    (200, 196, "related"),
    (196, 192, "related"),
    (49, 35, "new_development"),
    (77, 69, "new_development"),
]


def build_story_groups():
    """
    Build connected article groups from reviewed relationships.
    This function does not modify the database.
    """

    adjacency = defaultdict(list)

    for article_a, article_b, relationship in REVIEWED_RELATIONSHIPS:
        adjacency[article_a].append((article_b, relationship))
        adjacency[article_b].append((article_a, relationship))

    groups = []
    visited = set()

    for article_id in adjacency:

        if article_id in visited:
            continue

        stack = [article_id]
        component = []
        visited.add(article_id)

        while stack:
            current = stack.pop()
            component.append(current)

            for neighbor, relationship in adjacency[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)

        groups.append(component)

    return groups


def choose_canonical_article(group, articles_by_id):
    """
    Choose the earliest published article as the canonical article.
    """

    return min(
        group,
        key=lambda article_id: (
            articles_by_id[article_id].published_at is None,
            articles_by_id[article_id].published_at
        )
    )


def main():

    groups = build_story_groups()

    article_ids = {
        article_id
        for group in groups
        for article_id in group
    }

    with Session(engine) as session:

        articles = session.exec(
            select(Article).where(Article.id.in_(article_ids))
        ).all()

        total_articles = session.exec(
            select(func.count(Article.id))
        ).one()

    articles_by_id = {
        article.id: article
        for article in articles
    }

    if len(articles_by_id) != len(article_ids):
        missing = article_ids - set(articles_by_id)
        raise ValueError(f"Articles not found: {missing}")

    print("\n" + "=" * 80)
    print("SIGNALTHREAD - STORY GROUPING PREVIEW")
    print("=" * 80)

    for index, group in enumerate(groups, start=1):

        canonical_id = choose_canonical_article(
            group,
            articles_by_id
        )

        canonical = articles_by_id[canonical_id]

        print("\n" + "-" * 80)
        print(f"STORY {index}")
        print(f"Canonical article: {canonical_id}")
        print(f"Story title: {canonical.title}")
        print(f"Articles in story: {len(group)}")

        for article_id in sorted(group):

            article = articles_by_id[article_id]

            relationship = (
                "canonical"
                if article_id == canonical_id
                else next(
                    relation
                    for a, b, relation in REVIEWED_RELATIONSHIPS
                    if (
                        (a == article_id and b in group)
                        or (b == article_id and a in group)
                    )
                )
            )

            print(f"\n  Article ID: {article_id}")
            print(f"  Title: {article.title}")
            print(f"  Relationship: {relationship}")
            print(f"  Published: {article.published_at}")

    print("\n" + "=" * 80)
    print("PREVIEW SUMMARY")
    print("=" * 80)
    # print(f"Stories detected: {len(groups)}")
    # print(f"Articles grouped: {len(article_ids)}")
    # print(f"Articles remaining ungrouped: {len(articles_by_id) * 0}")
    # print("\nNo database records were modified.")

    print(f"Total articles in database: {total_articles}")
    print(f"Stories detected: {len(groups)}")
    print(f"Articles grouped: {len(article_ids)}")
    print(
        f"Articles remaining ungrouped: "
        f"{total_articles - len(article_ids)}"
    )

    print("\nNo database records were modified.")

if __name__ == "__main__":
    main()
