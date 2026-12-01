
from collections import defaultdict

from sqlmodel import Session, select

from backend.app.database.connection import engine
from backend.app.database.models import (
    Article,
    Story,
    ArticleStory,
)


# Each group has:
# one canonical article ID
# and article IDs and their database relationship types
#
# The canonical article uses "related" because "canonical"
# is not an allowed relationship_type in database.

STORY_SEEDS = [
    {
        "canonical_id": 231,
        "members": {
            230: "duplicate",
            231: "related",
        },
    },
    {
        "canonical_id": 595,
        "members": {
            587: "related",
            595: "related",
        },
    },
    {
        "canonical_id": 902,
        "members": {
            900: "new_development",
            902: "related",
        },
    },
    {
        "canonical_id": 346,
        "members": {
            329: "new_development",
            346: "related",
        },
    },
    {
        "canonical_id": 200,
        "members": {
            192: "related",
            196: "related",
            200: "related",
        },
    },
    {
        "canonical_id": 49,
        "members": {
            35: "new_development",
            49: "related",
        },
    },
    {
        "canonical_id": 77,
        "members": {
            69: "new_development",
            77: "related",
        },
    },
]

ALLOWED_RELATIONSHIPS = {
    "duplicate",
    "related",
    "new_development",
}


def validate_seed_data():
    """Validate the manually reviewed story definitions."""

    all_article_ids = []

    for index, seed in enumerate(STORY_SEEDS, start=1):
        canonical_id = seed["canonical_id"]
        members = seed["members"]

        if canonical_id not in members:
            raise ValueError(
                f"Story {index}: canonical article "
                f"{canonical_id} is not a member."
            )

        if len(members) < 2:
            raise ValueError(
                f"Story {index}: a story must contain "
                "at least two articles."
            )

        for article_id, relationship in members.items():
            if relationship not in ALLOWED_RELATIONSHIPS:
                raise ValueError(
                    f"Invalid relationship '{relationship}' "
                    f"for article {article_id}."
                )

            all_article_ids.append(article_id)

    if len(all_article_ids) != len(set(all_article_ids)):
        raise ValueError(
            "An article appears in more than one seed group."
        )

    return set(all_article_ids)


def check_existing_assignments(session, all_article_ids):
    """
    Check whether these seed groups have already been persisted.

    Returns True if every group already exists exactly as defined.
    Returns False if none of the seed articles has an assignment.

    Raises an error if the database contains partial or conflicting
    assignments. It never attempts to repair them automatically.
    """

    existing_links = session.exec(
        select(ArticleStory).where(
            ArticleStory.article_id.in_(all_article_ids)
        )
    ).all()

    if not existing_links:
        return False

    # Group existing associations by story ID.
    # links_by_story = defaultdict(list)

    # for link in existing_links:
    #     links_by_story[link.story_id].append(link)


    # Find every association belonging to the affected stories.
    existing_story_ids = {
        link.story_id for link in existing_links
    }

    all_existing_links = session.exec(
        select(ArticleStory).where(
            ArticleStory.story_id.in_(existing_story_ids)
        )
    ).all()

    # Group all associations by story ID.
    links_by_story = defaultdict(list)

    for link in all_existing_links:
        links_by_story[link.story_id].append(link)

    existing_stories = {
        story.id: story
        for story in session.exec(
            select(Story).where(
                Story.id.in_(set(links_by_story))
            )
        ).all()
    }

    if len(existing_stories) != len(links_by_story):
        raise RuntimeError(
            "Some existing story associations reference "
            "missing stories. Inspect the database manually."
        )

    all_groups_match = True

    for seed in STORY_SEEDS:
        expected_members = seed["members"]
        matching_story_ids = set()

        for story_id, links in links_by_story.items():
            story_article_ids = {
                link.article_id for link in links
            }

            if story_article_ids == set(expected_members):
                matching_story_ids.add(story_id)

        if len(matching_story_ids) != 1:
            all_groups_match = False
            break

        story_id = next(iter(matching_story_ids))

        actual_relationships = {
            link.article_id: link.relationship_type
            for link in links_by_story[story_id]
        }

        if actual_relationships != expected_members:
            all_groups_match = False
            break

        canonical_id = seed["canonical_id"]
        canonical = session.get(Article, canonical_id)

        if (
            canonical is None
            or existing_stories[story_id].title != canonical.title
        ):
            all_groups_match = False
            break

    if all_groups_match and len(links_by_story) == len(STORY_SEEDS):
        return True

    raise RuntimeError(
        "Existing story assignments are partial or conflicting. "
        "No changes were made. Inspect stories and article_stories "
        "before proceeding."
    )


def persist_story_groups(session):
    all_article_ids = validate_seed_data()

    print(f"Story groups defined: {len(STORY_SEEDS)}")
    print(f"Unique article IDs: {len(all_article_ids)}")

    # Load all required articles.
    articles = session.exec(
        select(Article).where(
            Article.id.in_(all_article_ids)
        )
    ).all()

    articles_by_id = {
        article.id: article
        for article in articles
    }

    missing_ids = all_article_ids - set(articles_by_id)

    if missing_ids:
        raise ValueError(
            f"Articles not found in database: {sorted(missing_ids)}"
        )

    # Protect against duplicate or conflicting assignments.
    if check_existing_assignments(session, all_article_ids):
        print("\nThese seven story groups already exist.")
        print("No database changes were necessary.")
        return

    print("\nNo existing assignments found.")
    print("Creating story records and article associations...")

    created_stories = 0
    created_associations = 0

    try:
        for index, seed in enumerate(STORY_SEEDS, start=1):
            canonical_id = seed["canonical_id"]
            canonical_article = articles_by_id[canonical_id]

            # One Story record per group.
            story = Story(
                title=canonical_article.title,
                summary=None,
            )

            session.add(story)

            # Obtain the generated Story ID before creating associations.
            session.flush()

            created_stories += 1

            print(
                f"\nStory {index}: "
                f"{canonical_article.title}"
            )
            print(f"Story ID: {story.id}")

            # Connect every article in this group to the story.
            for article_id, relationship in seed["members"].items():
                association = ArticleStory(
                    article_id=article_id,
                    story_id=story.id,
                    relationship_type=relationship,
                )

                session.add(association)
                created_associations += 1

                print(
                    f"  Article {article_id} -> "
                    f"{relationship}"
                )

        # Save everything together.
        session.commit()

    except Exception:
        session.rollback()
        raise

    print("\n" + "=" * 75)
    print("STORY PERSISTENCE COMPLETED")
    print("=" * 75)
    print(f"Stories created: {created_stories}")
    print(f"Article associations created: {created_associations}")
    print("All changes committed successfully.")


def main():
    print("=" * 75)
    print("SIGNALTHREAD - STORY PERSISTENCE")
    print("=" * 75)

    with Session(engine) as session:
        persist_story_groups(session)


if __name__ == "__main__":
    main()
