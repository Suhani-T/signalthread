
from collections import defaultdict

from sqlmodel import Session, select

from backend.app.database.connection import engine
from backend.app.database.models import ArticleStory
from backend.app.intelligence.article_similarity import (
    load_article_vectors,
    calculate_article_similarities,
)


# Conservative thresholds for automatic duplicate detection.
DUPLICATE_SIMILARITY = 0.97
DUPLICATE_TITLE_SIMILARITY = 0.45
DUPLICATE_MAX_DAYS = 3

# Broader thresholds for candidates requiring further review.
STORY_SIMILARITY = 0.95
STORY_MAX_DAYS = 30
STORY_MIN_TITLE_SIMILARITY = 0.10

MAX_REVIEW_CANDIDATES = 50


def get_existing_assignments(session):
    """
    Return article_id -> story_id for existing story assignments.
    """

    associations = session.exec(
        select(ArticleStory)
    ).all()

    return {
        association.article_id: association.story_id
        for association in associations
    }


def classify_candidates(pairs):
    """
    Separate high-confidence duplicate candidates
    from broader potential story relationships.
    """

    duplicate_candidates = []
    review_candidates = []

    for pair in pairs:

        similarity = pair["similarity"]
        title_similarity = pair["title_similarity"]
        days = pair["time_difference_days"]

        if days is None:
            continue

        # High-confidence duplicate candidate.
        if (
            similarity >= DUPLICATE_SIMILARITY
            and title_similarity >= DUPLICATE_TITLE_SIMILARITY
            and days <= DUPLICATE_MAX_DAYS
        ):
            duplicate_candidates.append(pair)

        # Potential broader story relationship.
        elif (
            similarity >= STORY_SIMILARITY
            and title_similarity >= STORY_MIN_TITLE_SIMILARITY
            and days <= STORY_MAX_DAYS
        ):
            review_candidates.append(pair)

    return duplicate_candidates, review_candidates


def build_duplicate_groups(candidates):
    """
    Build conservative duplicate groups.

    A cluster merge is allowed only when every cross-cluster
    article pair satisfies the duplicate candidate criteria.

    This avoids blindly merging articles through a weak
    transitive connection.
    """

    parent = {}
    members = {}

    duplicate_pairs = {
        frozenset((
            pair["article_id_a"],
            pair["article_id_b"]
        ))
        for pair in candidates
    }

    for pair in candidates:
        article_a = pair["article_id_a"]
        article_b = pair["article_id_b"]

        for article_id in (article_a, article_b):
            if article_id not in parent:
                parent[article_id] = article_id
                members[article_id] = {article_id}

    def find(article_id):
        while parent[article_id] != article_id:
            parent[article_id] = parent[parent[article_id]]
            article_id = parent[article_id]

        return article_id

    for pair in candidates:
        article_a = pair["article_id_a"]
        article_b = pair["article_id_b"]

        root_a = find(article_a)
        root_b = find(article_b)

        if root_a == root_b:
            continue

        group_a = members[root_a]
        group_b = members[root_b]

        # Require every cross-pair to be a strong duplicate.
        all_pairs_match = all(
            frozenset((a, b)) in duplicate_pairs
            for a in group_a
            for b in group_b
        )

        if not all_pairs_match:
            continue

        # Merge the smaller group into the larger group.
        if len(group_a) < len(group_b):
            root_a, root_b = root_b, root_a
            group_a, group_b = group_b, group_a

        parent[root_b] = root_a
        members[root_a] = group_a | group_b
        del members[root_b]

    return [
        sorted(group)
        for group in members.values()
        if len(group) >= 2
    ]


def get_group_status(group, assignments):
    """
    Determine whether a proposed group is new,
    already stored together, or conflicts with existing assignments.
    """

    story_ids = {
        assignments[article_id]
        for article_id in group
        if article_id in assignments
    }

    assigned_count = sum(
        article_id in assignments
        for article_id in group
    )

    if assigned_count == 0:
        return "UNASSIGNED"

    if (
        assigned_count == len(group)
        and len(story_ids) == 1
    ):
        return "ALREADY GROUPED"

    return "CONFLICT - REVIEW REQUIRED"


def print_pair(pair, assignments):
    article_a = pair["article_id_a"]
    article_b = pair["article_id_b"]

    print(f"\nArticle A [{article_a}]: {pair['title_a']}")
    print(f"Article B [{article_b}]: {pair['title_b']}")

    print(f"Semantic similarity: {pair['similarity']:.4f}")
    print(f"Title similarity: {pair['title_similarity']:.4f}")
    print(
        f"Time difference: "
        f"{pair['time_difference_days']:.2f} days"
    )

    story_a = assignments.get(article_a)
    story_b = assignments.get(article_b)

    print(f"Existing story A: {story_a}")
    print(f"Existing story B: {story_b}")


def main():

    print("=" * 80)
    print("SIGNALTHREAD - AUTOMATED STORY CANDIDATE ANALYSIS")
    print("=" * 80)

    with Session(engine) as session:

        print("\nLoading article-level embeddings...")

        article_vectors = load_article_vectors(session)

        print(f"Articles loaded: {len(article_vectors)}")

        print("\nCalculating article similarities...")

        pairs = calculate_article_similarities(article_vectors)

        assignments = get_existing_assignments(session)

    duplicate_candidates, review_candidates = classify_candidates(
        pairs
    )

    # Do not automatically regroup articles that already belong
    # to a persisted story.
    unassigned_duplicate_candidates = [
        pair
        for pair in duplicate_candidates
        if (
            pair["article_id_a"] not in assignments
            and pair["article_id_b"] not in assignments
        )
    ]

    duplicate_groups = build_duplicate_groups(
        unassigned_duplicate_candidates
    )

    print("\n" + "=" * 80)
    print("ANALYSIS SUMMARY")
    print("=" * 80)

    print(f"Total articles compared: {len(article_vectors)}")
    print(f"Article pairs evaluated: {len(pairs)}")
    print(f"Existing article assignments: {len(assignments)}")
    print(f"High-confidence duplicate pairs: {len(duplicate_candidates)}")
    print(f"Potential story pairs for review: {len(review_candidates)}")
    print(
        "Unassigned duplicate pairs: "
        f"{len(unassigned_duplicate_candidates)}"
    )
    print(f"New duplicate groups proposed: {len(duplicate_groups)}")

    print("\n" + "=" * 80)
    print("HIGH-CONFIDENCE DUPLICATE CANDIDATES")
    print("=" * 80)

    for pair in duplicate_candidates:
        print_pair(pair, assignments)

    print("\n" + "=" * 80)
    print("PROPOSED NEW DUPLICATE GROUPS")
    print("=" * 80)

    if not duplicate_groups:
        print("No new unassigned duplicate groups found.")

    for index, group in enumerate(duplicate_groups, start=1):
        print(f"\nGroup {index}: {group}")
        print(f"Status: {get_group_status(group, assignments)}")

    print("\n" + "=" * 80)
    print("POTENTIAL STORY RELATIONSHIPS - MANUAL REVIEW")
    print("=" * 80)

    for index, pair in enumerate(
        review_candidates[:MAX_REVIEW_CANDIDATES],
        start=1
    ):
        print(f"\nCandidate {index}")
        print_pair(pair, assignments)

    if len(review_candidates) > MAX_REVIEW_CANDIDATES:
        print(
            f"\n... {len(review_candidates) - MAX_REVIEW_CANDIDATES} "
            "additional candidates omitted."
        )

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETED")
    print("No database records were modified.")
    print("=" * 80)


if __name__ == "__main__":
    main()
