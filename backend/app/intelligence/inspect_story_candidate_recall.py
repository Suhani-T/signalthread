from collections import Counter, defaultdict
from itertools import combinations

from sqlmodel import Session, select

from backend.app.database.connection import engine
from backend.app.database.models import ArticleStory
from backend.app.intelligence.article_similarity import (
    load_article_vectors,
    calculate_article_similarities,
)


TOP_K = 10
MAX_CANDIDATES_TO_PRINT = 50


def get_story_assignments(session):
    """
    Return:
    1. article_id -> set of story_ids
    2. story_id -> list of article_ids
    """

    associations = session.exec(
        select(ArticleStory)
    ).all()

    article_stories = defaultdict(set)
    story_articles = defaultdict(list)

    for association in associations:
        article_stories[association.article_id].add(
            association.story_id
        )

        story_articles[association.story_id].append(
            association.article_id
        )

    return article_stories, story_articles


def generate_top_k_candidates(pairs, top_k):
    """
    Keep the top K nearest neighbors for each article.

    A pair becomes a candidate if either article
    ranks the other within its top K neighbors.
    """

    neighbors = defaultdict(list)

    for pair in pairs:
        article_a = pair["article_id_a"]
        article_b = pair["article_id_b"]

        neighbors[article_a].append(
            (pair["similarity"], article_b, pair)
        )

        neighbors[article_b].append(
            (pair["similarity"], article_a, pair)
        )

    candidate_pairs = {}
    neighbor_ranks = {}

    for article_id, article_neighbors in neighbors.items():
        article_neighbors.sort(
            key=lambda item: item[0],
            reverse=True
        )

        for rank, (similarity, neighbor_id, pair) in enumerate(
            article_neighbors[:top_k],
            start=1
        ):
            neighbor_ranks[(article_id, neighbor_id)] = rank

            key = tuple(sorted((article_id, neighbor_id)))
            candidate_pairs[key] = pair

    return candidate_pairs, neighbor_ranks


def get_pair_status(article_a, article_b, assignments):
    """
    Determine how a candidate relates to existing story assignments.
    """

    stories_a = assignments.get(article_a, set())
    stories_b = assignments.get(article_b, set())

    if not stories_a and not stories_b:
        return "UNASSIGNED"

    if stories_a & stories_b:
        return "ALREADY SAME STORY"

    if stories_a and stories_b:
        return "CROSS-STORY CONFLICT"

    return "PARTIALLY ASSIGNED"


def get_known_story_pairs(story_articles):
    """
    Generate all known article pairs from existing stories.
    """

    known_pairs = {}

    for story_id, article_ids in story_articles.items():
        for article_a, article_b in combinations(
            sorted(set(article_ids)),
            2
        ):
            key = (article_a, article_b)

            known_pairs.setdefault(key, []).append(story_id)

    return known_pairs


def print_known_pair_recall(
    known_pairs,
    candidate_pairs,
    neighbor_ranks,
    assignments
):
    print("\n" + "=" * 80)
    print("KNOWN STORY PAIR RECALL")
    print("=" * 80)

    recovered = 0

    for (article_a, article_b), story_ids in sorted(
        known_pairs.items()
    ):
        rank_a = neighbor_ranks.get((article_a, article_b))
        rank_b = neighbor_ranks.get((article_b, article_a))

        found = (article_a, article_b) in candidate_pairs

        if found:
            recovered += 1

        print(
            f"\nArticles {article_a} and {article_b} "
            f"| Story IDs: {story_ids}"
        )

        print(f"Candidate recovered: {found}")
        print(f"Rank from article {article_a}: {rank_a}")
        print(f"Rank from article {article_b}: {rank_b}")

    total = len(known_pairs)

    recall = recovered / total if total else 0.0

    print("\nKnown story pairs:", total)
    print("Recovered pairs:", recovered)
    print(f"Candidate recall: {recall:.2%}")


def print_candidate_report(
    candidate_pairs,
    neighbor_ranks,
    assignments,
    article_vectors
):
    print("\n" + "=" * 80)
    print("TOP-K CANDIDATE ANALYSIS")
    print("=" * 80)

    status_counts = Counter()

    unassigned_candidates = []

    for pair in candidate_pairs.values():
        article_a = pair["article_id_a"]
        article_b = pair["article_id_b"]

        status = get_pair_status(
            article_a,
            article_b,
            assignments
        )

        status_counts[status] += 1

        if status == "UNASSIGNED":
            unassigned_candidates.append(pair)

    print(f"Top K neighbors per article: {TOP_K}")
    print(f"Unique candidate pairs: {len(candidate_pairs)}")

    print("\nCandidate status:")
    for status, count in sorted(status_counts.items()):
        print(f"{status}: {count}")

    source_pairs = Counter(
        tuple(sorted((
            pair["source_a"],
            pair["source_b"]
        )))
        for pair in unassigned_candidates
    )

    print("\nUnassigned candidate source distribution:")
    for source_pair, count in source_pairs.most_common():
        print(f"{source_pair}: {count}")

    unassigned_candidates.sort(
        key=lambda pair: pair["similarity"],
        reverse=True
    )

    print("\n" + "=" * 80)
    print("STRONGEST UNASSIGNED CANDIDATES")
    print("=" * 80)

    for index, pair in enumerate(
        unassigned_candidates[:MAX_CANDIDATES_TO_PRINT],
        start=1
    ):
        article_a = pair["article_id_a"]
        article_b = pair["article_id_b"]

        rank_a = neighbor_ranks.get((article_a, article_b))
        rank_b = neighbor_ranks.get((article_b, article_a))

        print("\n" + "-" * 80)
        print(f"Candidate {index}")

        print(
            f"Semantic similarity: {pair['similarity']:.4f}"
        )

        print(
            f"Title similarity: {pair['title_similarity']:.4f}"
        )

        print(
            f"Time difference: "
            f"{pair['time_difference_days']:.2f} days"
            if pair["time_difference_days"] is not None
            else "Time difference: unavailable"
        )

        print(
            f"Article A [{article_a}] ({pair['source_a']})"
        )
        print(pair["title_a"])

        print(
            f"Article B [{article_b}] ({pair['source_b']})"
        )
        print(pair["title_b"])

        print(
            f"Neighbor ranks: {rank_a} / {rank_b}"
        )

    print("\nUnassigned candidate pairs:", len(unassigned_candidates))
    print(
        "Candidates printed:",
        min(len(unassigned_candidates), MAX_CANDIDATES_TO_PRINT)
    )


def main():
    print("=" * 80)
    print("SIGNALTHREAD - STORY CANDIDATE RECALL ANALYSIS")
    print("=" * 80)

    with Session(engine) as session:
        print("\nLoading article-level embeddings...")

        article_vectors = load_article_vectors(session)

        print(f"Articles loaded: {len(article_vectors)}")

        print("\nLoading existing story assignments...")

        assignments, story_articles = get_story_assignments(
            session
        )

        print(f"Existing stories: {len(story_articles)}")
        print(f"Assigned articles: {len(assignments)}")

        print("\nCalculating article similarities...")

        pairs = calculate_article_similarities(
            article_vectors
        )

    print(f"Article pairs evaluated: {len(pairs)}")

    print("\nGenerating top-K candidates...")

    candidate_pairs, neighbor_ranks = generate_top_k_candidates(
        pairs,
        TOP_K
    )

    known_pairs = get_known_story_pairs(story_articles)

    print_known_pair_recall(
        known_pairs,
        candidate_pairs,
        neighbor_ranks,
        assignments
    )

    print_candidate_report(
        candidate_pairs,
        neighbor_ranks,
        assignments,
        article_vectors
    )

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETED")
    print("No database records were modified.")
    print("=" * 80)


if __name__ == "__main__":
    main()