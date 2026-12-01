
from sqlmodel import Session

from backend.app.database.connection import engine
from backend.app.intelligence.article_similarity import (
    load_article_vectors,
    calculate_article_similarities
)


DUPLICATE_SIMILARITY = 0.97
DUPLICATE_MAX_DAYS = 3
DUPLICATE_TITLE_SIMILARITY = 0.45

STORY_SIMILARITY = 0.95
STORY_MAX_DAYS = 30


def print_candidates(title: str, candidates: list[dict]):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)
    print(f"Candidates found: {len(candidates)}")

    for index, pair in enumerate(candidates[:50], start=1):
        print("\n" + "-" * 75)
        print(f"Candidate: {index}")

        print(f"Semantic similarity: {pair['similarity']:.4f}")
        print(f"Title similarity: {pair['title_similarity']:.4f}")
        print(
            f"Time difference: "
            f"{pair['time_difference_days']:.2f} days"
        )

        print(
            f"\nArticle A [{pair['article_id_a']}]: "
            f"{pair['title_a']}"
        )
        print(f"Published: {pair['published_at_a']}")

        print(
            f"\nArticle B [{pair['article_id_b']}]: "
            f"{pair['title_b']}"
        )
        print(f"Published: {pair['published_at_b']}")


def main():
    print("Loading article-level embeddings...")

    with Session(engine) as session:
        article_vectors = load_article_vectors(session)

        print(f"Articles loaded: {len(article_vectors)}")

        pairs = calculate_article_similarities(article_vectors)

    duplicate_candidates = []
    story_candidates = []

    for pair in pairs:
        days = pair["time_difference_days"]

        if days is None:
            continue

        if (
            pair["similarity"] >= DUPLICATE_SIMILARITY
            and days <= DUPLICATE_MAX_DAYS
            and pair["title_similarity"] >= DUPLICATE_TITLE_SIMILARITY
        ):
            duplicate_candidates.append(pair)

        elif (
            pair["similarity"] >= STORY_SIMILARITY
            and days <= STORY_MAX_DAYS
        ):
            story_candidates.append(pair)

    print_candidates(
        "LIKELY DUPLICATE COVERAGE",
        duplicate_candidates
    )

    print_candidates(
        "POTENTIAL SAME-STORY PAIRS (MANUAL REVIEW)",
        story_candidates
    )


if __name__ == "__main__":
    main()
