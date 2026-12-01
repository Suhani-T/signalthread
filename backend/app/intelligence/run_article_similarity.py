
from sqlmodel import Session

from backend.app.database.connection import engine
from backend.app.intelligence.article_similarity import (
    load_article_vectors,
    calculate_article_similarities,
    print_similarity_report
)


def main():
    print("Building article-level embeddings...")

    with Session(engine) as session:
        article_vectors = load_article_vectors(session)

        print(f"Articles with embeddings: {len(article_vectors)}")

        if len(article_vectors) < 2:
            print("Not enough articles to calculate similarity.")
            return

        print("\nCalculating article-to-article similarity...")

        pairs = calculate_article_similarities(article_vectors)

        print_similarity_report(pairs, top_n=30)


if __name__ == "__main__":
    main()
