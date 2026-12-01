
import re
from datetime import timezone
import numpy as np
from sqlmodel import Session, select
from backend.app.database.models import Article, ArticleChunk

def load_article_vectors(session: Session) -> dict[int, dict]:
    """
    Build one normalized article-level embedding
    by averaging its existing chunk embeddings.
    """

    statement = (
        select(ArticleChunk, Article)
        .join(Article, ArticleChunk.article_id == Article.id)
        .order_by(Article.id, ArticleChunk.chunk_index)
    )

    rows = session.exec(statement).all()

    grouped_articles = {}

    for chunk, article in rows:
        article_id = article.id

        if article_id not in grouped_articles:
            grouped_articles[article_id] = {
                "article": article,
                "embeddings": []
            }

        grouped_articles[article_id]["embeddings"].append(
            np.asarray(chunk.embedding, dtype=np.float32)
        )

    article_vectors = {}

    for article_id, data in grouped_articles.items():
        embeddings = np.stack(data["embeddings"])

        # Average all chunk embeddings belonging to this article.
        article_vector = np.mean(embeddings, axis=0)

        # Normalize the resulting article vector.
        norm = np.linalg.norm(article_vector)

        if norm == 0:
            continue

        article_vector = article_vector / norm

        article_vectors[article_id] = {
            "article": data["article"],
            "vector": article_vector,
            "chunk_count": len(data["embeddings"])
        }

    return article_vectors


def calculate_article_similarities(
    article_vectors: dict[int, dict]
) -> list[dict]:
    """
    Calculate cosine similarity between every unique
    pair of articles.
    """

    article_ids = list(article_vectors.keys())

    if len(article_ids) < 2:
        return []

    vectors = np.stack([
        article_vectors[article_id]["vector"]
        for article_id in article_ids
    ])

    # All vectors are normalized, so dot product = cosine similarity.
    similarity_matrix = vectors @ vectors.T

    pairs = []

    for i in range(len(article_ids)):
        for j in range(i + 1, len(article_ids)):
            article_id_a = article_ids[i]
            article_id_b = article_ids[j]

            article_a = article_vectors[article_id_a]["article"]
            article_b = article_vectors[article_id_b]["article"]

            similarity = float(similarity_matrix[i, j])

            # pairs.append({
            #     "article_id_a": article_id_a,
            #     "article_id_b": article_id_b,
            #     "title_a": article_a.title,
            #     "title_b": article_b.title,
            #     "source_a": article_a.source,
            #     "source_b": article_b.source,
            #     "published_at_a": article_a.published_at,
            #     "published_at_b": article_b.published_at,
            #     "similarity": similarity
            # })

            title_similarity = calculate_title_similarity(
                article_a.title,
                article_b.title
            )

            time_difference = calculate_time_difference_days(
                article_a.published_at,
                article_b.published_at
            )

            pairs.append({
                "article_id_a": article_id_a,
                "article_id_b": article_id_b,
                "title_a": article_a.title,
                "title_b": article_b.title,
                "source_a": article_a.source,
                "source_b": article_b.source,
                "published_at_a": article_a.published_at,
                "published_at_b": article_b.published_at,
                "similarity": similarity,
                "title_similarity": title_similarity,
                "time_difference_days": time_difference
            })

    pairs.sort(
        key=lambda pair: pair["similarity"],
        reverse=True
    )

    return pairs

def print_similarity_report(
    pairs: list[dict],
    top_n: int = 30
):
    print("\nARTICLE-TO-ARTICLE SIMILARITY REPORT")
    print("=" * 70)

    print(f"Total candidate pairs: {len(pairs)}")
    print(f"Showing top {min(top_n, len(pairs))} pairs")

    for index, pair in enumerate(pairs[:top_n], start=1):
        print("\n" + "-" * 70)
        print(f"Rank: {index}")
        print(f"Semantic similarity: {pair['similarity']:.4f}")
        print(f"Title similarity: {pair['title_similarity']:.4f}")

        time_difference = pair["time_difference_days"]

        if time_difference is not None:
            print(f"Time difference: {time_difference:.2f} days")
        else:
            print("Time difference: unavailable")

        print(
            f"\nArticle A [{pair['article_id_a']}] "
            f"({pair['source_a']})"
        )
        print(f"Title: {pair['title_a']}")
        print(f"Published: {pair['published_at_a']}")

        print(
            f"\nArticle B [{pair['article_id_b']}] "
            f"({pair['source_b']})"
        )
        print(f"Title: {pair['title_b']}")
        print(f"Published: {pair['published_at_b']}")


def calculate_title_similarity(title_a: str, title_b: str) -> float:
    """
    Calculate token-based Jaccard similarity between two titles.
    """

    words_a = set(re.findall(r"\b\w+\b", title_a.lower()))
    words_b = set(re.findall(r"\b\w+\b", title_b.lower()))

    if not words_a or not words_b:
        return 0.0

    intersection = words_a & words_b
    union = words_a | words_b

    return len(intersection) / len(union)


def calculate_time_difference_days(date_a, date_b) -> float | None:
    """
    Calculate absolute publication-time difference in days.
    """

    if date_a is None or date_b is None:
        return None

    if date_a.tzinfo is None:
        date_a = date_a.replace(tzinfo=timezone.utc)

    if date_b.tzinfo is None:
        date_b = date_b.replace(tzinfo=timezone.utc)

    difference = abs((date_a - date_b).total_seconds())

    return difference / 86400