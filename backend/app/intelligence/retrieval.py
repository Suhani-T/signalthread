from datetime import datetime, timezone

from sqlmodel import Session, select

from backend.app.database.models import Article, ArticleChunk
from backend.app.intelligence.embeddings import generate_query_embedding


SIMILARITY_WEIGHT = 0.85
FRESHNESS_WEIGHT = 0.15
FRESHNESS_HALF_LIFE_DAYS = 30


def calculate_freshness_score(
    published_at: datetime | None,
    now: datetime | None = None
) -> float:
    """
    Calculate article freshness using exponential decay.

    A 30-day-old article receives a freshness score of 0.5.
    """

    if published_at is None:
        return 0.0

    if now is None:
        now = datetime.now(timezone.utc)

    # Treat naive timestamps as UTC.
    if published_at.tzinfo is None:
        published_at = published_at.replace(tzinfo=timezone.utc)

    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    age_days = max(
        0.0,
        (now - published_at).total_seconds() / 86400
    )

    freshness = 2 ** (
        -age_days / FRESHNESS_HALF_LIFE_DAYS
    )

    return freshness


def retrieve_articles(
    session: Session,
    query: str,
    limit: int = 5
) -> list[dict]:
    """
    Retrieve semantically relevant chunks, aggregate them by article,
    and rank unique articles using relevance and freshness.
    """

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    if limit < 1:
        raise ValueError("Limit must be at least 1.")

    query_embedding = generate_query_embedding(query)

    # Retrieve a larger pool of chunks so that we have enough
    # unique articles after aggregation.
    candidate_limit = min(max(limit * 20, 100), 500)

    distance_expr = ArticleChunk.embedding.cosine_distance(
        query_embedding
    ).label("distance")

    statement = (
        select(ArticleChunk, Article, distance_expr)
        .join(
            Article,
            ArticleChunk.article_id == Article.id
        )
        .order_by(distance_expr)
        .limit(candidate_limit)
    )

    results = session.exec(statement).all()

    # Keep only the best-matching chunk for each article.
    articles_by_id = {}

    for chunk, article, distance in results:

        similarity = 1 - float(distance)

        article_id = article.id

        if (
            article_id not in articles_by_id
            or similarity > articles_by_id[article_id]["similarity"]
        ):
            articles_by_id[article_id] = {
                "chunk_id": chunk.id,
                "article_id": article.id,
                "title": article.title,
                "url": article.url,
                "source": article.source,
                "published_at": article.published_at,
                "chunk_text": chunk.chunk_text,
                "similarity": similarity
            }

    # Apply freshness-aware ranking to unique articles.
    now = datetime.now(timezone.utc)

    retrieved_articles = []

    for article_data in articles_by_id.values():

        freshness = calculate_freshness_score(
            article_data["published_at"],
            now
        )

        final_score = (
            SIMILARITY_WEIGHT * article_data["similarity"]
            + FRESHNESS_WEIGHT * freshness
        )

        article_data["freshness"] = round(freshness, 4)
        article_data["similarity"] = round(
            article_data["similarity"], 4
        )
        article_data["final_score"] = round(final_score, 4)

        retrieved_articles.append(article_data)

    # Highest final score first.
    retrieved_articles.sort(
        key=lambda article: article["final_score"],
        reverse=True
    )

    return retrieved_articles[:limit]
