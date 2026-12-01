from sqlmodel import Session, select

from backend.app.database.connection import engine
from backend.app.database.models import Article


CANDIDATE_PAIRS = [
    (230, 231),
    (587, 595),
    (900, 902),
    (329, 346),
    (192, 200),
    (35, 49),
    (196, 200),
    (69, 77),
]


def print_article(article: Article):
    print("\n" + "-" * 80)
    print(f"Article ID: {article.id}")
    print(f"Title: {article.title}")
    print(f"Source: {article.source}")
    print(f"Published: {article.published_at}")
    print(f"URL: {article.url}")

    print("\nDescription:")
    print((article.description or "No description")[:500])

    print("\nContent preview:")
    content = article.content or "No extracted content"
    print(content[:1200])


def main():
    article_ids = {
        article_id
        for pair in CANDIDATE_PAIRS
        for article_id in pair
    }

    with Session(engine) as session:
        articles = session.exec(
            select(Article)
            .where(Article.id.in_(article_ids))
            .order_by(Article.id)
        ).all()

        articles_by_id = {
            article.id: article
            for article in articles
        }

        for index, (id_a, id_b) in enumerate(
            CANDIDATE_PAIRS,
            start=1
        ):
            print("\n" + "=" * 80)
            print(f"CANDIDATE PAIR {index}: {id_a} vs {id_b}")
            print("=" * 80)

            for article_id in (id_a, id_b):
                article = articles_by_id.get(article_id)

                if article is None:
                    print(f"\nArticle {article_id} not found.")
                    continue

                print_article(article)


if __name__ == "__main__":
    main()