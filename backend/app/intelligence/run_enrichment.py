
import time

from sqlmodel import Session, select

from backend.app.database.connection import engine
from backend.app.database.models import Article

from backend.app.intelligence.summarizer import (
    enrich_article,
    ENRICHMENT_PROMPT_VERSION,
)

BATCH_SIZE = 25
REQUEST_DELAY = 5


def main():

    successful = 0
    failed = 0

    print("=" * 70)
    print("SIGNALTHREAD - ARTICLE ENRICHMENT PIPELINE")
    print("=" * 70)

    with Session(engine) as session:

        articles = session.exec(
            select(Article).order_by(Article.id)
        ).all()

        # A saved summary indicates that the complete
        # enrichment transaction has already succeeded.
        pending_articles = [
            article
            for article in articles
            if not article.summary or not article.summary.strip()
        ]

        batch = pending_articles[:BATCH_SIZE]

        print(f"\nTotal articles: {len(articles)}")
        print(f"Articles needing enrichment: {len(pending_articles)}")
        print(f"Selected batch size: {len(batch)}")

        if not batch:
            print("\nNo articles need enrichment.")
            return

        for index, article in enumerate(batch, start=1):

            print("\n" + "-" * 70)
            print(f"Processing {index}/{len(batch)}")
            print(f"Article ID: {article.id}")
            print(f"Title: {article.title}")

            try:
                enrichment = enrich_article(article)

                article.summary = enrichment.summary
                article.topics = enrichment.topics
                article.entities = enrichment.entities
                article.importance_score = enrichment.importance_score

                article.enrichment_prompt_version = ENRICHMENT_PROMPT_VERSION
                
                session.add(article)
                session.commit()

                successful += 1

                print("\nEnrichment saved successfully.")
                print(f"Summary: {enrichment.summary}")
                print(f"Topics: {enrichment.topics}")
                print(f"Entities: {enrichment.entities}")
                print(
                    f"Importance: {enrichment.importance_score:.2f}"
                )

            except Exception as error:

                session.rollback()
                failed += 1

                print(f"\nEnrichment failed: {error}")

            if index < len(batch):
                time.sleep(REQUEST_DELAY)

    print("\n" + "=" * 70)
    print("ENRICHMENT SUMMARY")
    print("=" * 70)
    print(f"Successfully enriched: {successful}")
    print(f"Failed: {failed}")
    print("=" * 70)


if __name__ == "__main__":
    main()
