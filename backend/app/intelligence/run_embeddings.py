from sqlmodel import Session

from backend.app.database.connection import engine
from backend.app.intelligence.embeddings import embed_articles


def main():
    with Session(engine) as session:
        embed_articles(session)


if __name__ == "__main__":
    main()