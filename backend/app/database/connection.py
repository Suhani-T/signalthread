
from sqlmodel import create_engine, Session, SQLModel
from sqlalchemy import text

from backend.app.config import settings


engine = create_engine(
    settings.DATABASE_URL,
    echo=False,
    pool_pre_ping=True
)


def get_session():
    with Session(engine) as session:
        yield session


def test_connection():
    with engine.connect() as connection:
        result = connection.execute(text("SELECT 1"))
        return result.scalar()


def create_db_and_tables():
    from backend.app.database import models

    SQLModel.metadata.create_all(engine)
