
from datetime import datetime, timezone

from sqlmodel import SQLModel, Field
from sqlalchemy import Column, JSON, UniqueConstraint, CheckConstraint

from pgvector.sqlalchemy import Vector


class Article(SQLModel, table=True):
    __tablename__ = "articles"

    id: int | None = Field(default=None, primary_key=True)

    title: str
    description: str | None = None
    content: str | None = None
    url: str = Field(unique=True, index=True)
    source: str = Field(index=True)

    published_at: datetime | None = None
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    # summary: str | None = None
    # topics: list[str] = Field(
    #     default_factory=list,
    #     sa_type=JSON
    # )
    # importance_score: float = 0.5

    summary: str | None = None

    topics: list[str] = Field(
        default_factory=list,
        sa_type=JSON
    )

    entities: list[str] = Field(
        default_factory=list,
        sa_type=JSON
    )

    importance_score: float = 0.5


class Story(SQLModel, table=True):
    __tablename__ = "stories"

    id: int | None = Field(default=None, primary_key=True)

    title: str
    summary: str | None = None

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class ArticleStory(SQLModel, table=True):
    __tablename__ = "article_stories"

    __table_args__ = (
        CheckConstraint(
            "relationship_type IN ('duplicate', 'related', 'new_development')",
            name="ck_article_story_relationship_type"
        ),
    )

    article_id: int = Field(
        foreign_key="articles.id",
        primary_key=True
    )
    story_id: int = Field(
        foreign_key="stories.id",
        primary_key=True
    )

    relationship_type: str = "related"


class ArticleChunk(SQLModel, table=True):
    __tablename__ = "article_chunks"

    __table_args__ = (
        UniqueConstraint(
            "article_id",
            "chunk_index",
            name="uq_article_chunk_index"
        ),
    )

    id: int | None = Field(default=None, primary_key=True)

    article_id: int = Field(
        foreign_key="articles.id",
        index=True
    )

    chunk_index: int
    chunk_text: str

    embedding: list[float] = Field(
        sa_column=Column(Vector(768), nullable=False)
    )


class UserPreference(SQLModel, table=True):
    __tablename__ = "user_preferences"

    id: int | None = Field(default=None, primary_key=True)

    audience_type: str

    topics: list[str] = Field(
        default_factory=list,
        sa_type=JSON
    )

    companies: list[str] = Field(
        default_factory=list,
        sa_type=JSON
    )


class Conversation(SQLModel, table=True):
    __tablename__ = "conversations"

    id: int | None = Field(default=None, primary_key=True)

    title: str | None = None

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class Message(SQLModel, table=True):
    __tablename__ = "messages"

    id: int | None = Field(default=None, primary_key=True)

    conversation_id: int = Field(
        foreign_key="conversations.id",
        index=True
    )

    role: str
    content: str

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
