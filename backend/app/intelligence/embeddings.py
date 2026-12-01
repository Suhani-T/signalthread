
from sentence_transformers import SentenceTransformer
from sqlmodel import Session, select

from backend.app.database.models import Article, ArticleChunk


MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
EMBEDDING_BATCH_SIZE = 32

model = None


def load_model():
    global model

    if model is None:
        print(f"Loading embedding model: {MODEL_NAME}")
        model = SentenceTransformer(MODEL_NAME)
        print("Embedding model loaded.")

    return model


def chunk_text(text: str, tokenizer) -> list[str]:
    """
    Split text into token-based chunks with overlapping context.
    """

    tokens = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    chunks = []
    start = 0

    while start < len(tokens):
        end = start + CHUNK_SIZE

        chunk_tokens = tokens[start:end]

        chunk = tokenizer.decode(
            chunk_tokens,
            skip_special_tokens=True
        ).strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(tokens):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def prepare_article_text(article: Article) -> str:
    """
    Combine the available article fields into one text document.
    """

    parts = [
        article.title,
        article.description,
        article.content
    ]

    return "\n\n".join(
        part.strip()
        for part in parts
        if part and part.strip()
    )


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Generate normalized 768-dimensional Nomic document embeddings.
    """

    embedding_model = load_model()

    prefixed_texts = [
        f"search_document: {text}"
        for text in texts
    ]

    embeddings = embedding_model.encode(
        prefixed_texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return embeddings.tolist()


def embed_articles(session: Session):
    """
    Chunk articles that do not have stored chunks and save their embeddings.
    """

    articles = session.exec(
        select(Article).order_by(Article.id)
    ).all()

    embedding_model = load_model()
    tokenizer = embedding_model.tokenizer

    total_articles = len(articles)
    processed = 0
    skipped = 0
    total_chunks = 0

    print(f"Articles found: {total_articles}")

    for article in articles:

        # Skip articles that already have chunks.
        existing_chunk = session.exec(
            select(ArticleChunk.id)
            .where(ArticleChunk.article_id == article.id)
            .limit(1)
        ).first()

        if existing_chunk is not None:
            skipped += 1
            continue

        article_text = prepare_article_text(article)

        if not article_text:
            skipped += 1
            print(f"Skipping article {article.id}: no usable text.")
            continue

        chunks = chunk_text(article_text, tokenizer)

        if not chunks:
            skipped += 1
            continue

        embeddings = generate_embeddings(chunks)

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk and embedding count mismatch for article {article.id}"
            )

        for index, (chunk, embedding) in enumerate(
            zip(chunks, embeddings)
        ):
            if len(embedding) != 768:
                raise ValueError(
                    f"Expected 768 dimensions, got {len(embedding)}"
                )

            article_chunk = ArticleChunk(
                article_id=article.id,
                chunk_index=index,
                chunk_text=chunk,
                embedding=embedding
            )

            session.add(article_chunk)

        try:
            session.commit()
        except Exception:
            session.rollback()
            raise

        processed += 1
        total_chunks += len(chunks)

        print(
            f"Processed article {article.id}: "
            f"{len(chunks)} chunks"
        )

    print("\nEmbedding pipeline completed.")
    print(f"Articles processed: {processed}")
    print(f"Articles skipped: {skipped}")
    print(f"Chunks created: {total_chunks}")


def generate_query_embedding(query: str) -> list[float]:
    """
    Generate a normalized embedding for a user's search query.
    """

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    embedding_model = load_model()

    prefixed_query = f"search_query: {query.strip()}"

    embedding = embedding_model.encode(
        [prefixed_query],
        normalize_embeddings=True,
        show_progress_bar=False
    )[0]

    result = embedding.tolist()

    if len(result) != 768:
        raise ValueError(
            f"Expected 768 dimensions, got {len(result)}"
        )

    return result
