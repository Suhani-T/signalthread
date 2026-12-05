
import json
from pathlib import Path

from sqlmodel import Session, select

from backend.app.database.connection import engine
from backend.app.database.models import Article


PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_PATH = PROJECT_ROOT / "data" / "story_classifier_eval_sample.json"
OUTPUT_PATH = PROJECT_ROOT / "data" / "story_eval_labeling_packet.json"

SUMMARY_LIMIT = 1800
DESCRIPTION_LIMIT = 1500
CONTENT_LIMIT = 4500


def truncate_text(value, limit):
    if not value:
        return ""

    value = value.strip()

    if len(value) <= limit:
        return value

    return value[:limit] + "\n[TRUNCATED]"


def prepare_article_evidence(article):
    content = article.content or ""

    return {
        "id": article.id,
        "title": article.title,
        "source": article.source,
        "published_at": (
            article.published_at.isoformat()
            if article.published_at
            else None
        ),
        "summary": truncate_text(article.summary, SUMMARY_LIMIT),
        "description": truncate_text(
            article.description,
            DESCRIPTION_LIMIT,
        ),
        "content_excerpt": truncate_text(content, CONTENT_LIMIT),
        "content_length": len(content),
        "content_truncated": len(content) > CONTENT_LIMIT,
    }


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation sample not found: {INPUT_PATH}"
        )

    with INPUT_PATH.open("r", encoding="utf-8") as file:
        sample = json.load(file)

    held_out_pairs = [
        pair
        for pair in sample["pairs"]
        if pair["evaluation_role"] == "held_out_candidate"
    ]

    article_ids = {
        pair["article_a"]["id"]
        for pair in held_out_pairs
    }

    article_ids.update(
        pair["article_b"]["id"]
        for pair in held_out_pairs
    )

    print(f"Held-out pairs: {len(held_out_pairs)}")
    print(f"Unique articles required: {len(article_ids)}")

    with Session(engine) as session:
        statement = select(Article).where(
            Article.id.in_(article_ids)
        )
        articles = session.exec(statement).all()

        article_map = {
            article.id: article
            for article in articles
        }

        missing_ids = article_ids - set(article_map)

        if missing_ids:
            raise ValueError(
                f"Articles missing from database: {sorted(missing_ids)}"
            )

        evidence_map = {
            article_id: prepare_article_evidence(article)
            for article_id, article in article_map.items()
        }

    packet_pairs = []

    for pair in held_out_pairs:
        packet_pair = {
            **pair,
            "article_a_evidence": evidence_map[
                pair["article_a"]["id"]
            ],
            "article_b_evidence": evidence_map[
                pair["article_b"]["id"]
            ],
            "expected_relationship": None,
            "label_notes": "",
        }

        packet_pairs.append(packet_pair)

    packet = {
        "sample_version": sample["sample_version"],
        "evaluation_type": "manual_held_out_labeling",
        "total_pairs": len(packet_pairs),
        "allowed_labels": sample["label_instructions"]["allowed_labels"],
        "label_instructions": (
            "Manually inspect both articles and assign one relationship "
            "label. Do not use Gemini predictions as ground truth."
        ),
        "pairs": packet_pairs,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(packet, file, indent=2, ensure_ascii=False)

    missing_summaries = sum(
        1
        for article in evidence_map.values()
        if not article["summary"]
    )

    missing_descriptions = sum(
        1
        for article in evidence_map.values()
        if not article["description"]
    )

    missing_content = sum(
        1
        for article in evidence_map.values()
        if not article["content_excerpt"]
    )

    print("\n" + "=" * 55)
    print("EVIDENCE EXPORT COMPLETE")
    print("=" * 55)
    print(f"Pairs exported: {len(packet_pairs)}")
    print(f"Articles exported: {len(evidence_map)}")
    print(f"Missing summaries: {missing_summaries}")
    print(f"Missing descriptions: {missing_descriptions}")
    print(f"Missing article content: {missing_content}")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
