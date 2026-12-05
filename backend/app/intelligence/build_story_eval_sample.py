
import json
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from sqlmodel import Session, select

from backend.app.database.connection import engine
from backend.app.database.models import Article, ArticleStory
from backend.app.intelligence.article_similarity import (
    load_article_vectors,
    calculate_article_similarities,
)


RANDOM_SEED = 42
TOP_K = 10
TOTAL_NEW_CANDIDATES = 41

OUTPUT_PATH = Path("data/story_classifier_eval_sample.json")

# These pairs were already used while developing the prompt.
# Exclude them from the new evaluation to avoid test leakage.
DEVELOPMENT_PAIRS = {
    (230, 231),
    (587, 595),
    (900, 902),
    (769, 848),
    (391, 531),
    (70, 147),
    (503, 577),
    (594, 880),
    (724, 765),
    (266, 296),
}

SIMILARITY_BANDS = [
    ("very_high", 0.97, 1.01),
    ("high", 0.95, 0.97),
    ("moderate", 0.93, 0.95),
    ("lower", 0.0, 0.93),
]


def normalize_pair(article_id_a, article_id_b):
    return tuple(sorted((article_id_a, article_id_b)))


def build_top_k_candidates(similarities):
    """
    Keep a pair if either article ranks the other
    among its top-K most similar articles.
    """
    neighbors = defaultdict(list)

    for pair in similarities:
        article_a = pair["article_id_a"]
        article_b = pair["article_id_b"]

        neighbors[article_a].append(pair)
        neighbors[article_b].append(pair)

    candidates = {}

    for article_id, pairs in neighbors.items():
        ranked = sorted(
            pairs,
            key=lambda item: item["similarity"],
            reverse=True,
        )

        for pair in ranked[:TOP_K]:
            key = normalize_pair(
                pair["article_id_a"],
                pair["article_id_b"],
            )
            candidates[key] = pair

    return candidates


def load_story_assignments(session):
    """
    Read existing story memberships.
    No story records are modified.
    """
    assignments = defaultdict(set)

    rows = session.exec(select(ArticleStory)).all()

    for row in rows:
        assignments[row.article_id].add(row.story_id)

    return assignments


def get_known_story_pairs(assignments):
    """
    Generate every unique article pair that already
    belongs to the same story.
    """
    articles_by_story = defaultdict(list)

    for article_id, story_ids in assignments.items():
        for story_id in story_ids:
            articles_by_story[story_id].append(article_id)

    known_pairs = set()

    for article_ids in articles_by_story.values():
        for article_a, article_b in combinations(
            sorted(set(article_ids)), 2
        ):
            known_pairs.add(normalize_pair(article_a, article_b))

    return known_pairs


def get_similarity_band(similarity):
    for band_name, lower, upper in SIMILARITY_BANDS:
        if lower <= similarity < upper:
            return band_name

    return None


def sample_new_candidates(candidates, known_pairs):
    rng = random.Random(RANDOM_SEED)

    # Remove existing story pairs and development pairs.
    eligible = {
        pair_key: pair
        for pair_key, pair in candidates.items()
        if pair_key not in known_pairs
        and pair_key not in DEVELOPMENT_PAIRS
    }

    bands = defaultdict(list)

    for pair_key, pair in eligible.items():
        band = get_similarity_band(pair["similarity"])

        if band:
            bands[band].append((pair_key, pair))

    # Start with approximately equal representation.
    quotas = {
        "very_high": 11,
        "high": 10,
        "moderate": 10,
        "lower": 10,
    }

    selected = []

    # Sample each band, then redistribute any unused quota.
    remaining = TOTAL_NEW_CANDIDATES

    for band_name, _, _ in SIMILARITY_BANDS:
        pool = bands[band_name]
        rng.shuffle(pool)

        take = min(quotas[band_name], len(pool))

        selected.extend(pool[:take])
        remaining -= take

    # Fill any shortfall from the remaining eligible candidates.
    selected_keys = {key for key, _ in selected}

    if remaining > 0:
        leftovers = [
            (key, pair)
            for key, pair in eligible.items()
            if key not in selected_keys
        ]

        rng.shuffle(leftovers)
        selected.extend(leftovers[:remaining])

    if len(selected) != TOTAL_NEW_CANDIDATES:
        raise ValueError(
            f"Could only select {len(selected)} new candidates; "
            f"expected {TOTAL_NEW_CANDIDATES}."
        )

    return selected


def article_metadata(article):
    return {
        "id": article.id,
        "title": article.title,
        "source": article.source,
        "published_at": (
            article.published_at.isoformat()
            if article.published_at
            else None
        ),
    }


def main():
    with Session(engine) as session:
        print("Loading article vectors...")

        article_vectors = load_article_vectors(session)

        print(f"Articles loaded: {len(article_vectors)}")

        print("Calculating article similarities...")

        similarities = calculate_article_similarities(
            article_vectors
        )

        print(f"Similarity pairs calculated: {len(similarities)}")

        candidates = build_top_k_candidates(similarities)

        print(f"Top-{TOP_K} candidate pairs: {len(candidates)}")

        assignments = load_story_assignments(session)
        known_pairs = get_known_story_pairs(assignments)

        print(f"Existing within-story pairs: {len(known_pairs)}")

        articles = {
            article.id: article
            for article in session.exec(select(Article)).all()
        }

        # Existing pairs are anchors, not part of the new
        # held-out candidate accuracy calculation.
        anchor_pairs = []

        for pair_key in sorted(known_pairs):
            pair = candidates.get(pair_key)

            if pair is None:
                continue

            anchor_pairs.append((pair_key, pair))

        new_candidates = sample_new_candidates(
            candidates,
            known_pairs,
        )

        sample = []

        def add_sample_entry(pair_key, pair, role):
            article_id_a, article_id_b = pair_key

            if article_id_a not in articles or article_id_b not in articles:
                return

            sample.append({
                "pair_id": f"{article_id_a}_{article_id_b}",
                "evaluation_role": role,
                "similarity_band": get_similarity_band(
                    pair["similarity"]
                ),
                "similarity": round(pair["similarity"], 5),
                "title_similarity": round(
                    pair.get("title_similarity", 0.0), 5
                ),
                "time_difference_days": pair.get(
                    "time_difference_days"
                ),
                "article_a": article_metadata(articles[article_id_a]),
                "article_b": article_metadata(articles[article_id_b]),
                "expected_relationship": None,
                "label_notes": "",
            })

        for pair_key, pair in anchor_pairs:
            add_sample_entry(pair_key, pair, "known_anchor")

        for pair_key, pair in new_candidates:
            add_sample_entry(pair_key, pair, "held_out_candidate")

        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

        output = {
            "sample_version": "2026-12-04-v1",
            "random_seed": RANDOM_SEED,
            "top_k": TOP_K,
            "total_pairs": len(sample),
            "known_anchor_pairs": sum(
                item["evaluation_role"] == "known_anchor"
                for item in sample
            ),
            "held_out_candidates": sum(
                item["evaluation_role"] == "held_out_candidate"
                for item in sample
            ),
            "label_instructions": {
                "allowed_labels": [
                    "duplicate",
                    "related",
                    "new_development",
                    "unrelated",
                    "insufficient_evidence",
                ],
                "instruction": (
                    "Manually label each pair before running Gemini. "
                    "Do not use Gemini predictions as expected labels."
                ),
            },
            "pairs": sample,
        }

        OUTPUT_PATH.write_text(
            json.dumps(output, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print("\n" + "=" * 60)
        print("SAMPLE GENERATION COMPLETE")
        print("=" * 60)
        print(f"Known anchors: {output['known_anchor_pairs']}")
        print(f"Held-out candidates: {output['held_out_candidates']}")
        print(f"Total pairs: {output['total_pairs']}")
        print(f"Output: {OUTPUT_PATH}")

        print("\nHeld-out similarity distribution:")

        for band_name, _, _ in SIMILARITY_BANDS:
            count = sum(
                item["similarity_band"] == band_name
                and item["evaluation_role"] == "held_out_candidate"
                for item in sample
            )
            print(f"  {band_name}: {count}")


if __name__ == "__main__":
    main()
