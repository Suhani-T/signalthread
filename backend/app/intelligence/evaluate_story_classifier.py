import json
import time
from collections import Counter
from pathlib import Path

from sqlmodel import Session, select

from backend.app.database.connection import engine
from backend.app.database.models import Article
from backend.app.intelligence.story_classifier import (
    CLASSIFIER_PROMPT_VERSION,
    classify_article_pair,
)

SAMPLE_PATH = Path("data/story_classifier_eval_sample.json")
RESULTS_PATH = Path("data/story_classifier_eval_results_v3.json")
REQUEST_DELAY_SECONDS = 5

LABELS = [
    "duplicate",
    "related",
    "new_development",
    "unrelated",
    "insufficient_evidence",
]


def load_sample():
    if not SAMPLE_PATH.exists():
        raise FileNotFoundError(
            f"{SAMPLE_PATH} not found. Copy the labelled evaluation sample "
            "to this path before running the evaluator."
        )

    sample = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    pairs = [
        pair for pair in sample["pairs"]
        if pair["evaluation_role"] == "held_out_candidate"
    ]

    if len(pairs) != 41:
        raise ValueError(f"Expected 41 held-out pairs, found {len(pairs)}.")

    missing_labels = [
        pair["pair_id"]
        for pair in pairs
        if pair.get("expected_relationship") not in LABELS
    ]
    if missing_labels:
        raise ValueError(f"Missing or invalid human labels: {missing_labels}")

    pair_ids = [pair["pair_id"] for pair in pairs]
    if len(pair_ids) != len(set(pair_ids)):
        raise ValueError("Duplicate pair IDs found in the evaluation sample.")

    return sample, pairs


def load_previous_results(sample_version):
    if not RESULTS_PATH.exists():
        return {}

    saved = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    if saved.get("sample_version") != sample_version:
        raise ValueError(
            "Existing results belong to a different sample version. "
            f"Expected {sample_version}, found {saved.get('sample_version')}."
        )

    if saved.get("classifier_prompt_version") != CLASSIFIER_PROMPT_VERSION:
        raise ValueError(
            "Existing results were generated with a different classifier "
            f"prompt version. Expected {CLASSIFIER_PROMPT_VERSION}, "
            f"found {saved.get('classifier_prompt_version')}. "
            "Delete the results file to re-run with the current prompt."
        )

    return {
        item["pair_id"]: item
        for item in saved.get("results", [])
        if item.get("status") == "success"
    }


def save_results(sample_version, results):
    payload = {
        "sample_version": sample_version,
        "classifier_prompt_version": CLASSIFIER_PROMPT_VERSION,
        "evaluation_type": "held_out_pair_classifier_evaluation",
        "database_modified": False,
        "results": list(results.values()),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def calculate_metrics(results):
    completed = [
        item for item in results.values()
        if item.get("status") == "success"
    ]

    if not completed:
        print("\nNo successful predictions to score.")
        return

    total = len(completed)
    correct = sum(
        item["expected_relationship"] == item["predicted_relationship"]
        for item in completed
    )

    print("\n" + "=" * 72)
    print("HELD-OUT STORY CLASSIFIER EVALUATION")
    print("=" * 72)
    print(f"Completed predictions: {total}/41")
    print(f"Correct predictions:    {correct}/{total}")
    print(f"Accuracy:               {correct / total:.1%}")

    actual_counts = Counter(item["expected_relationship"] for item in completed)
    predicted_counts = Counter(item["predicted_relationship"] for item in completed)

    print("\nPer-class metrics")
    print(f"{'Label':<22}{'Support':>8}{'Precision':>12}{'Recall':>10}{'F1':>10}")

    for label in LABELS:
        true_positive = sum(
            item["expected_relationship"] == label
            and item["predicted_relationship"] == label
            for item in completed
        )
        support = actual_counts[label]
        predicted = predicted_counts[label]

        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        print(
            f"{label:<22}{support:>8}{precision:>11.1%}"
            f"{recall:>10.1%}{f1:>10.1%}"
        )

    print("\nConfusion matrix (rows = human label, columns = Gemini prediction)")
    print(f"{'':<22}" + "".join(f"{label[:10]:>12}" for label in LABELS))
    for actual in LABELS:
        row = []
        for predicted in LABELS:
            count = sum(
                item["expected_relationship"] == actual
                and item["predicted_relationship"] == predicted
                for item in completed
            )
            row.append(count)
        print(f"{actual:<22}" + "".join(f"{count:>12}" for count in row))

    mismatches = [
        item for item in completed
        if item["expected_relationship"] != item["predicted_relationship"]
    ]

    print(f"\nMisclassified pairs: {len(mismatches)}")
    for item in mismatches:
        print(
            f"- {item['pair_id']}: expected={item['expected_relationship']}, "
            f"predicted={item['predicted_relationship']}, "
            f"confidence={item.get('confidence', 0):.2f}"
        )

    failed = [
        item for item in results.values()
        if item.get("status") != "success"
    ]
    print(f"\nPairs still needing a prediction: {41 - total}")
    if failed:
        print("Failed attempts:")
        for item in failed:
            print(f"- {item['pair_id']}: {item.get('error', 'Unknown error')}")


def main():
    sample, pairs = load_sample()
    sample_version = sample["sample_version"]
    results = load_previous_results(sample_version)

    article_ids = {
        article_id
        for pair in pairs
        for article_id in (pair["article_a"]["id"], pair["article_b"]["id"])
    }

    print(f"Sample version: {sample_version}")
    print(f"Classifier prompt version: {CLASSIFIER_PROMPT_VERSION}")
    print(f"Human-labelled held-out pairs: {len(pairs)}")
    print(f"Unique articles needed: {len(article_ids)}")
    print(f"Already completed (resume): {len(results)}")
    print("Database mode: read-only; no story assignments will be written.")

    with Session(engine) as session:
        articles = session.exec(
            select(Article).where(Article.id.in_(article_ids))
        ).all()
        article_by_id = {article.id: article for article in articles}

        missing_articles = article_ids - set(article_by_id)
        if missing_articles:
            raise ValueError(f"Articles missing from database: {sorted(missing_articles)}")

        for index, pair in enumerate(pairs, start=1):
            pair_id = pair["pair_id"]

            if pair_id in results:
                print(f"[{index}/41] {pair_id}: already completed; skipping")
                continue

            article_a = article_by_id[pair["article_a"]["id"]]
            article_b = article_by_id[pair["article_b"]["id"]]

            print(
                f"\n[{index}/41] Classifying {pair_id} | "
                f"human label: {pair['expected_relationship']}"
            )

            try:
                assessment = classify_article_pair(article_a, article_b)
                prediction = assessment.model_dump()

                results[pair_id] = {
                    "pair_id": pair_id,
                    "expected_relationship": pair["expected_relationship"],
                    "predicted_relationship": prediction["relationship"],
                    "confidence": prediction["confidence"],
                    "reasoning": prediction["reasoning"],
                    "shared_story": prediction["shared_story"],
                    "temporal_direction": prediction["temporal_direction"],
                    "supporting_evidence": prediction["supporting_evidence"],
                    "similarity": pair["similarity"],
                    "similarity_band": pair["similarity_band"],
                    "status": "success",
                }

                print(
                    f"  Gemini: {prediction['relationship']} "
                    f"(confidence={prediction['confidence']:.2f})"
                )

            except Exception as exc:
                results[pair_id] = {
                    "pair_id": pair_id,
                    "expected_relationship": pair["expected_relationship"],
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                print(f"  ERROR: {type(exc).__name__}: {exc}")

            save_results(sample_version, results)

            if index < len(pairs):
                time.sleep(REQUEST_DELAY_SECONDS)

    calculate_metrics(results)
    print(f"\nDetailed results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
