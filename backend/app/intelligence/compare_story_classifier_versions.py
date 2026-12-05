
import json
from pathlib import Path

LABELS = [
    "duplicate",
    "related",
    "new_development",
    "unrelated",
    "insufficient_evidence",
]

DATA_DIR = Path("data")

V1_PATH = DATA_DIR / "story_classifier_eval_results_v1.json"
V2_PATH = DATA_DIR / "story_classifier_eval_results.json"

# The four errors from the original v1 evaluation.
PREVIOUS_V1_ERRORS = {
    "678_724",
    "357_464",
    "493_507",
    "157_161",
}


def load_results(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    results = data.get("results")

    if not isinstance(results, list):
        raise ValueError(f"Missing or invalid 'results' list in {path}")

    predictions = {}

    for item in results:
        pair_id = item.get("pair_id")

        if not pair_id:
            continue

        if item.get("status") == "error":
            continue

        expected = item.get("expected_relationship")
        predicted = item.get("predicted_relationship")

        if expected not in LABELS or predicted not in LABELS:
            continue

        predictions[pair_id] = {
            "expected": expected,
            "predicted": predicted,
            "confidence": item.get("confidence"),
        }

    return data, predictions


def calculate_metrics(predictions):
    confusion = {
        actual: {predicted: 0 for predicted in LABELS}
        for actual in LABELS
    }

    for item in predictions.values():
        confusion[item["expected"]][item["predicted"]] += 1

    metrics = {}

    for label in LABELS:
        true_positive = confusion[label][label]

        support = sum(confusion[label].values())

        predicted_count = sum(
            confusion[actual][label]
            for actual in LABELS
        )

        precision = (
            true_positive / predicted_count
            if predicted_count else 0.0
        )

        recall = (
            true_positive / support
            if support else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        metrics[label] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    total = len(predictions)

    correct = sum(
        item["expected"] == item["predicted"]
        for item in predictions.values()
    )

    accuracy = correct / total if total else 0.0

    return confusion, metrics, total, correct, accuracy


def print_metrics(version, predictions):
    confusion, metrics, total, correct, accuracy = (
        calculate_metrics(predictions)
    )

    print(f"\n{'=' * 75}")
    print(f"{version} — COMMON-PAIR EVALUATION")
    print(f"{'=' * 75}")

    print(f"Completed pairs: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {accuracy:.1%}")

    print("\nPer-class metrics")
    print(
        f"{'Label':<23}"
        f"{'Support':>9}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
        f"{'F1':>10}"
    )

    for label, values in metrics.items():
        print(
            f"{label:<23}"
            f"{values['support']:>9}"
            f"{values['precision']:>11.1%}"
            f"{values['recall']:>10.1%}"
            f"{values['f1']:>10.1%}"
        )

    print("\nConfusion matrix")
    print("Rows = human labels; columns = Gemini predictions")

    print(f"{'Human label':<23}", end="")

    for label in LABELS:
        print(f"{label[:10]:>12}", end="")

    print()

    for actual in LABELS:
        print(f"{actual:<23}", end="")

        for predicted in LABELS:
            print(f"{confusion[actual][predicted]:>12}", end="")

        print()

    return accuracy, metrics


def main():
    v1_data, v1 = load_results(V1_PATH)
    v2_data, v2 = load_results(V2_PATH)

    common_ids = sorted(set(v1) & set(v2))
    v1_only = sorted(set(v1) - set(v2))
    v2_only = sorted(set(v2) - set(v1))

    if not common_ids:
        raise ValueError("No common evaluated pairs between v1 and v2.")

    # Compare only identical pairs with identical human labels.
    v1_common = {pair_id: v1[pair_id] for pair_id in common_ids}
    v2_common = {pair_id: v2[pair_id] for pair_id in common_ids}

    for pair_id in common_ids:
        if v1[pair_id]["expected"] != v2[pair_id]["expected"]:
            raise ValueError(
                f"Human label mismatch for pair {pair_id}"
            )

    print("=" * 75)
    print("SIGNALTHREAD — STORY CLASSIFIER VERSION COMPARISON")
    print("=" * 75)

    print(f"V1 sample version: {v1_data.get('sample_version', 'unknown')}")
    print(f"V2 sample version: {v2_data.get('sample_version', 'unknown')}")
    print(f"V1 completed predictions: {len(v1)}")
    print(f"V2 completed predictions: {len(v2)}")
    print(f"Common pairs: {len(common_ids)}")
    print(f"Only in v1: {v1_only}")
    print(f"Only in v2: {v2_only}")

    v1_accuracy, v1_metrics = print_metrics("V1", v1_common)
    v2_accuracy, v2_metrics = print_metrics("V2", v2_common)

    print(f"\n{'=' * 75}")
    print("VERSION-TO-VERSION CHANGE")
    print(f"{'=' * 75}")

    print(f"V1 accuracy: {v1_accuracy:.1%}")
    print(f"V2 accuracy: {v2_accuracy:.1%}")
    print(f"Accuracy change: {(v2_accuracy - v1_accuracy) * 100:+.1f} percentage points")

    print("\nPer-class F1 change")

    for label in LABELS:
        old_f1 = v1_metrics[label]["f1"]
        new_f1 = v2_metrics[label]["f1"]

        print(
            f"{label:<23}"
            f"{old_f1:>8.1%} -> {new_f1:<8.1%}"
            f"({(new_f1 - old_f1) * 100:+.1f} pp)"
        )

    fixed_errors = []
    remaining_errors = []
    new_errors = []

    for pair_id in common_ids:
        old = v1[pair_id]
        new = v2[pair_id]

        old_wrong = old["expected"] != old["predicted"]
        new_wrong = new["expected"] != new["predicted"]

        if old_wrong and not new_wrong:
            fixed_errors.append(pair_id)

        elif old_wrong and new_wrong:
            remaining_errors.append(pair_id)

        elif not old_wrong and new_wrong:
            new_errors.append(pair_id)

    print("\nError comparison")
    print(f"Errors fixed by v2: {fixed_errors}")
    print(f"Errors remaining in v2: {remaining_errors}")
    print(f"New errors introduced by v2: {new_errors}")

    print("\nPrevious four v1 errors")

    for pair_id in sorted(PREVIOUS_V1_ERRORS):
        if pair_id not in common_ids:
            print(f"{pair_id}: not present in common evaluation")
            continue

        old = v1[pair_id]
        new = v2[pair_id]

        old_status = (
            "CORRECT" if old["expected"] == old["predicted"]
            else "WRONG"
        )

        new_status = (
            "CORRECT" if new["expected"] == new["predicted"]
            else "WRONG"
        )

        print(
            f"{pair_id}: "
            f"V1={old['predicted']} ({old_status}) | "
            f"V2={new['predicted']} ({new_status})"
        )

    print("\nAll v2 misclassifications on common pairs")

    for pair_id in common_ids:
        item = v2[pair_id]

        if item["expected"] != item["predicted"]:
            print(
                f"{pair_id}: "
                f"expected={item['expected']}, "
                f"predicted={item['predicted']}, "
                f"confidence={item['confidence']}"
            )

    print("\nComparison completed. No database records were modified.")


if __name__ == "__main__":
    main()
