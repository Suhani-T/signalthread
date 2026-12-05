
import json
from pathlib import Path

sample_path = Path("data/story_classifier_eval_sample.json")

with sample_path.open("r", encoding="utf-8") as file:
    data = json.load(file)

pairs = [
    pair
    for pair in data["pairs"]
    if pair.get("evaluation_role") == "held_out_candidate"
]

missing = []

for pair in pairs:
    article_a = pair["article_a"]["id"]
    article_b = pair["article_b"]["id"]
    label = pair.get("expected_relationship")

    if label is None:
        missing.append(f"{article_a}_{article_b}")

print("Held-out pairs:", len(pairs))
print("Labelled pairs:", len(pairs) - len(missing))
print("Missing labels:", missing)

if len(pairs) != 41 or missing:
    print("\nVALIDATION FAILED")
else:
    print("\nVALIDATION PASSED")
