
from collections import Counter, defaultdict
from itertools import combinations

from sqlmodel import Session, select

from backend.app.database.connection import engine
from backend.app.database.models import ArticleStory
from backend.app.intelligence.article_similarity import (
    load_article_vectors,
    calculate_article_similarities,
)


TOP_K = 10
MAX_SAMPLE_CANDIDATES = 20


# Each configuration applies filters to the same top-K candidate pool.
# None means that the corresponding filter is disabled.

FILTER_CONFIGS = [
    {
        "name": "baseline",
        "min_similarity": None,
        "min_title_similarity": None,
        "max_days": None,
    },

    # Semantic similarity only
    {
        "name": "sim_090",
        "min_similarity": 0.90,
        "min_title_similarity": None,
        "max_days": None,
    },
    {
        "name": "sim_093",
        "min_similarity": 0.93,
        "min_title_similarity": None,
        "max_days": None,
    },
    {
        "name": "sim_095",
        "min_similarity": 0.95,
        "min_title_similarity": None,
        "max_days": None,
    },
    {
        "name": "sim_097",
        "min_similarity": 0.97,
        "min_title_similarity": None,
        "max_days": None,
    },

    # Title similarity only
    {
        "name": "title_005",
        "min_similarity": None,
        "min_title_similarity": 0.05,
        "max_days": None,
    },
    {
        "name": "title_010",
        "min_similarity": None,
        "min_title_similarity": 0.10,
        "max_days": None,
    },
    {
        "name": "title_020",
        "min_similarity": None,
        "min_title_similarity": 0.20,
        "max_days": None,
    },
    {
        "name": "title_030",
        "min_similarity": None,
        "min_title_similarity": 0.30,
        "max_days": None,
    },
    {
        "name": "title_045",
        "min_similarity": None,
        "min_title_similarity": 0.45,
        "max_days": None,
    },

    # Publication time only
    {
        "name": "time_030d",
        "min_similarity": None,
        "min_title_similarity": None,
        "max_days": 30,
    },
    {
        "name": "time_090d",
        "min_similarity": None,
        "min_title_similarity": None,
        "max_days": 90,
    },
    {
        "name": "time_180d",
        "min_similarity": None,
        "min_title_similarity": None,
        "max_days": 180,
    },
    {
        "name": "time_365d",
        "min_similarity": None,
        "min_title_similarity": None,
        "max_days": 365,
    },

    # Combined filters
    {
        "name": "balanced_probe",
        "min_similarity": 0.93,
        "min_title_similarity": 0.10,
        "max_days": 365,
    },
    {
        "name": "combined_095_010_365",
        "min_similarity": 0.95,
        "min_title_similarity": 0.10,
        "max_days": 365,
    },
    {
        "name": "combined_095_020_365",
        "min_similarity": 0.95,
        "min_title_similarity": 0.20,
        "max_days": 365,
    },
    {
        "name": "combined_093_010_180",
        "min_similarity": 0.93,
        "min_title_similarity": 0.10,
        "max_days": 180,
    },
    {
        "name": "combined_090_005_180",
        "min_similarity": 0.90,
        "min_title_similarity": 0.05,
        "max_days": 180,
    },
    {
        "name": "combined_090_010_090",
        "min_similarity": 0.90,
        "min_title_similarity": 0.10,
        "max_days": 90,
    },

    # Previous strict duplicate thresholds, for comparison
    {
        "name": "old_duplicate_rules",
        "min_similarity": 0.97,
        "min_title_similarity": 0.45,
        "max_days": 3,
    },
]


def get_story_assignments(session):
    article_stories = defaultdict(set)
    story_articles = defaultdict(list)

    associations = session.exec(
        select(ArticleStory)
    ).all()

    for association in associations:
        article_stories[association.article_id].add(
            association.story_id
        )

        story_articles[association.story_id].append(
            association.article_id
        )

    return article_stories, story_articles


def generate_top_k_candidates(pairs, top_k):
    neighbors = defaultdict(list)

    for pair in pairs:
        article_a = pair["article_id_a"]
        article_b = pair["article_id_b"]

        neighbors[article_a].append(
            (pair["similarity"], article_b, pair)
        )

        neighbors[article_b].append(
            (pair["similarity"], article_a, pair)
        )

    candidate_pairs = {}
    neighbor_ranks = {}

    for article_id, article_neighbors in neighbors.items():
        article_neighbors.sort(
            key=lambda item: item[0],
            reverse=True
        )

        for rank, (similarity, neighbor_id, pair) in enumerate(
            article_neighbors[:top_k],
            start=1
        ):
            neighbor_ranks[(article_id, neighbor_id)] = rank

            key = tuple(sorted((article_id, neighbor_id)))
            candidate_pairs[key] = pair

    return candidate_pairs, neighbor_ranks


def get_known_story_pairs(story_articles):
    known_pairs = {}

    for story_id, article_ids in story_articles.items():
        unique_ids = sorted(set(article_ids))

        for article_a, article_b in combinations(unique_ids, 2):
            key = (article_a, article_b)
            known_pairs.setdefault(key, []).append(story_id)

    return known_pairs


def get_pair_status(article_a, article_b, assignments):
    stories_a = assignments.get(article_a, set())
    stories_b = assignments.get(article_b, set())

    if stories_a & stories_b:
        return "SAME STORY"

    if stories_a and stories_b:
        return "CROSS-STORY"

    if stories_a or stories_b:
        return "PARTIAL"

    return "UNASSIGNED"


def passes_filters(pair, config):
    similarity = pair["similarity"]
    title_similarity = pair["title_similarity"]
    time_difference = pair["time_difference_days"]

    min_similarity = config["min_similarity"]
    min_title_similarity = config["min_title_similarity"]
    max_days = config["max_days"]

    if (
        min_similarity is not None
        and similarity < min_similarity
    ):
        return False

    if (
        min_title_similarity is not None
        and title_similarity < min_title_similarity
    ):
        return False

    # If a time filter is enabled, missing dates fail the filter.
    if max_days is not None:
        if time_difference is None:
            return False

        if time_difference > max_days:
            return False

    return True


def evaluate_configuration(
    config,
    candidate_pairs,
    known_pairs,
    assignments,
):
    surviving = {
        key: pair
        for key, pair in candidate_pairs.items()
        if passes_filters(pair, config)
    }

    recovered_known = [
        key for key in known_pairs
        if key in surviving
    ]

    missed_known = [
        key for key in known_pairs
        if key not in surviving
    ]

    status_counts = Counter()

    for pair in surviving.values():
        status = get_pair_status(
            pair["article_id_a"],
            pair["article_id_b"],
            assignments,
        )
        status_counts[status] += 1

    return {
        "config": config,
        "surviving": surviving,
        "total": len(surviving),
        "recovered": len(recovered_known),
        "known_total": len(known_pairs),
        "missed_known": missed_known,
        "status_counts": status_counts,
    }


def print_configuration_table(results):
    print("\n" + "=" * 105)
    print("FILTER CONFIGURATION COMPARISON")
    print("=" * 105)

    print(
        f"{'Configuration':<29}"
        f"{'Candidates':>12}"
        f"{'Recall':>12}"
        f"{'Same story':>13}"
        f"{'Partial':>11}"
        f"{'Cross-story':>14}"
        f"{'Unassigned':>14}"
    )

    print("-" * 105)

    for result in results:
        config = result["config"]
        counts = result["status_counts"]

        recall = (
            f"{result['recovered']}/{result['known_total']}"
        )

        print(
            f"{config['name']:<29}"
            f"{result['total']:>12}"
            f"{recall:>12}"
            f"{counts['SAME STORY']:>13}"
            f"{counts['PARTIAL']:>11}"
            f"{counts['CROSS-STORY']:>14}"
            f"{counts['UNASSIGNED']:>14}"
        )


def print_known_pair_details(
    known_pairs,
    candidate_pairs,
    neighbor_ranks,
    results,
):
    print("\n" + "=" * 90)
    print("KNOWN STORY PAIR FILTER SURVIVAL")
    print("=" * 90)

    for key, story_ids in sorted(known_pairs.items()):
        article_a, article_b = key
        pair = candidate_pairs.get(key)

        print("\n" + "-" * 90)
        print(
            f"Articles {article_a} and {article_b}"
            f" | Story IDs: {story_ids}"
        )

        if pair is None:
            print("Not present in the original top-K candidate pool.")
            continue

        print(f"Semantic similarity: {pair['similarity']:.4f}")
        print(f"Title similarity: {pair['title_similarity']:.4f}")

        days = pair["time_difference_days"]
        print(
            f"Time difference: {days:.2f} days"
            if days is not None
            else "Time difference: unavailable"
        )

        print(
            f"Neighbor ranks: "
            f"{neighbor_ranks.get((article_a, article_b))} / "
            f"{neighbor_ranks.get((article_b, article_a))}"
        )

        surviving_configs = [
            result["config"]["name"]
            for result in results
            if key in result["surviving"]
        ]

        print(
            "Survives configurations:",
            ", ".join(surviving_configs)
            if surviving_configs
            else "NONE"
        )


def print_balanced_probe_report(result):
    print("\n" + "=" * 90)
    print("BALANCED PROBE - CANDIDATE INSPECTION")
    print("=" * 90)

    candidates = list(result["surviving"].values())

    source_counts = Counter(
        tuple(sorted((pair["source_a"], pair["source_b"])))
        for pair in candidates
    )

    print("\nSource distribution:")

    for source_pair, count in source_counts.most_common():
        print(f"{source_pair}: {count}")

    candidates.sort(
        key=lambda pair: pair["similarity"],
        reverse=True
    )

    print(
        f"\nShowing up to {MAX_SAMPLE_CANDIDATES} "
        f"of {len(candidates)} surviving candidates:"
    )

    for index, pair in enumerate(
        candidates[:MAX_SAMPLE_CANDIDATES],
        start=1
    ):
        print("\n" + "-" * 90)
        print(f"Candidate {index}")
        print(f"Similarity: {pair['similarity']:.4f}")
        print(f"Title similarity: {pair['title_similarity']:.4f}")

        days = pair["time_difference_days"]
        print(
            f"Time difference: {days:.2f} days"
            if days is not None
            else "Time difference: unavailable"
        )

        print(
            f"Article A [{pair['article_id_a']}] "
            f"({pair['source_a']})"
        )
        print(pair["title_a"])

        print(
            f"Article B [{pair['article_id_b']}] "
            f"({pair['source_b']})"
        )
        print(pair["title_b"])


def main():
    print("=" * 90)
    print("SIGNALTHREAD - STORY CANDIDATE FILTER ANALYSIS")
    print("=" * 90)

    with Session(engine) as session:
        print("\nLoading article embeddings...")
        article_vectors = load_article_vectors(session)

        print(f"Articles loaded: {len(article_vectors)}")

        print("\nLoading existing story assignments...")
        assignments, story_articles = get_story_assignments(session)

        print(f"Existing stories: {len(story_articles)}")
        print(f"Assigned articles: {len(assignments)}")

        print("\nCalculating article similarities...")
        pairs = calculate_article_similarities(article_vectors)

    print(f"Article pairs evaluated: {len(pairs)}")

    print("\nGenerating top-K candidate pool...")
    candidate_pairs, neighbor_ranks = generate_top_k_candidates(
        pairs,
        TOP_K,
    )

    print(f"Top-K setting: {TOP_K}")
    print(f"Candidate pool size: {len(candidate_pairs)}")

    known_pairs = get_known_story_pairs(story_articles)
    print(f"Known story pairs: {len(known_pairs)}")

    print("\nEvaluating filter configurations...")

    results = [
        evaluate_configuration(
            config,
            candidate_pairs,
            known_pairs,
            assignments,
        )
        for config in FILTER_CONFIGS
    ]

    print_configuration_table(results)

    print_known_pair_details(
        known_pairs,
        candidate_pairs,
        neighbor_ranks,
        results,
    )

    # balanced_result = next(
    #     result
    #     for result in results
    #     if result["config"]["name"] == "balanced_probe"
    # )

    # print_balanced_probe_report(balanced_result)

    sim_095_result = next(
        result
        for result in results
        if result["config"]["name"] == "sim_095"
    )

    print_balanced_probe_report(sim_095_result)

    print("\n" + "=" * 90)
    print("ANALYSIS COMPLETED")
    print("No database records were modified.")
    print("No Gemini API calls were made.")
    print("=" * 90)


if __name__ == "__main__":
    main()
