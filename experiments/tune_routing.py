
import json

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score

from src.config import RESULTS_DIR

from src.evaluation.metrics import (
    classification_metrics,
)


THRESHOLDS = [
    0.50, 0.60, 0.70,
    0.80, 0.85, 0.90,
    0.95, 0.98, 0.99
]

BUDGETS = [
    0.10, 0.20, 0.30,
    0.40, 0.50, 0.75
]

ALPHAS = [
    0.25, 0.50, 0.75
]


def load_records(split):

    path = (
        RESULTS_DIR
        / f"classification_raw_{split}.jsonl"
    )

    with open(path, encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def predict(result, threshold):

    support = result["support_score"]
    refute = result["refute_score"]

    strongest = max(support, refute)

    if strongest < threshold:
        return "NO_INFORMATION"

    if support >= refute:
        return "SUPPORTS"

    return "REFUTES"


def uncertainty(result, threshold):

    strongest = max(
        result["support_score"],
        result["refute_score"]
    )

    # Distance from the evidence decision boundary.
    # Smaller distance means greater uncertainty.

    return 1.0 - abs(
        strongest - threshold
    )


def optimize_threshold(records, method):

    gold = [
        record["gold_label"]
        for record in records
    ]

    candidates = []

    for threshold in THRESHOLDS:

        predicted = [
            predict(
                record["predictions"][method],
                threshold
            )
            for record in records
        ]

        metrics = classification_metrics(
            gold,
            predicted
        )

        candidates.append({
            "method": method,
            "threshold": threshold,
            **metrics,
        })

    best = max(
        candidates,
        key=lambda item: item["macro_f1"]
    )

    return best, candidates


def get_scores(
    records,
    strategy,
    initial_threshold,
    alpha=0.5
):

    scores = []

    for record in records:

        initial = record["predictions"]["hybrid"]

        u = uncertainty(
            initial,
            initial_threshold
        )

        d = record["disagreement"]

        if strategy == "confidence":
            score = u

        elif strategy == "disagreement":
            score = d

        elif strategy == "combined":
            score = alpha * u + (1 - alpha) * d

        else:
            raise ValueError(strategy)

        scores.append(score)

    return np.array(scores)


def select_at_budget(scores, budget):

    count = int(
        round(len(scores) * budget)
    )

    indices = np.argsort(
        -scores,
        kind="stable"
    )

    selected = np.zeros(
        len(scores),
        dtype=bool
    )

    selected[indices[:count]] = True

    return selected


def evaluate_routing(
    records,
    selected,
    initial_threshold,
    deep_threshold
):

    gold = []
    predicted = []
    pair_counts = []

    corrected = 0
    harmed = 0

    for record, verify in zip(
        records, selected
    ):

        initial = record["predictions"]["hybrid"]

        deep = record[
            "predictions"
        ]["always_verify"]

        gold_label = record["gold_label"]

        initial_label = predict(
            initial,
            initial_threshold
        )

        final_label = initial_label

        pairs = initial["pair_count"]

        if verify:

            final_label = predict(
                deep,
                deep_threshold
            )

            pairs += deep["pair_count"]

            if (
                initial_label != gold_label
                and final_label == gold_label
            ):
                corrected += 1

            if (
                initial_label == gold_label
                and final_label != gold_label
            ):
                harmed += 1

        gold.append(gold_label)
        predicted.append(final_label)
        pair_counts.append(pairs)

    metrics = classification_metrics(
        gold,
        predicted
    )

    return {
        **metrics,
        "verification_rate": float(
            np.mean(selected)
        ),
        "average_nli_pairs": float(
            np.mean(pair_counts)
        ),
        "corrected_claims": corrected,
        "harmed_claims": harmed,
    }


def main():

    records = load_records("train")

    if len(records) != 809:
        raise ValueError(
            f"Expected 809 training claims, "
            f"found {len(records)}"
        )

    if len({
        item["claim_id"] for item in records
    }) != len(records):
        raise ValueError("Duplicate claim IDs")

    print(
        f"Training claims: {len(records)}"
    )

    best_thresholds = {}
    threshold_rows = []

    for method in [
        "bm25",
        "dense",
        "hybrid",
        "always_verify"
    ]:

        best, candidates = optimize_threshold(
            records,
            method
        )

        best_thresholds[method] = (
            best["threshold"]
        )

        threshold_rows.extend(candidates)

    initial_threshold = (
        best_thresholds["hybrid"]
    )

    deep_threshold = (
        best_thresholds["always_verify"]
    )

    print("\nOPTIMIZED EVIDENCE THRESHOLDS")

    print(
        json.dumps(
            best_thresholds,
            indent=2
        )
    )

    pd.DataFrame(threshold_rows).to_csv(
        RESULTS_DIR
        / "training_threshold_search.csv",
        index=False
    )

    # Determine whether routing scores
    # predict incorrect initial classifications.

    errors = [
        int(
            predict(
                item["predictions"]["hybrid"],
                initial_threshold
            ) != item["gold_label"]
        )
        for item in records
    ]

    routing_rows = []
    auc_rows = []

    strategies = [
        ("confidence", 1.0),
        ("disagreement", 0.0),
        *[
            ("combined", alpha)
            for alpha in ALPHAS
        ],
    ]

    for strategy, alpha in strategies:

        scores = get_scores(
            records,
            strategy,
            initial_threshold,
            alpha
        )

        auc = (
            float(roc_auc_score(errors, scores))
            if len(set(errors)) == 2
            else None
        )

        auc_rows.append({
            "strategy": strategy,
            "alpha": alpha,
            "error_detection_auc": auc,
        })

        for budget in BUDGETS:

            selected = select_at_budget(
                scores,
                budget
            )

            metrics = evaluate_routing(
                records,
                selected,
                initial_threshold,
                deep_threshold
            )

            routing_rows.append({
                "strategy": strategy,
                "alpha": alpha,
                "target_budget": budget,
                **metrics,
            })

    # No additional verification baseline.

    baseline = evaluate_routing(
        records,
        np.zeros(len(records), dtype=bool),
        initial_threshold,
        deep_threshold
    )

    # Always verify baseline.

    always = evaluate_routing(
        records,
        np.ones(len(records), dtype=bool),
        initial_threshold,
        deep_threshold
    )

    df = pd.DataFrame(routing_rows)

    df["nli_pair_savings_percent"] = (
        1 - (
            df["average_nli_pairs"]
            / always["average_nli_pairs"]
        )
    ) * 100

    df.to_csv(
        RESULTS_DIR
        / "training_routing_search.csv",
        index=False
    )

    pd.DataFrame(auc_rows).to_csv(
        RESULTS_DIR
        / "training_error_detection.csv",
        index=False
    )

    # Predefined primary comparison:
    # verify 30% of claims.

    primary_budget = 0.30

    primary = df[
        df["target_budget"] == primary_budget
    ]

    best_combined = (
        primary[
            primary["strategy"] == "combined"
        ]
        .sort_values(
            "macro_f1",
            ascending=False
        )
        .iloc[0]
    )

    settings = {
        "evidence_thresholds": best_thresholds,
        "primary_budget": primary_budget,
        "combined_alpha": float(
            best_combined["alpha"]
        ),
        "uncertainty_method": (
            "distance_from_evidence_threshold"
        ),
        "selection_method": (
            "offline_top_budget"
        ),
        "training_claims": len(records),
    }

    with open(
        RESULTS_DIR / "tuned_settings.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            settings,
            file,
            indent=2
        )

    print("\nINITIAL HYBRID BASELINE")
    print(baseline)

    print("\nALWAYS VERIFY BASELINE")
    print(always)

    print("\nERROR DETECTION AUROC")

    print(
        pd.DataFrame(auc_rows)
        .round(4)
        .to_string(index=False)
    )

    print("\nPRIMARY 30% BUDGET COMPARISON")

    print(
        primary.round(4)
        .to_string(index=False)
    )

    print("\nSELECTED SETTINGS")

    print(
        json.dumps(settings, indent=2)
    )

    print("\nTraining optimization completed.")


if __name__ == "__main__":
    main()
