
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    confusion_matrix,
)

from src.config import (
    RESULTS_DIR,
    LABELS,
    RANDOM_SEED,
)

from src.evaluation.metrics import (
    classification_metrics,
    detailed_classification_report,
)

from experiments.tune_routing import (
    load_records,
    predict,
    get_scores,
    select_at_budget,
    evaluate_routing,
)


def load_settings():

    path = (
        RESULTS_DIR / "frozen_settings.json"
    )

    with open(
        path,
        encoding="utf-8"
    ) as file:

        return json.load(file)


def evaluate_baseline(
    records,
    method,
    threshold
):

    gold = [
        item["gold_label"]
        for item in records
    ]

    predicted = [
        predict(
            item["predictions"][method],
            threshold
        )
        for item in records
    ]

    pairs = [
        item["predictions"][method]["pair_count"]
        for item in records
    ]

    return {
        **classification_metrics(
            gold,
            predicted
        ),
        "verification_rate": 0.0,
        "average_nli_pairs": float(
            np.mean(pairs)
        ),
        "corrected_claims": None,
        "harmed_claims": None,
    }


def get_final_predictions(
    records,
    selected,
    initial_threshold,
    deep_threshold
):

    predictions = []

    for record, verify in zip(
        records,
        selected
    ):

        method = (
            "always_verify"
            if verify
            else "hybrid"
        )

        threshold = (
            deep_threshold
            if verify
            else initial_threshold
        )

        predictions.append(
            predict(
                record["predictions"][method],
                threshold
            )
        )

    return predictions


def save_detailed_results(
    records,
    predictions_by_method
):

    gold = [
        record["gold_label"]
        for record in records
    ]

    rows = []
    reports = {}

    for method, predictions in (
        predictions_by_method.items()
    ):

        reports[method] = (
            detailed_classification_report(
                gold,
                predictions
            )
        )

        matrix = confusion_matrix(
            gold,
            predictions,
            labels=LABELS
        )

        pd.DataFrame(
            matrix,
            index=LABELS,
            columns=LABELS
        ).to_csv(
            RESULTS_DIR
            / f"confusion_matrix_{method}.csv"
        )

        for record, prediction in zip(
            records,
            predictions
        ):

            rows.append({
                "claim_id": record["claim_id"],
                "claim": record["claim"],
                "method": method,
                "gold_label": record["gold_label"],
                "predicted_label": prediction,
                "correct": int(
                    prediction
                    == record["gold_label"]
                ),
                "disagreement": (
                    record["disagreement"]
                ),
            })

    pd.DataFrame(rows).to_csv(
        RESULTS_DIR
        / "final_claim_predictions.csv",
        index=False
    )

    with open(
        RESULTS_DIR
        / "final_classification_reports.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            reports,
            file,
            indent=2
        )


def main():

    settings = load_settings()

    records = load_records("dev")

    records = sorted(
        records,
        key=lambda item: item["claim_id"]
    )

    if len(records) != 300:

        raise ValueError(
            f"Expected 300 held-out claims, "
            f"found {len(records)}"
        )

    if len({
        item["claim_id"]
        for item in records
    }) != len(records):

        raise ValueError(
            "Duplicate claim IDs detected"
        )

    thresholds = settings[
        "evidence_thresholds"
    ]

    initial_threshold = thresholds[
        "hybrid"
    ]

    deep_threshold = thresholds[
        "always_verify"
    ]

    primary_budget = settings[
        "primary_budget"
    ]

    alpha = settings[
        "combined_alpha"
    ]

    print("\nFROZEN EXPERIMENTAL SETTINGS")

    print(
        json.dumps(settings, indent=2)
    )

    rows = []
    predictions_by_method = {}

    gold = [
        item["gold_label"]
        for item in records
    ]

    # E1, E2 and E3:
    # Initial retrieval-based baselines.

    for experiment, method in [
        ("E1", "bm25"),
        ("E2", "dense"),
        ("E3", "hybrid")
    ]:

        metrics = evaluate_baseline(
            records,
            method,
            thresholds[method]
        )

        rows.append({
            "experiment": experiment,
            "method": method,
            **metrics,
        })

        predictions_by_method[method] = [
            predict(
                item["predictions"][method],
                thresholds[method]
            )
            for item in records
        ]

    # E4: Always perform deep verification.

    always_selected = np.ones(
        len(records),
        dtype=bool
    )

    always = evaluate_routing(
        records,
        always_selected,
        initial_threshold,
        deep_threshold
    )

    rows.append({
        "experiment": "E4",
        "method": "always_verify",
        **always,
    })

    predictions_by_method[
        "always_verify"
    ] = get_final_predictions(
        records,
        always_selected,
        initial_threshold,
        deep_threshold
    )

    # E5, E6 and E7:
    # Matched-budget adaptive strategies.

    strategies = [
        ("E5", "confidence", 1.0),
        ("E6", "disagreement", 0.0),
        ("E7", "combined", alpha),
    ]

    error_rows = []
    budget_rows = []

    initial_predictions = (
        predictions_by_method["hybrid"]
    )

    initial_errors = [
        int(predicted != actual)
        for predicted, actual in zip(
            initial_predictions,
            gold
        )
    ]

    for experiment, strategy, weight in (
        strategies
    ):

        scores = get_scores(
            records,
            strategy,
            initial_threshold,
            weight
        )

        selected = select_at_budget(
            scores,
            primary_budget
        )

        metrics = evaluate_routing(
            records,
            selected,
            initial_threshold,
            deep_threshold
        )

        rows.append({
            "experiment": experiment,
            "method": strategy,
            **metrics,
        })

        predictions_by_method[
            strategy
        ] = get_final_predictions(
            records,
            selected,
            initial_threshold,
            deep_threshold
        )

        auc = (
            float(
                roc_auc_score(
                    initial_errors,
                    scores
                )
            )
            if len(set(initial_errors)) == 2
            else None
        )

        error_rows.append({
            "strategy": strategy,
            "alpha": weight,
            "error_detection_auc": auc,
        })

        # Secondary budget comparisons.
        # No parameter selection on held-out data.

        for budget in [
            0.0, 0.1, 0.2, 0.3,
            0.4, 0.5, 0.75, 1.0
        ]:

            selected_budget = (
                select_at_budget(
                    scores,
                    budget
                )
            )

            budget_metrics = evaluate_routing(
                records,
                selected_budget,
                initial_threshold,
                deep_threshold
            )

            budget_rows.append({
                "strategy": strategy,
                "alpha": weight,
                "target_budget": budget,
                **budget_metrics,
            })

    # Additional control:
    # Random routing at the same budget.
    # Average results over 100 random selections.

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    random_results = []

    for _ in range(100):

        random_scores = rng.random(
            len(records)
        )

        selected = select_at_budget(
            random_scores,
            primary_budget
        )

        random_results.append(
            evaluate_routing(
                records,
                selected,
                initial_threshold,
                deep_threshold
            )
        )

    random_df = pd.DataFrame(
        random_results
    )

    random_summary = (
        random_df.mean().to_dict()
    )

    rows.append({
        "experiment": "Control",
        "method": "random_routing",
        **random_summary,
    })

    random_df.to_csv(
        RESULTS_DIR
        / "final_random_routing_runs.csv",
        index=False
    )

    # Majority-class control:
    # Select the majority label using training data.

    train_records = load_records("train")

    majority_label = pd.Series([
        item["gold_label"]
        for item in train_records
    ]).value_counts().idxmax()

    majority_predictions = [
        majority_label
    ] * len(records)

    majority_metrics = (
        classification_metrics(
            gold,
            majority_predictions
        )
    )

    rows.append({
        "experiment": "Control",
        "method": "majority_class",
        **majority_metrics,
        "verification_rate": 0.0,
        "average_nli_pairs": 0.0,
        "corrected_claims": None,
        "harmed_claims": None,
    })

    predictions_by_method[
        "majority_class"
    ] = majority_predictions

    # Calculate computational savings.

    summary = pd.DataFrame(rows)

    summary["nli_pair_savings_percent"] = (
        1 - (
            summary["average_nli_pairs"]
            / always["average_nli_pairs"]
        )
    ) * 100

    budget_df = pd.DataFrame(
        budget_rows
    )

    budget_df["nli_pair_savings_percent"] = (
        1 - (
            budget_df["average_nli_pairs"]
            / always["average_nli_pairs"]
        )
    ) * 100

    error_df = pd.DataFrame(
        error_rows
    )

    summary.to_csv(
        RESULTS_DIR
        / "final_experiment_results.csv",
        index=False
    )

    budget_df.to_csv(
        RESULTS_DIR
        / "final_budget_comparison.csv",
        index=False
    )

    error_df.to_csv(
        RESULTS_DIR
        / "final_error_detection.csv",
        index=False
    )

    save_detailed_results(
        records,
        predictions_by_method
    )

    print("\nFINAL HELD-OUT RESULTS")

    print("=" * 80)

    print(
        summary.round(4).to_string(
            index=False
        )
    )

    print("\nERROR DETECTION AUROC")

    print(
        error_df.round(4).to_string(
            index=False
        )
    )

    print("\nMAJORITY CLASS:", majority_label)

    print(
        "\nAll final evaluation results saved."
    )


if __name__ == "__main__":
    main()
