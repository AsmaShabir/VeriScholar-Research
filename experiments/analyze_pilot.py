
import json

import pandas as pd

from sklearn.metrics import confusion_matrix

from src.config import RESULTS_DIR, LABELS

from src.evaluation.metrics import (
    classification_metrics,
)


def load_predictions():

    path = (
        RESULTS_DIR
        / "classification_raw_train_pilot_20.jsonl"
    )

    with open(path, encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def predict_with_threshold(result, threshold):

    support = result["support_score"]
    refute = result["refute_score"]

    if max(support, refute) < threshold:
        return "NO_INFORMATION"

    if support >= refute:
        return "SUPPORTS"

    return "REFUTES"


def main():

    records = load_predictions()

    gold = [
        item["gold_label"]
        for item in records
    ]

    print("\nGOLD LABEL DISTRIBUTION")

    print(
        pd.Series(gold).value_counts()
    )

    methods = [
        "bm25",
        "dense",
        "hybrid",
        "always_verify",
    ]

    rows = []

    for method in methods:

        print("\n" + "=" * 60)
        print("METHOD:", method)

        predicted = [
            item["predictions"][method]["label"]
            for item in records
        ]

        print("\nPrediction distribution:")

        print(
            pd.Series(predicted).value_counts()
        )

        matrix = confusion_matrix(
            gold,
            predicted,
            labels=LABELS
        )

        print("\nConfusion matrix:")

        print(pd.DataFrame(
            matrix,
            index=LABELS,
            columns=LABELS
        ))

        for threshold in [
            0.50, 0.60, 0.70,
            0.80, 0.85, 0.90,
            0.95, 0.98, 0.99
        ]:

            predictions = [
                predict_with_threshold(
                    item["predictions"][method],
                    threshold
                )
                for item in records
            ]

            metrics = classification_metrics(
                gold,
                predictions
            )

            rows.append({
                "method": method,
                "threshold": threshold,
                **metrics
            })

    df = pd.DataFrame(rows)

    print("\nTHRESHOLD COMPARISON")

    print(
        df.round(4).to_string(index=False)
    )

    print("\nBEST PILOT THRESHOLDS")

    best = (
        df.sort_values(
            "macro_f1",
            ascending=False
        )
        .groupby("method")
        .head(1)
    )

    print(
        best.round(4).to_string(index=False)
    )

    df.to_csv(
        RESULTS_DIR
        / "pilot_threshold_analysis.csv",
        index=False
    )


if __name__ == "__main__":
    main()
