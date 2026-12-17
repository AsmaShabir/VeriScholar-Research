
import pandas as pd

from src.config import RESULTS_DIR

from experiments.tune_routing import (
    load_records,
    predict,
    get_scores,
    select_at_budget,
)

from experiments.evaluate_final import (
    load_settings,
)


def main():

    records = sorted(
        load_records("dev"),
        key=lambda item: item["claim_id"]
    )

    settings = load_settings()

    thresholds = settings[
        "evidence_thresholds"
    ]

    scores = get_scores(
        records,
        "combined",
        thresholds["hybrid"],
        settings["combined_alpha"]
    )

    selected = select_at_budget(
        scores,
        settings["primary_budget"]
    )

    rows = []

    for record, score, verify in zip(
        records, scores, selected
    ):

        initial = record[
            "predictions"
        ]["hybrid"]

        deep = record[
            "predictions"
        ]["always_verify"]

        gold = record["gold_label"]

        initial_label = predict(
            initial,
            thresholds["hybrid"]
        )

        deep_label = predict(
            deep,
            thresholds["always_verify"]
        )

        final_label = (
            deep_label
            if verify
            else initial_label
        )

        initial_correct = (
            initial_label == gold
        )

        final_correct = (
            final_label == gold
        )

        if not initial_correct and final_correct:

            outcome = "corrected"

        elif initial_correct and not final_correct:

            outcome = "harmed"

        elif initial_correct and final_correct:

            outcome = "remained_correct"

        else:

            outcome = "remained_incorrect"

        rows.append({
            "claim_id": record["claim_id"],
            "claim": record["claim"],
            "gold_label": gold,
            "initial_label": initial_label,
            "deep_label": deep_label,
            "final_label": final_label,
            "selected_for_verification": bool(
                verify
            ),
            "disagreement": (
                record["disagreement"]
            ),
            "routing_score": float(score),
            "initial_support_score": (
                initial["support_score"]
            ),
            "initial_refute_score": (
                initial["refute_score"]
            ),
            "deep_support_score": (
                deep["support_score"]
            ),
            "deep_refute_score": (
                deep["refute_score"]
            ),
            "outcome": outcome,
        })

    df = pd.DataFrame(rows)

    df.to_csv(
        RESULTS_DIR
        / "detailed_error_analysis.csv",
        index=False
    )

    summary = df.groupby(
        "outcome"
    ).agg(
        claims=("claim_id", "count"),
        mean_disagreement=(
            "disagreement", "mean"
        ),
        mean_routing_score=(
            "routing_score", "mean"
        )
    )

    summary.to_csv(
        RESULTS_DIR
        / "error_analysis_summary.csv"
    )

    columns = [
        "claim_id",
        "claim",
        "gold_label",
        "initial_label",
        "final_label",
        "disagreement",
    ]

    for outcome in [
        "corrected",
        "harmed",
        "remained_incorrect"
    ]:

        subset = df[
            df["outcome"] == outcome
        ]

        subset.to_csv(
            RESULTS_DIR
            / f"errors_{outcome}.csv",
            index=False
        )

        print(f"\n{outcome.upper()}")

        print(
            subset[columns]
            .head(5)
            .to_string(index=False)
        )

    print("\nERROR ANALYSIS SUMMARY")

    print(
        summary.round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
