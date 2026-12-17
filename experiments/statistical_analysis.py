
import numpy as np
import pandas as pd

from scipy.stats import binomtest

from sklearn.metrics import f1_score

from src.config import (
    RESULTS_DIR,
    RANDOM_SEED,
    LABELS,
)


N_BOOTSTRAP = 2000


def macro_f1(gold, predicted):

    return f1_score(
        gold,
        predicted,
        labels=LABELS,
        average="macro",
        zero_division=0
    )


def confidence_interval(values):

    lower, upper = np.percentile(
        values,
        [2.5, 97.5]
    )

    return float(lower), float(upper)


def bootstrap_classification(df):

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    rows = []

    for method, group in df.groupby(
        "method"
    ):

        gold = group[
            "gold_label"
        ].to_numpy()

        predicted = group[
            "predicted_label"
        ].to_numpy()

        n = len(group)

        accuracy_samples = []
        f1_samples = []

        for _ in range(N_BOOTSTRAP):

            indices = rng.integers(
                0, n, size=n
            )

            y = gold[indices]
            p = predicted[indices]

            accuracy_samples.append(
                np.mean(y == p)
            )

            f1_samples.append(
                macro_f1(y, p)
            )

        acc_low, acc_high = (
            confidence_interval(
                accuracy_samples
            )
        )

        f1_low, f1_high = (
            confidence_interval(
                f1_samples
            )
        )

        rows.append({
            "method": method,
            "accuracy": np.mean(
                gold == predicted
            ),
            "accuracy_ci_lower": acc_low,
            "accuracy_ci_upper": acc_high,
            "macro_f1": macro_f1(
                gold, predicted
            ),
            "f1_ci_lower": f1_low,
            "f1_ci_upper": f1_high,
        })

    return pd.DataFrame(rows)


def paired_comparison(df, method_a, method_b):

    first = df[
        df["method"] == method_a
    ].set_index("claim_id")

    second = df[
        df["method"] == method_b
    ].set_index("claim_id")

    second = second.reindex(
        first.index
    )

    assert len(first) == len(second)

    assert first["gold_label"].equals(
        second["gold_label"]
    )

    gold = first[
        "gold_label"
    ].to_numpy()

    pred_a = first[
        "predicted_label"
    ].to_numpy()

    pred_b = second[
        "predicted_label"
    ].to_numpy()

    correct_a = pred_a == gold
    correct_b = pred_b == gold

    a_only = int(np.sum(
        correct_a & ~correct_b
    ))

    b_only = int(np.sum(
        ~correct_a & correct_b
    ))

    discordant = a_only + b_only

    p_value = (
        binomtest(
            a_only,
            discordant,
            p=0.5
        ).pvalue
        if discordant > 0
        else 1.0
    )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    differences = []

    for _ in range(N_BOOTSTRAP):

        indices = rng.integers(
            0,
            len(gold),
            size=len(gold)
        )

        difference = (
            macro_f1(
                gold[indices],
                pred_a[indices]
            )
            -
            macro_f1(
                gold[indices],
                pred_b[indices]
            )
        )

        differences.append(
            difference
        )

    lower, upper = (
        confidence_interval(
            differences
        )
    )

    return {
        "method_a": method_a,
        "method_b": method_b,
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "accuracy_difference": (
            np.mean(correct_a)
            - np.mean(correct_b)
        ),
        "macro_f1_difference": (
            macro_f1(gold, pred_a)
            - macro_f1(gold, pred_b)
        ),
        "f1_difference_ci_lower": lower,
        "f1_difference_ci_upper": upper,
        "mcnemar_p_value": p_value,
    }


def retrieval_analysis():

    df = pd.read_csv(
        RESULTS_DIR
        / "retrieval_details_dev.csv"
    )

    pivot = df.pivot(
        index="claim_id",
        columns="method",
        values="recall_at_5"
    ).dropna()

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    rows = []

    for baseline in ["BM25", "Dense"]:

        differences = (
            pivot["Hybrid"]
            - pivot[baseline]
        ).to_numpy()

        samples = []

        for _ in range(N_BOOTSTRAP):

            indices = rng.integers(
                0,
                len(differences),
                size=len(differences)
            )

            samples.append(
                differences[indices].mean()
            )

        lower, upper = (
            confidence_interval(samples)
        )

        rows.append({
            "method_a": "Hybrid",
            "method_b": baseline,
            "evidence_claims": len(pivot),
            "recall_difference": (
                differences.mean()
            ),
            "ci_lower": lower,
            "ci_upper": upper,
        })

    return pd.DataFrame(rows)


def holm_adjust(p_values):

    p_values = np.asarray(
        p_values, dtype=float
    )

    order = np.argsort(p_values)

    adjusted = np.empty(
        len(p_values)
    )

    running_max = 0.0

    for rank, index in enumerate(order):

        value = (
            len(p_values) - rank
        ) * p_values[index]

        running_max = max(
            running_max, value
        )

        adjusted[index] = min(
            1.0, running_max
        )

    return adjusted


def main():

    df = pd.read_csv(
        RESULTS_DIR
        / "final_claim_predictions.csv"
    )

    assert not df.duplicated(
        ["claim_id", "method"]
    ).any()

    assert (
        df.groupby("method")
        .size()
        .eq(300)
        .all()
    )

    intervals = (
        bootstrap_classification(df)
    )

    comparisons = [
        ("combined", "hybrid"),
        ("combined", "confidence"),
        ("combined", "disagreement"),
        ("combined", "always_verify"),
        ("always_verify", "hybrid"),
    ]

    paired = pd.DataFrame([
        paired_comparison(
            df, first, second
        )
        for first, second in comparisons
    ])

    paired["holm_adjusted_p"] = (
        holm_adjust(
            paired["mcnemar_p_value"]
        )
    )

    retrieval = retrieval_analysis()

    intervals.to_csv(
        RESULTS_DIR
        / "statistical_confidence_intervals.csv",
        index=False
    )

    paired.to_csv(
        RESULTS_DIR
        / "statistical_paired_comparisons.csv",
        index=False
    )

    retrieval.to_csv(
        RESULTS_DIR
        / "statistical_retrieval_comparisons.csv",
        index=False
    )

    print("\nCLASSIFICATION CONFIDENCE INTERVALS")

    print(
        intervals.round(4)
        .to_string(index=False)
    )

    print("\nPAIRED CLASSIFICATION COMPARISONS")

    print(
        paired.round(4)
        .to_string(index=False)
    )

    print("\nPAIRED RETRIEVAL COMPARISONS")

    print(
        retrieval.round(4)
        .to_string(index=False)
    )

    print("\nStatistical analysis completed.")


if __name__ == "__main__":
    main()
