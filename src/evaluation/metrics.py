
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

from src.config import LABELS


def recall_at_k(results, gold_ids, k=5):

    if not gold_ids:
        return None

    retrieved_ids = {
        item["doc_id"]
        for item in results[:k]
    }

    return (
        len(retrieved_ids & gold_ids)
        / len(gold_ids)
    )


def precision_at_k(results, gold_ids, k=5):

    if not gold_ids:
        return None

    retrieved_ids = {
        item["doc_id"]
        for item in results[:k]
    }

    if not retrieved_ids:
        return 0.0

    return (
        len(retrieved_ids & gold_ids)
        / len(retrieved_ids)
    )


def reciprocal_rank(results, gold_ids):

    if not gold_ids:
        return None

    for rank, item in enumerate(
        results, start=1
    ):

        if item["doc_id"] in gold_ids:
            return 1.0 / rank

    return 0.0


def hit_at_k(results, gold_ids, k=5):

    if not gold_ids:
        return None

    retrieved_ids = {
        item["doc_id"]
        for item in results[:k]
    }

    return float(
        bool(retrieved_ids & gold_ids)
    )


def classification_metrics(
    gold_labels,
    predicted_labels
):

    return {
        "accuracy": float(
            accuracy_score(
                gold_labels,
                predicted_labels
            )
        ),

        "macro_precision": float(
            precision_score(
                gold_labels,
                predicted_labels,
                labels=LABELS,
                average="macro",
                zero_division=0
            )
        ),

        "macro_recall": float(
            recall_score(
                gold_labels,
                predicted_labels,
                labels=LABELS,
                average="macro",
                zero_division=0
            )
        ),

        "macro_f1": float(
            f1_score(
                gold_labels,
                predicted_labels,
                labels=LABELS,
                average="macro",
                zero_division=0
            )
        ),
    }


def detailed_classification_report(
    gold_labels,
    predicted_labels
):

    return classification_report(
        gold_labels,
        predicted_labels,
        labels=LABELS,
        output_dict=True,
        zero_division=0
    )
