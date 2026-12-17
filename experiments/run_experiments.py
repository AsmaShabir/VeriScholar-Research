
import argparse
import json

import pandas as pd

from tqdm import tqdm

from src.config import (
    RESULTS_DIR,
    TOP_K,
    RANDOM_SEED,
)

from src.data_loader import load_corpus

from src.verification.classifier import (
    NLIClassifier,
)

from src.verification.adaptive_verifier import (
    AdaptiveVerifier,
)

from src.evaluation.metrics import (
    classification_metrics,
)


def compact_result(result):

    return {
        "label": result["label"],
        "confidence": result["confidence"],
        "support_score": result["support_score"],
        "refute_score": result["refute_score"],
        "evidence": result["evidence"],
        "pair_count": result["pair_count"],
        "computed_pairs": result["computed_pairs"],
        "latency_ms": result["latency_ms"],
    }


def run_experiments(
    split="train",
    limit=None,
    device=None
):

    path = (
        RESULTS_DIR
        / f"retrieval_predictions_{split}.json"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Missing retrieval predictions: {path}"
        )

    with open(
        path, "r", encoding="utf-8"
    ) as file:

        records = json.load(file)

    if limit:

        records = (
            pd.DataFrame(records)
            .sample(
                n=min(limit, len(records)),
                random_state=RANDOM_SEED
            )
            .to_dict("records")
        )

    corpus = load_corpus()

    classifier = NLIClassifier(
        device=device
    )

    verifier = AdaptiveVerifier(
        classifier
    )

    suffix = (
        f"{split}_pilot_{limit}"
        if limit
        else split
    )

    output_path = (
        RESULTS_DIR
        / f"classification_raw_{suffix}.jsonl"
    )

    completed = {}

    if output_path.exists():

        with open(
            output_path,
            "r",
            encoding="utf-8"
        ) as file:

            for line in file:

                try:
                    item = json.loads(line)

                    completed[
                        item["claim_id"]
                    ] = item

                except json.JSONDecodeError:
                    continue

    # Rewrite valid checkpoint records to remove
    # any incomplete lines left by an interruption.
    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        for item in completed.values():

            file.write(
                json.dumps(item) + "\n"
            )

    print(
        f"Already completed: {len(completed)}"
    )

    print(
        f"Claims selected: {len(records)}"
    )

    with open(
        output_path,
        "a",
        encoding="utf-8"
    ) as output:

        for record in tqdm(
            records,
            desc="Classifying claims"
        ):

            claim_id = record["claim_id"]

            if claim_id in completed:
                continue

            classifier.cache.clear()

            claim = record["claim"]

            predictions = {}

            for method in [
                "bm25",
                "dense",
                "hybrid"
            ]:

                initial = (
                    classifier.classify_documents(
                        claim,
                        record[method][:TOP_K],
                        corpus
                    )
                )

                predictions[method] = (
                    compact_result(initial)
                )

            deep = verifier.deep_verify(
                claim,
                record["hybrid"][:TOP_K],
                corpus
            )

            predictions["always_verify"] = (
                compact_result(deep)
            )

            result = {
                "claim_id": claim_id,
                "claim": claim,
                "gold_label": record["gold_label"],
                "gold_documents": (
                    record["gold_documents"]
                ),
                "disagreement": (
                    record["disagreement"]
                ),
                "predictions": predictions,
            }

            output.write(
                json.dumps(result) + "\n"
            )

            output.flush()

            completed[claim_id] = result

    rows = []

    for record in records:

        item = completed[
            record["claim_id"]
        ]

        for method, result in (
            item["predictions"].items()
        ):

            pair_count = result["pair_count"]

            if method == "always_verify":

                pair_count += item[
                    "predictions"
                ]["hybrid"]["pair_count"]

            rows.append({
                "claim_id": item["claim_id"],
                "method": method,
                "gold_label": item["gold_label"],
                "predicted_label": result["label"],
                "confidence": result["confidence"],
                "disagreement": item["disagreement"],
                "pair_count": pair_count,
            })

    df = pd.DataFrame(rows)

    summaries = []

    for method, group in df.groupby(
        "method"
    ):

        metrics = classification_metrics(
            group["gold_label"].tolist(),
            group["predicted_label"].tolist()
        )

        summaries.append({
            "method": method,
            **metrics,
            "average_nli_pairs": (
                group["pair_count"].mean()
            ),
        })

    summary = pd.DataFrame(summaries)

    df.to_csv(
        RESULTS_DIR
        / f"classification_details_{suffix}.csv",
        index=False
    )

    summary.to_csv(
        RESULTS_DIR
        / f"classification_summary_{suffix}.csv",
        index=False
    )

    print("\nCLASSIFICATION RESULTS")

    print("=" * 70)

    print(
        summary.round(4).to_string(
            index=False
        )
    )

    print(
        "\nRaw predictions saved:",
        output_path
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["train", "dev"],
        default="train"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "mps"],
        default=None
    )

    args = parser.parse_args()

    run_experiments(
        args.split,
        args.limit,
        args.device
    )
