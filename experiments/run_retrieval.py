
import argparse
import json
import time

import pandas as pd

from tqdm import tqdm

from src.config import (
    RESULTS_DIR,
    TOP_K,
    CANDIDATE_K,
    RANDOM_SEED,
)

from src.data_loader import (
    load_corpus,
    load_claims,
    get_gold_documents,
    get_gold_label,
)

from src.retrieval.bm25_retriever import (
    BM25Retriever,
)

from src.retrieval.dense_retriever import (
    DenseRetriever,
)

from src.retrieval.hybrid_retriever import (
    HybridRetriever,
)

from src.verification.disagreement import (
    retrieval_disagreement,
)

from src.evaluation.metrics import (
    recall_at_k,
    precision_at_k,
    reciprocal_rank,
    hit_at_k,
)


def run_experiment(split, limit=None):

    corpus = load_corpus()
    claims = load_claims(split)

    if limit:
        claims = claims[:limit]

    print(f"Documents: {len(corpus)}")
    print(f"Claims: {len(claims)}")

    bm25 = BM25Retriever(corpus)
    dense = DenseRetriever(corpus)

    rows = []
    prediction_records = []

    for claim in tqdm(
        claims,
        desc="Evaluating retrieval"
    ):
        query = claim["claim"]

        start = time.perf_counter()

        bm25_results = bm25.retrieve(
            query, CANDIDATE_K
        )

        bm25_time = time.perf_counter() - start

        start = time.perf_counter()

        dense_results = dense.retrieve(
            query, CANDIDATE_K
        )

        dense_time = time.perf_counter() - start

        start = time.perf_counter()

        hybrid_results = HybridRetriever.fuse(
            bm25_results,
            dense_results,
            TOP_K
        )

        hybrid_time = (
            bm25_time
            + dense_time
            + time.perf_counter()
            - start
        )

        disagreement = retrieval_disagreement(
            bm25_results[:TOP_K],
            dense_results[:TOP_K]
        )

        gold_ids = get_gold_documents(claim)

        methods = {
            "BM25": (
                bm25_results[:TOP_K],
                bm25_time
            ),
            "Dense": (
                dense_results[:TOP_K],
                dense_time
            ),
            "Hybrid": (
                hybrid_results,
                hybrid_time
            ),
        }

        for method, (results, latency) in (
            methods.items()
        ):
            rows.append({
                "claim_id": claim["id"],
                "method": method,
                "gold_label": get_gold_label(claim),
                "recall_at_5": recall_at_k(
                    results, gold_ids, TOP_K
                ),
                "precision_at_5": precision_at_k(
                    results, gold_ids, TOP_K
                ),
                "mrr_at_5": reciprocal_rank(
                    results, gold_ids
                ),
                "hit_at_5": hit_at_k(
                    results, gold_ids, TOP_K
                ),
                "latency_ms": latency * 1000,
                "disagreement": disagreement,
            })

        prediction_records.append({
            "claim_id": claim["id"],
            "claim": query,
            "gold_label": get_gold_label(claim),
            "gold_documents": sorted(gold_ids),
            "bm25": bm25_results,
            "dense": dense_results,
            "hybrid": hybrid_results,
            "disagreement": disagreement,
        })

    df = pd.DataFrame(rows)

    summary = df.groupby("method")[
        [
            "recall_at_5",
            "precision_at_5",
            "mrr_at_5",
            "hit_at_5",
            "latency_ms",
        ]
    ].mean()

    suffix = (
        f"{split}_pilot_{limit}"
        if limit
        else split
    )

    df.to_csv(
        RESULTS_DIR
        / f"retrieval_details_{suffix}.csv",
        index=False
    )

    summary.to_csv(
        RESULTS_DIR
        / f"retrieval_summary_{suffix}.csv"
    )

    with open(
        RESULTS_DIR
        / f"retrieval_predictions_{suffix}.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            prediction_records,
            file,
            indent=2
        )

    print("\nRETRIEVAL RESULTS")
    print("=" * 60)
    print(summary.round(4).to_string())

    print("\nResults saved successfully.")
    print(f"Results directory: {RESULTS_DIR}")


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

    args = parser.parse_args()

    run_experiment(
        args.split,
        args.limit
    )
