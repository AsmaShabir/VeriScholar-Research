
from collections import defaultdict

from src.config import CANDIDATE_K, RRF_K


class HybridRetriever:

    def __init__(
        self,
        bm25_retriever,
        dense_retriever
    ):
        self.bm25 = bm25_retriever
        self.dense = dense_retriever

    @staticmethod
    def fuse(
        bm25_results,
        dense_results,
        top_k=5
    ):
        scores = defaultdict(float)

        for results in [
            bm25_results,
            dense_results
        ]:
            for item in results:
                doc_id = item["doc_id"]
                rank = item["rank"]

                scores[doc_id] += (
                    1 / (RRF_K + rank)
                )

        ranked = sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0])
        )[:top_k]

        return [
            {
                "doc_id": doc_id,
                "score": score,
                "rank": rank,
            }
            for rank, (doc_id, score)
            in enumerate(ranked, start=1)
        ]

    def retrieve(self, query, top_k=5):
        candidate_k = max(CANDIDATE_K, top_k)

        bm25_results = self.bm25.retrieve(
            query, candidate_k
        )

        dense_results = self.dense.retrieve(
            query, candidate_k
        )

        return self.fuse(
            bm25_results,
            dense_results,
            top_k
        )
