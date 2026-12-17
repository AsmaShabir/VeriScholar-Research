
import re
import numpy as np

from rank_bm25 import BM25Okapi


class BM25Retriever:

    def __init__(self, corpus):
        self.doc_ids = list(corpus.keys())

        tokenized_corpus = [
            self.tokenize(corpus[doc_id]["text"])
            for doc_id in self.doc_ids
        ]

        self.model = BM25Okapi(tokenized_corpus)

    @staticmethod
    def tokenize(text):
        return re.findall(
            r"\b\w+\b",
            text.lower()
        )

    def retrieve(self, query, top_k=5):
        tokens = self.tokenize(query)

        scores = self.model.get_scores(tokens)

        indices = np.argsort(
            -scores,
            kind="stable"
        )[:top_k]

        return [
            {
                "doc_id": self.doc_ids[index],
                "score": float(scores[index]),
                "rank": rank,
            }
            for rank, index in enumerate(
                indices, start=1
            )
        ]
