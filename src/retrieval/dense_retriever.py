
import hashlib
import json

import numpy as np
import torch

from sentence_transformers import SentenceTransformer

from src.config import (
    EMBEDDING_MODEL,
    CACHE_DIR,
    BATCH_SIZE,
)


class DenseRetriever:

    def __init__(self, corpus):
        self.doc_ids = list(corpus.keys())

        self.device = (
            "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )

        print(f"Dense retrieval device: {self.device}")

        self.model = SentenceTransformer(
            EMBEDDING_MODEL,
            device=self.device
        )

        texts = [
            corpus[doc_id]["text"]
            for doc_id in self.doc_ids
        ]

        fingerprint = hashlib.sha256(
            json.dumps(
                [EMBEDDING_MODEL, self.doc_ids, texts],
                ensure_ascii=False
            ).encode("utf-8")
        ).hexdigest()[:16]

        cache_path = (
            CACHE_DIR
            / f"corpus_embeddings_{fingerprint}.npy"
        )

        if cache_path.exists():
            print("Loading cached embeddings...")

            self.embeddings = np.load(
                cache_path,
                allow_pickle=False
            )

        else:
            print("Generating corpus embeddings...")

            self.embeddings = self.model.encode(
                texts,
                batch_size=BATCH_SIZE,
                show_progress_bar=True,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )

            np.save(cache_path, self.embeddings)

            print("Embeddings saved successfully.")

    def retrieve(self, query, top_k=5):
        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        scores = self.embeddings @ query_embedding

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
