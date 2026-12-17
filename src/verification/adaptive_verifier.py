
import time

from src.config import (
    ROUTING_ALPHA,
    ROUTING_THRESHOLD,
)

from src.verification.disagreement import (
    combined_routing_score,
    classifier_uncertainty,
)


class AdaptiveVerifier:

    def __init__(self, classifier):
        self.classifier = classifier

    @staticmethod
    def sentence_windows(sentences):

        windows = []

        for index, sentence in enumerate(
            sentences
        ):

            windows.append({
                "text": sentence,
                "sentence_ids": [index],
            })

            if index + 1 < len(sentences):

                windows.append({
                    "text": (
                        sentence + " "
                        + sentences[index + 1]
                    ),
                    "sentence_ids": [
                        index,
                        index + 1,
                    ],
                })

        return windows

    def deep_verify(
        self,
        claim,
        retrieved_documents,
        corpus
    ):

        start = time.perf_counter()

        before = (
            self.classifier.inference_count
        )

        pairs = []
        metadata = []

        for item in retrieved_documents:

            doc_id = item["doc_id"]

            document = corpus[doc_id]

            windows = self.sentence_windows(
                document["abstract"]
            )

            for window in windows:

                pairs.append((
                    window["text"],
                    claim
                ))

                metadata.append({
                    "doc_id": doc_id,
                    "text": window["text"],
                    "sentence_ids": (
                        window["sentence_ids"]
                    ),
                })

        probabilities = (
            self.classifier.predict_pairs(
                pairs
            )
        )

        evidence_predictions = [
            {
                **meta,
                "probabilities": scores,
            }
            for meta, scores in zip(
                metadata,
                probabilities
            )
        ]

        result = self.classifier.aggregate(
            evidence_predictions
        )

        result["latency_ms"] = (
            time.perf_counter() - start
        ) * 1000

        result["pair_count"] = len(pairs)

        result["computed_pairs"] = (
            self.classifier.inference_count
            - before
        )

        return result

    @staticmethod
    def routing_score(
        initial,
        disagreement,
        strategy,
        alpha=ROUTING_ALPHA
    ):

        uncertainty = classifier_uncertainty(
            initial["confidence"]
        )

        if strategy == "confidence":
            return uncertainty

        if strategy == "disagreement":
            return disagreement

        if strategy == "combined":

            return combined_routing_score(
                initial["confidence"],
                disagreement,
                alpha
            )

        raise ValueError(
            f"Unknown strategy: {strategy}"
        )

    def verify(
        self,
        claim,
        retrieved_documents,
        corpus,
        initial,
        disagreement,
        strategy="combined",
        threshold=ROUTING_THRESHOLD,
        alpha=ROUTING_ALPHA
    ):

        score = self.routing_score(
            initial,
            disagreement,
            strategy,
            alpha
        )

        should_verify = score >= threshold

        if should_verify:

            final = self.deep_verify(
                claim,
                retrieved_documents,
                corpus
            )

        else:

            final = initial.copy()

        return {
            "label": final["label"],
            "confidence": final["confidence"],
            "evidence": final["evidence"],
            "routing_score": score,
            "verified": should_verify,
            "initial_label": initial["label"],
            "initial_confidence": (
                initial["confidence"]
            ),
            "extra_pairs": (
                final["pair_count"]
                if should_verify
                else 0
            ),
        }
