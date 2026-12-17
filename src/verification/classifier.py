
import time

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

from src.config import (
    NLI_MODEL,
    NLI_BATCH_SIZE,
    NLI_MAX_LENGTH,
    EVIDENCE_THRESHOLD,
)


class NLIClassifier:

    def __init__(self, device=None):

        if device is None:
            device = (
                "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )

        self.device = device

        print(f"NLI device: {self.device}")
        print(f"Loading model: {NLI_MODEL}")

        self.tokenizer = (
            AutoTokenizer.from_pretrained(
                NLI_MODEL
            )
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(NLI_MODEL)
            .to(self.device)
        )

        self.model.eval()

        self.label_map = {}

        for index, label in (
            self.model.config.id2label.items()
        ):
            label = label.lower()

            if "entail" in label:
                mapped = "SUPPORTS"

            elif "contrad" in label:
                mapped = "REFUTES"

            elif "neutral" in label:
                mapped = "NO_INFORMATION"

            else:
                raise ValueError(
                    f"Unknown NLI label: {label}"
                )

            self.label_map[int(index)] = mapped

        expected = {
            "SUPPORTS",
            "REFUTES",
            "NO_INFORMATION",
        }

        if set(self.label_map.values()) != expected:
            raise ValueError(
                f"Unexpected label map: {self.label_map}"
            )

        print("NLI label map:", self.label_map)

        self.cache = {}
        self.inference_count = 0
        self.forward_count = 0

    def predict_pairs(self, pairs):

        missing = list(dict.fromkeys(
            pair
            for pair in pairs
            if pair not in self.cache
        ))

        for start in range(
            0, len(missing), NLI_BATCH_SIZE
        ):
            batch = missing[
                start:start + NLI_BATCH_SIZE
            ]

            premises = [
                pair[0] for pair in batch
            ]

            hypotheses = [
                pair[1] for pair in batch
            ]

            inputs = self.tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=NLI_MAX_LENGTH,
                return_tensors="pt",
            )

            inputs = {
                key: value.to(self.device)
                for key, value in inputs.items()
            }

            with torch.inference_mode():

                logits = self.model(
                    **inputs
                ).logits

                probabilities = torch.softmax(
                    logits,
                    dim=-1
                ).cpu().tolist()

            self.inference_count += len(batch)
            self.forward_count += 1

            for pair, scores in zip(
                batch, probabilities
            ):
                self.cache[pair] = {
                    self.label_map[index]: float(score)
                    for index, score in enumerate(scores)
                }

        return [
            self.cache[pair]
            for pair in pairs
        ]

    @staticmethod
    def aggregate(
        evidence_predictions,
        threshold=EVIDENCE_THRESHOLD
    ):

        if not evidence_predictions:
            return {
                "label": "NO_INFORMATION",
                "confidence": 0.0,
                "support_score": 0.0,
                "refute_score": 0.0,
                "evidence": None,
            }

        best_support = max(
            evidence_predictions,
            key=lambda item: (
                item["probabilities"]["SUPPORTS"]
            )
        )

        best_refute = max(
            evidence_predictions,
            key=lambda item: (
                item["probabilities"]["REFUTES"]
            )
        )

        support_score = best_support[
            "probabilities"
        ]["SUPPORTS"]

        refute_score = best_refute[
            "probabilities"
        ]["REFUTES"]

        strongest = max(
            support_score,
            refute_score
        )

        if strongest < threshold:

            label = "NO_INFORMATION"

            confidence = 1.0 - strongest

            evidence = None

        elif support_score >= refute_score:

            label = "SUPPORTS"

            confidence = support_score

            evidence = best_support

        else:

            label = "REFUTES"

            confidence = refute_score

            evidence = best_refute

        return {
            "label": label,
            "confidence": float(confidence),
            "support_score": float(support_score),
            "refute_score": float(refute_score),
            "evidence": evidence,
        }

    def classify_documents(
        self,
        claim,
        retrieved_documents,
        corpus
    ):

        start = time.perf_counter()

        before = self.inference_count

        pairs = []
        metadata = []

        for item in retrieved_documents:

            doc_id = item["doc_id"]

            document = corpus[doc_id]

            pairs.append(
                (document["text"], claim)
            )

            metadata.append({
                "doc_id": doc_id,
                "text": document["text"],
            })

        probabilities = self.predict_pairs(
            pairs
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

        result = self.aggregate(
            evidence_predictions
        )

        result["latency_ms"] = (
            time.perf_counter() - start
        ) * 1000

        result["pair_count"] = len(pairs)

        result["computed_pairs"] = (
            self.inference_count - before
        )

        result["document_predictions"] = (
            evidence_predictions
        )

        return result
