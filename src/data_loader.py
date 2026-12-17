
import json
from collections import Counter

from src.config import (
    CORPUS_PATH,
    TRAIN_PATH,
    DEV_PATH,
    TEST_PATH,
)


def read_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def load_corpus():
    documents = read_jsonl(CORPUS_PATH)

    return {
        int(doc["doc_id"]): {
            "title": doc["title"],
            "abstract": doc["abstract"],
            "text": (
                doc["title"] + " "
                + " ".join(doc["abstract"])
            ),
        }
        for doc in documents
    }


def load_claims(split="train"):
    paths = {
        "train": TRAIN_PATH,
        "dev": DEV_PATH,
        "test": TEST_PATH,
    }

    if split not in paths:
        raise ValueError(f"Invalid split: {split}")

    return read_jsonl(paths[split])


def get_gold_documents(claim):
    if "evidence" not in claim:
        raise ValueError("Gold evidence unavailable")

    return {
        int(doc_id)
        for doc_id, evidence
        in claim["evidence"].items()
        if evidence
    }


def get_gold_label(claim):
    if "evidence" not in claim:
        raise ValueError("Gold label unavailable")

    labels = {
        item["label"]
        for evidence in claim["evidence"].values()
        for item in evidence
    }

    if not labels:
        return "NO_INFORMATION"

    if labels == {"SUPPORT"}:
        return "SUPPORTS"

    if labels == {"CONTRADICT"}:
        return "REFUTES"

    return "MIXED"


def explore_dataset():
    corpus = load_corpus()

    print("=" * 50)
    print("SCIFACT DATASET EXPLORATION")
    print("=" * 50)

    print(f"Total documents: {len(corpus)}")

    for split in ["train", "dev", "test"]:
        claims = load_claims(split)

        print(f"\n{split.upper()} SPLIT")
        print(f"Total claims: {len(claims)}")

        if split != "test":
            distribution = Counter(
                get_gold_label(claim)
                for claim in claims
            )

            print("Label distribution:")

            for label, count in distribution.items():
                print(f"  {label}: {count}")

    print("\nSample training claim:")
    sample = load_claims("train")[0]

    print("ID:", sample["id"])
    print("Claim:", sample["claim"])
    print("Gold label:", get_gold_label(sample))
    print("Gold documents:", get_gold_documents(sample))


if __name__ == "__main__":
    explore_dataset()
