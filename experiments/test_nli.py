
from src.verification.classifier import (
    NLIClassifier,
)


def main():

    classifier = NLIClassifier()

    claim = (
        "Treatment X reduces blood pressure."
    )

    examples = [
        (
            "Treatment X significantly reduced "
            "blood pressure in participants.",
            claim
        ),
        (
            "Treatment X increased blood pressure "
            "in all participants.",
            claim
        ),
        (
            "Treatment X was studied for its "
            "effects on sleep quality.",
            claim
        ),
    ]

    predictions = classifier.predict_pairs(
        examples
    )

    for (premise, hypothesis), scores in zip(
        examples, predictions
    ):

        label = max(
            scores,
            key=scores.get
        )

        print("\n" + "=" * 50)

        print("Evidence:", premise)
        print("Claim:", hypothesis)
        print("Prediction:", label)

        print(
            "Confidence:",
            round(scores[label], 4)
        )

        print("All scores:", scores)

    print("\nNLI test completed.")


if __name__ == "__main__":
    main()
