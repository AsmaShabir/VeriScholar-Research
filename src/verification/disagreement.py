
def jaccard_similarity(first, second):
    first_ids = {
        item["doc_id"]
        for item in first
    }

    second_ids = {
        item["doc_id"]
        for item in second
    }

    intersection = first_ids & second_ids
    union = first_ids | second_ids

    if not union:
        return 1.0

    return len(intersection) / len(union)


def retrieval_disagreement(first, second):
    similarity = jaccard_similarity(
        first, second
    )

    return 1.0 - similarity


def classifier_uncertainty(confidence):
    if not 0 <= confidence <= 1:
        raise ValueError(
            "Confidence must be between 0 and 1"
        )

    return 1.0 - confidence


def combined_routing_score(
    confidence,
    disagreement,
    alpha=0.5
):
    if not 0 <= alpha <= 1:
        raise ValueError("Invalid alpha")

    if not 0 <= disagreement <= 1:
        raise ValueError("Invalid disagreement")

    uncertainty = classifier_uncertainty(
        confidence
    )

    return (
        alpha * uncertainty
        + (1 - alpha) * disagreement
    )
