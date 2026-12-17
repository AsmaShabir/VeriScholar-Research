
import json

from src.config import ROOT_DIR, RESULTS_DIR

from src.data_loader import (
    load_corpus,
    load_claims,
)

from experiments.tune_routing import predict


CLAIM_IDS = [50, 70, 132, 597, 3, 49]


def main():

    corpus = load_corpus()

    claims = {
        item["id"]: item
        for item in load_claims("dev")
    }

    with open(
        RESULTS_DIR
        / "classification_raw_dev.jsonl",
        encoding="utf-8"
    ) as file:

        records = {
            item["claim_id"]: item
            for item in (
                json.loads(line)
                for line in file
                if line.strip()
            )
        }

    with open(
        RESULTS_DIR
        / "retrieval_predictions_dev.json",
        encoding="utf-8"
    ) as file:

        retrieval = {
            item["claim_id"]: item
            for item in json.load(file)
        }

    with open(
        RESULTS_DIR / "frozen_settings.json",
        encoding="utf-8"
    ) as file:

        settings = json.load(file)

    thresholds = settings["evidence_thresholds"]

    lines = [
        "# Manual Evidence Inspection",
        "",
        "Selected qualitative examples from SciFact.",
        ""
    ]

    for claim_id in CLAIM_IDS:

        record = records[claim_id]
        claim = claims[claim_id]

        lines.extend([
            "---",
            "",
            f"## Claim {claim_id}",
            "",
            record["claim"],
            "",
            f"Gold label: {record['gold_label']}",
            "",
            f"Disagreement: {record['disagreement']:.4f}",
            "",
            "### Annotated Gold Evidence",
            ""
        ])

        evidence = claim.get("evidence", {})

        if not evidence:

            lines.append(
                "No annotated supporting or refuting evidence."
            )

        for doc_id, annotations in evidence.items():

            document = corpus[int(doc_id)]

            lines.extend([
                "",
                f"Document ID: {doc_id}",
                f"Title: {document['title']}",
                ""
            ])

            for annotation in annotations:

                lines.append(
                    f"Label: {annotation['label']}"
                )

                for index in annotation["sentences"]:

                    lines.append(
                        f"- Sentence {index}: "
                        f"{document['abstract'][index]}"
                    )

        lines.extend([
            "",
            "### Retrieved Hybrid Documents",
            ""
        ])

        for item in retrieval[claim_id]["hybrid"]:

            doc_id = item["doc_id"]
            document = corpus[doc_id]

            lines.append(
                f"- {doc_id}: {document['title']}"
            )

        for method in ["hybrid", "always_verify"]:

            result = record["predictions"][method]

            threshold = thresholds[method]

            lines.extend([
                "",
                f"### {method}",
                "",
                f"Frozen-threshold prediction: "
                f"{predict(result, threshold)}",
                "",
                f"Support score: "
                f"{result['support_score']:.4f}",
                "",
                f"Refutation score: "
                f"{result['refute_score']:.4f}",
                "",
                "Stored evidence from original inference:",
                ""
            ])

            selected_evidence = result.get("evidence")

            if selected_evidence:

                lines.append(
                    f"Document: "
                    f"{selected_evidence['doc_id']}"
                )

                lines.append("")

                lines.append(
                    selected_evidence["text"]
                )

            else:

                lines.append(
                    "No evidence stored at original threshold."
                )

        lines.extend([
            "",
            "### Manual Interpretation",
            "",
            "Pending human inspection.",
            ""
        ])

    output_path = (
        ROOT_DIR
        / "notes"
        / "manual_evidence_inspection.md"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("Evidence inspection report created:")
    print(output_path)


if __name__ == "__main__":
    main()
