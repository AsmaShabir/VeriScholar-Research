
import json
import platform
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

from src.config import ROOT_DIR, RESULTS_DIR
from src.data_loader import load_corpus, load_claims


def check(condition, message):

    if not condition:
        raise AssertionError(message)

    print(f"[PASS] {message}")


def main():

    print("\nVERISCHOLAR RESEARCH AUDIT")
    print("=" * 60)

    # 1. Dataset integrity

    corpus = load_corpus()
    train = load_claims("train")
    dev = load_claims("dev")

    check(
        len(corpus) == 5183,
        "Corpus contains 5,183 documents"
    )

    check(
        len(train) == 809,
        "Development split contains 809 claims"
    )

    check(
        len(dev) == 300,
        "Held-out split contains 300 claims"
    )

    train_ids = {item["id"] for item in train}
    dev_ids = {item["id"] for item in dev}

    check(
        not train_ids.intersection(dev_ids),
        "No overlapping development and held-out claim IDs"
    )

    # 2. Frozen experimental settings

    with open(
        RESULTS_DIR / "frozen_settings.json",
        encoding="utf-8"
    ) as file:
        settings = json.load(file)

    check(
        settings["primary_budget"] == 0.30,
        "Primary verification budget is 30%"
    )

    check(
        settings["combined_alpha"] == 0.75,
        "Combined alpha is 0.75"
    )

    check(
        settings["evidence_thresholds"] == {
            "bm25": 0.5,
            "dense": 0.5,
            "hybrid": 0.5,
            "always_verify": 0.8
        },
        "Frozen evidence thresholds are correct"
    )

    # 3. Saved predictions

    for split, expected, expected_ids in [
        ("train", 809, train_ids),
        ("dev", 300, dev_ids)
    ]:

        path = (
            RESULTS_DIR
            / f"classification_raw_{split}.jsonl"
        )

        with open(path, encoding="utf-8") as file:

            records = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

        ids = {
            item["claim_id"]
            for item in records
        }

        check(
            len(records) == expected
            and len(ids) == expected,
            f"{split}: complete unique predictions"
        )

        check(
            ids == expected_ids,
            f"{split}: prediction IDs match dataset"
        )

    # 4. Final experimental results

    results = pd.read_csv(
        RESULTS_DIR
        / "final_experiment_results.csv"
    ).set_index("method")

    check(
        len(results) == 9,
        "All nine experimental configurations exist"
    )

    check(
        np.isclose(
            results.loc[
                "combined", "macro_f1"
            ],
            0.34230819271802876
        ),
        "Combined Macro F1 matches reported result"
    )

    check(
        np.isclose(
            results.loc[
                "combined", "verification_rate"
            ],
            0.30
        ),
        "Combined routing verifies 30% of claims"
    )

    savings = (
        1
        - results.loc[
            "combined", "average_nli_pairs"
        ]
        / results.loc[
            "always_verify", "average_nli_pairs"
        ]
    ) * 100

    check(
        np.isclose(
            savings,
            results.loc[
                "combined",
                "nli_pair_savings_percent"
            ]
        ),
        "Computational savings calculation is correct"
    )

    # 5. Error analysis

    errors = pd.read_csv(
        RESULTS_DIR
        / "detailed_error_analysis.csv"
    )

    counts = errors["outcome"].value_counts()

    check(
        len(errors) == 300,
        "Error analysis contains 300 claims"
    )

    check(
        counts["corrected"] == 20
        and counts["harmed"] == 13,
        "Corrected and harmed counts match manuscript"
    )

    # 6. Manuscript files

    manuscript_dir = ROOT_DIR / "manuscript"

    sections = [
        "00_abstract.md",
        "01_introduction.md",
        "02_related_work.md",
        "03_methodology.md",
        "04_experimental_setup.md",
        "05_results.md",
        "06_discussion.md",
        "07_limitations.md",
        "08_conclusion.md",
        "09_references.md",
    ]

    for section in sections:

        path = manuscript_dir / section

        check(
            path.exists()
            and path.stat().st_size > 0,
            f"Manuscript: {section}"
        )

    # 7. Research figures

    figures = [
        "figure_1_retrieval_recall",
        "figure_2_classification_performance",
        "figure_3_budget_comparison",
        "figure_4_efficiency_tradeoff",
        "figure_5_error_detection",
        "figure_6_confidence_intervals",
        "confusion_matrix_hybrid",
        "confusion_matrix_always_verify",
        "confusion_matrix_combined",
    ]

    for name in figures:

        for extension in ["png", "pdf"]:

            path = (
                ROOT_DIR / "figures"
                / f"{name}.{extension}"
            )

            check(
                path.exists()
                and path.stat().st_size > 0,
                f"Figure: {name}.{extension}"
            )

    # 8. Software environment

    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "mps_available": (
            torch.backends.mps.is_available()
        ),
        "packages": {}
    }

    for package in [
        "torch",
        "transformers",
        "sentence-transformers",
        "scikit-learn",
        "numpy",
        "pandas",
        "scipy",
        "matplotlib",
        "rank-bm25",
    ]:

        environment["packages"][package] = (
            version(package)
        )

    with open(
        RESULTS_DIR / "environment.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            environment,
            file,
            indent=2
        )

    print("\nSOFTWARE ENVIRONMENT")

    print(
        json.dumps(
            environment,
            indent=2
        )
    )

    print("\nALL IMPLEMENTED AUDIT CHECKS PASSED")


if __name__ == "__main__":
    main()
