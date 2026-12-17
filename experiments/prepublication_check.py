"""Reproduce primary results and run a post-hoc matched-threshold sensitivity check.

Run from the project root: python -m experiments.prepublication_check
No model inference, dataset downloads, or primary result files are modified.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LABELS = ["SUPPORTS", "REFUTES", "NO_INFORMATION"]
METHODS = ["bm25", "dense", "hybrid", "always_verify"]
THRESHOLDS = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
SEED = 42
BUDGET = 0.30
ALPHA = 0.75


def load(split, expected):
    with (RESULTS / f"classification_raw_{split}.jsonl").open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if len(records) != expected or len({r["claim_id"] for r in records}) != expected:
        raise ValueError(f"Incomplete or duplicate predictions in {split}")
    return sorted(records, key=lambda r: r["claim_id"])


def predictions(records, method, tau):
    labels = []
    for record in records:
        p = record["predictions"][method]
        support, refute = p["support_score"], p["refute_score"]
        if max(support, refute) < tau:
            labels.append("NO_INFORMATION")
        else:
            labels.append("SUPPORTS" if support >= refute else "REFUTES")
    return np.asarray(labels)


def metrics(gold, pred):
    return {
        "accuracy": accuracy_score(gold, pred),
        "macro_precision": precision_score(gold, pred, labels=LABELS, average="macro", zero_division=0),
        "macro_recall": recall_score(gold, pred, labels=LABELS, average="macro", zero_division=0),
        "macro_f1": f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0),
    }


def select(scores):
    selected = np.zeros(len(scores), dtype=bool)
    selected[np.argsort(-scores, kind="stable")[:round(BUDGET * len(scores))]] = True
    return selected


def main():
    train, dev = load("train", 809), load("dev", 300)
    assert not ({r["claim_id"] for r in train} & {r["claim_id"] for r in dev})
    print("[PASS] 809 development and 300 held-out predictions; no shared claim IDs")

    train_gold = np.asarray([r["gold_label"] for r in train])
    thresholds = {
        m: max(THRESHOLDS, key=lambda t: metrics(train_gold, predictions(train, m, t))["macro_f1"])
        for m in METHODS
    }
    assert thresholds == {"bm25": 0.5, "dense": 0.5, "hybrid": 0.5, "always_verify": 0.8}
    frozen = RESULTS / "frozen_settings.json"
    if frozen.exists():
        settings = json.loads(frozen.read_text(encoding="utf-8"))
        assert settings["evidence_thresholds"] == thresholds
        assert settings["combined_alpha"] == ALPHA and settings["primary_budget"] == BUDGET
    train_initial = predictions(train, "hybrid", 0.50)
    train_deep = predictions(train, "always_verify", 0.80)
    train_u = np.asarray([1 - abs(max(r["predictions"]["hybrid"]["support_score"],
                                    r["predictions"]["hybrid"]["refute_score"]) - 0.5) for r in train])
    train_d = np.asarray([r["disagreement"] for r in train])
    alpha_scores = {
        alpha: metrics(train_gold, np.where(select(alpha * train_u + (1 - alpha) * train_d),
                                            train_deep, train_initial))["macro_f1"]
        for alpha in [0.25, 0.50, 0.75]
    }
    assert max(alpha_scores, key=alpha_scores.get) == ALPHA
    print("[PASS] Development threshold and alpha selection reproduced")

    gold = np.asarray([r["gold_label"] for r in dev])
    initial = predictions(dev, "hybrid", thresholds["hybrid"])
    deep = predictions(dev, "always_verify", thresholds["always_verify"])
    first_pairs = np.asarray([r["predictions"]["hybrid"]["pair_count"] for r in dev])
    deep_pairs = np.asarray([r["predictions"]["always_verify"]["pair_count"] for r in dev])
    u = np.asarray([1 - abs(max(r["predictions"]["hybrid"]["support_score"],
                                    r["predictions"]["hybrid"]["refute_score"]) - 0.5) for r in dev])
    d = np.asarray([r["disagreement"] for r in dev])
    assert np.all(first_pairs == 5)
    assert np.all(deep_pairs > 0)
    baseline_pairs = np.mean(first_pairs + deep_pairs)

    def routed(selected):
        y = np.where(selected, deep, initial)
        pairs = np.mean(first_pairs + selected * deep_pairs)
        return {**metrics(gold, y), "verification_rate": float(np.mean(selected)),
                "average_nli_pairs": pairs,
                "corrected_claims": int(np.sum((initial != gold) & (y == gold))),
                "harmed_claims": int(np.sum((initial == gold) & (y != gold))),
                "nli_pair_savings_percent": 100 * (1 - pairs / baseline_pairs)}

    rows = {}
    labels_by_method = {}
    for m in METHODS[:3]:
        y = predictions(dev, m, thresholds[m])
        labels_by_method[m] = y
        pairs = np.mean([r["predictions"][m]["pair_count"] for r in dev])
        rows[m] = {**metrics(gold, y), "verification_rate": 0.0, "average_nli_pairs": pairs,
                   "nli_pair_savings_percent": 100 * (1 - pairs / baseline_pairs)}
    rows["always_verify"] = routed(np.ones(len(dev), dtype=bool))
    labels_by_method["always_verify"] = deep
    scores = {"confidence": u, "disagreement": d, "combined": ALPHA * u + (1 - ALPHA) * d}
    for m, s in scores.items():
        selected = select(s)
        rows[m] = routed(selected)
        labels_by_method[m] = np.where(selected, deep, initial)

    rng = np.random.default_rng(SEED)
    random_rows = [routed(select(rng.random(len(dev)))) for _ in range(100)]
    rows["random_routing"] = pd.DataFrame(random_rows).mean().to_dict()
    majority = pd.Series(train_gold).value_counts().idxmax()
    y = np.full(len(dev), majority)
    labels_by_method["majority_class"] = y
    rows["majority_class"] = {**metrics(gold, y), "verification_rate": 0.0,
                              "average_nli_pairs": 0.0, "nli_pair_savings_percent": 100.0}
    reference = pd.read_csv(RESULTS / "final_experiment_results.csv").set_index("method")
    for method, row in rows.items():
        for key, value in row.items():
            if not np.isclose(reference.loc[method, key], value, rtol=1e-8, atol=1e-10):
                raise AssertionError(f"Mismatch {method}/{key}: {value} vs {reference.loc[method, key]}")
    print("[PASS] All nine primary configurations match stored metrics and pair counts")
    prediction_csv = pd.read_csv(RESULTS / "final_claim_predictions.csv")
    for m, y in labels_by_method.items():
        old = prediction_csv[prediction_csv["method"] == m].sort_values("claim_id")
        assert old["claim_id"].tolist() == [r["claim_id"] for r in dev]
        assert np.array_equal(old["predicted_label"].to_numpy(), y), m
        assert np.array_equal(old["gold_label"].to_numpy(), gold), m
    auc_csv = pd.read_csv(RESULTS / "final_error_detection.csv").set_index("strategy")
    for m, s in scores.items():
        assert np.isclose(roc_auc_score(initial != gold, s), auc_csv.loc[m, "error_detection_auc"])
    print("[PASS] Claim-level predictions and error detection AUROCs match")

    # Post-hoc diagnostic, not additional hyperparameter selection.
    # At each fixed threshold compare the two evidence granularities.
    ablation = []
    for split, records in [("development", train), ("held_out", dev)]:
        actual = np.asarray([r["gold_label"] for r in records])
        for m in ["hybrid", "always_verify"]:
            for tau in [0.50, 0.80]:
                ablation.append({"split": split, "evidence": m, "threshold": tau,
                                 **metrics(actual, predictions(records, m, tau))})
    df = pd.DataFrame(ablation)
    df.to_csv(RESULTS / "posthoc_threshold_ablation.csv", index=False)

    perclass = []
    for m in ["hybrid", "always_verify", "combined"]:
        scores = f1_score(gold, labels_by_method[m], labels=LABELS, average=None, zero_division=0)
        perclass.append({"method": m, **dict(zip(LABELS, scores))})
    pd.DataFrame(perclass).to_csv(RESULTS / "posthoc_per_class_f1.csv", index=False)

    cost = pd.DataFrame([
        {"configuration": "initial_hybrid", "average_nli_pairs": first_pairs.mean()},
        {"configuration": "direct_sentence_verification", "average_nli_pairs": deep_pairs.mean()},
        {"configuration": "always_two_stage", "average_nli_pairs": baseline_pairs},
        {"configuration": "combined_adaptive", "average_nli_pairs": rows["combined"]["average_nli_pairs"]},
    ])
    cost.to_csv(RESULTS / "posthoc_workload_sensitivity.csv", index=False)
    alternative = 100 * (1 - rows["combined"]["average_nli_pairs"] / deep_pairs.mean())
    print("\nMATCHED-THRESHOLD ANALYSIS (post-hoc, no inference)")
    print(df.round(4).to_string(index=False))
    print("\nWORKLOAD SENSITIVITY")
    print(cost.round(4).to_string(index=False))
    print(f"Combined savings vs two-stage always verify: {rows['combined']['nli_pair_savings_percent']:.2f}%")
    print(f"Combined savings vs direct sentence verification: {alternative:.2f}%")
    print("\nOriginal result files were not changed.")


if __name__ == "__main__":
    main()
