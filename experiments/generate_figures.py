
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    ROOT_DIR,
    RESULTS_DIR,
    LABELS,
)


FIGURES_DIR = ROOT_DIR / "figures"

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


NAMES = {
    "bm25": "BM25",
    "dense": "Dense",
    "hybrid": "Hybrid",
    "always_verify": "Always verify",
    "confidence": "Confidence",
    "disagreement": "Disagreement",
    "combined": "Combined",
    "random_routing": "Random",
    "majority_class": "Majority",
}


COLORS = {
    "confidence": "#0072B2",
    "disagreement": "#D55E00",
    "combined": "#009E73",
}


plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})


def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"{name}.png",
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES_DIR / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {name}")


def retrieval_figure():

    train = pd.read_csv(
        RESULTS_DIR
        / "retrieval_summary_train.csv"
    ).set_index("method")

    dev = pd.read_csv(
        RESULTS_DIR
        / "retrieval_summary_dev.csv"
    ).set_index("method")

    methods = [
        "BM25", "Dense", "Hybrid"
    ]

    x = np.arange(len(methods))

    width = 0.34

    fig, ax = plt.subplots(
        figsize=(7, 4.5)
    )

    first = ax.bar(
        x - width / 2,
        train.loc[
            methods, "recall_at_5"
        ] * 100,
        width,
        label="Development",
        color="#0072B2"
    )

    second = ax.bar(
        x + width / 2,
        dev.loc[
            methods, "recall_at_5"
        ] * 100,
        width,
        label="Held-out",
        color="#E69F00"
    )

    ax.bar_label(
        first, fmt="%.1f", padding=3
    )

    ax.bar_label(
        second, fmt="%.1f", padding=3
    )

    ax.set_xticks(x, methods)

    ax.set_ylabel("Recall@5 (%)")

    ax.set_ylim(0, 105)

    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=2, frameon=False)

    save_figure(
        fig, "figure_1_retrieval_recall"
    )


def classification_figure():

    df = pd.read_csv(
        RESULTS_DIR
        / "final_experiment_results.csv"
    )

    names = df["method"].map(NAMES)

    x = np.arange(len(df))

    width = 0.36

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    ax.bar(
        x - width / 2,
        df["accuracy"] * 100,
        width,
        label="Accuracy",
        color="#0072B2"
    )

    ax.bar(
        x + width / 2,
        df["macro_f1"] * 100,
        width,
        label="Macro F1",
        color="#009E73"
    )

    ax.set_xticks(
        x, names,
        rotation=30,
        ha="right"
    )

    ax.set_ylabel("Score (%)")

    ax.set_ylim(0, 60)

    ax.legend(frameon=False)

    save_figure(
        fig,
        "figure_2_classification_performance"
    )


def budget_figure():

    df = pd.read_csv(
        RESULTS_DIR
        / "final_budget_comparison.csv"
    )

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    for method, group in df.groupby(
        "strategy"
    ):

        group = group.sort_values(
            "target_budget"
        )

        ax.plot(
            group["target_budget"] * 100,
            group["macro_f1"] * 100,
            marker="o",
            linewidth=2,
            label=NAMES[method],
            color=COLORS[method]
        )

    ax.set_xlabel(
        "Verification budget (%)"
    )

    ax.set_ylabel("Macro F1 (%)")

    ax.legend(frameon=False)

    ax.grid(alpha=0.2)

    save_figure(
        fig, "figure_3_budget_comparison"
    )


def efficiency_figure():

    df = pd.read_csv(
        RESULTS_DIR
        / "final_budget_comparison.csv"
    )

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    for method, group in df.groupby(
        "strategy"
    ):

        group = group.sort_values(
            "average_nli_pairs"
        )

        ax.plot(
            group["average_nli_pairs"],
            group["macro_f1"] * 100,
            marker="o",
            linewidth=2,
            label=NAMES[method],
            color=COLORS[method]
        )

    ax.set_xlabel(
        "Average NLI pairs per claim"
    )

    ax.set_ylabel("Macro F1 (%)")

    ax.legend(frameon=False)

    ax.grid(alpha=0.2)

    save_figure(
        fig,
        "figure_4_efficiency_tradeoff"
    )


def auc_figure():

    df = pd.read_csv(
        RESULTS_DIR
        / "final_error_detection.csv"
    )

    fig, ax = plt.subplots(
        figsize=(6, 4)
    )

    bars = ax.bar(
        df["strategy"].map(NAMES),
        df["error_detection_auc"],
        color=[
            COLORS[method]
            for method in df["strategy"]
        ]
    )

    ax.axhline(
        0.5,
        linestyle="--",
        color="black",
        label="Chance level"
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=4
    )

    ax.set_ylabel("AUROC")

    ax.set_ylim(0, 1)

    ax.legend(frameon=False)

    save_figure(
        fig, "figure_5_error_detection"
    )


def confidence_interval_figure():

    df = pd.read_csv(
        RESULTS_DIR
        / "statistical_confidence_intervals.csv"
    ).sort_values("macro_f1")

    values = df["macro_f1"].to_numpy()

    lower = df[
        "f1_ci_lower"
    ].to_numpy()

    upper = df[
        "f1_ci_upper"
    ].to_numpy()

    errors = np.maximum(
        0,
        np.array([
            values - lower,
            upper - values
        ])
    )

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    ax.errorbar(
        values,
        df["method"].map(NAMES),
        xerr=errors,
        fmt="o",
        capsize=4,
        color="#0072B2"
    )

    ax.set_xlabel(
        "Macro F1 with 95% bootstrap CI"
    )

    ax.grid(
        axis="x", alpha=0.2
    )

    save_figure(
        fig,
        "figure_6_confidence_intervals"
    )


def confusion_figure(method):

    df = pd.read_csv(
        RESULTS_DIR
        / f"confusion_matrix_{method}.csv",
        index_col=0
    )

    matrix = df.to_numpy()

    fig, ax = plt.subplots(
        figsize=(5.5, 4.5)
    )

    image = ax.imshow(
        matrix,
        cmap="Blues"
    )

    short_labels = [
        "Supports",
        "Refutes",
        "No information"
    ]

    ax.set_xticks(
        range(3),
        short_labels,
        rotation=25,
        ha="right"
    )

    ax.set_yticks(
        range(3),
        short_labels
    )

    for i in range(3):

        for j in range(3):

            ax.text(
                j, i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[i, j]
                    > matrix.max() / 2
                    else "black"
                )
            )

    ax.set_xlabel("Predicted label")

    ax.set_ylabel("Gold label")

    ax.set_title(NAMES[method])

    fig.colorbar(image, ax=ax)

    save_figure(
        fig,
        f"confusion_matrix_{method}"
    )


def main():

    retrieval_figure()

    classification_figure()

    budget_figure()

    efficiency_figure()

    auc_figure()

    confidence_interval_figure()

    for method in [
        "hybrid",
        "always_verify",
        "combined"
    ]:

        confusion_figure(method)

    print("\nAll research figures generated.")

    print(
        f"Output directory: {FIGURES_DIR}"
    )


if __name__ == "__main__":
    main()
