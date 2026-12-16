"""Create three report-ready charts from the experiment CSV files."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

MODELS = ["bm25", "svm", "knn", "decision_tree", "random_forest"]
NAMES = ["BM25", "Linear SVM", "k-NN", "Decision Tree", "Random Forest"]


def plot_performance(dev, test, metric, title, ylabel, filename):
    x = np.arange(len(MODELS))
    width = 0.35

    # Convert Hit@3 from a fraction to a percentage.
    if metric == "hit_at_3":
        dev_values = dev[metric].to_numpy() * 100
        test_values = test[metric].to_numpy() * 100
        label_format = "%.2f%%"
        ymax = 100
    else:
        dev_values = dev[metric].to_numpy()
        test_values = test[metric].to_numpy()
        label_format = "%.3f"
        ymax = 1

    fig, ax = plt.subplots(figsize=(10, 5.5))

    bars1 = ax.bar(x - width / 2, dev_values, width,
                   label=f"Dev ({int(dev['evaluated'].iloc[0])} queries)", color="#4C78A8")
    bars2 = ax.bar(x + width / 2, test_values, width,
                   label=f"Test ({int(test['evaluated'].iloc[0])} queries)", color="#F28E2B")

    ax.bar_label(bars1, fmt=label_format, padding=3, fontsize=9)
    ax.bar_label(bars2, fmt=label_format, padding=3, fontsize=9)

    ax.set_title(title, fontsize=15)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(NAMES)
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=2, frameon=False)

    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_query_changes(cases):
    x = np.arange(len(MODELS) - 1)
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    improved = ax.bar(x - width / 2, cases["improved"], width,
                      label="Improved (miss to hit)", color="#27966D")
    worsened = ax.bar(x + width / 2, cases["worsened"], width,
                      label="Worsened (hit to miss)", color="#D65A51")

    ax.bar_label(improved, fmt="%d", padding=3)
    ax.bar_label(worsened, fmt="%d", padding=3)

    ax.set_title("Top-3 Hit Changes Compared with BM25 (Test)", fontsize=14)
    ax.set_ylabel("Number of queries")
    ax.set_xticks(x)
    ax.set_xticklabels(NAMES[1:])
    max_count = cases[["improved", "worsened"]].max().max()
    ax.set_ylim(0, max(5, max_count * 1.25))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=2, frameon=False)

    fig.tight_layout()
    fig.savefig(FIGURES / "query_changes.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)

    # Read CSVs and enforce the same model order in every chart.
    dev = pd.read_csv(RESULTS / "dev_model_summary.csv").set_index("model").loc[MODELS]
    test = pd.read_csv(RESULTS / "test_model_summary.csv").set_index("model").loc[MODELS]
    cases = pd.read_csv(RESULTS / "test_case_summary.csv").set_index("model").loc[MODELS[1:]]

    # Figure 1: Hit@3 comparison
    plot_performance(
        dev, test, "hit_at_3",
        "Hit@3 Comparison", "Hit@3 (%)", "hit_at_3.png"
    )

    # Figure 2: MRR comparison
    plot_performance(
        dev, test, "mrr",
        "Mean Reciprocal Rank (MRR) Comparison", "MRR", "mrr.png"
    )

    # Figure 3: Improved and worsened queries
    plot_query_changes(cases)

    print("Charts saved successfully:")
    for filename in ["hit_at_3.png", "mrr.png", "query_changes.png"]:
        print(FIGURES / filename)


if __name__ == "__main__":
    main()
