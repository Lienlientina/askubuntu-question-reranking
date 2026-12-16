"""Evaluate the four frozen classifiers and BM25 on the test dataset."""
from pathlib import Path
import joblib
import pandas as pd

from features import FEATURES
from evaluation import evaluate
from train import predict_scores

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODEL_DIR = ROOT / "trained_models"

MODELS = ["svm", "knn", "decision_tree", "random_forest"]


def save_results(name, pairs, scores):
    rankings, queries, metrics = evaluate(pairs, scores)

    rankings.to_csv(
        RESULTS / f"test_{name}_rankings.csv", index=False
    )
    queries.to_csv(
        RESULTS / f"test_{name}_queries.csv", index=False
    )

    print(f"{name}:")
    print(f"Hit@3 = {metrics['hits']}/{metrics['evaluated']} "
          f"({metrics['hit_at_3']:.2%})")
    print(f"MRR = {metrics['mrr']:.6f}\n")

    return {"model": name, **metrics}


def main():
    RESULTS.mkdir(exist_ok=True)

    # Load the test features and original candidate pairs.
    test = pd.read_csv(DATA / "test_features.csv")
    test_pairs = pd.read_csv(DATA / "test_pairs.csv")

    ids = ["query_id", "candidate_id", "label"]
    if not test[ids].equals(test_pairs[ids]):
        raise ValueError("test_features.csv and test_pairs.csv are not aligned")

    if not test_pairs.groupby("query_id").size().eq(20).all():
        raise ValueError("Expected exactly 20 candidates per test query")

    X_test = test[FEATURES].to_numpy()
    print(f"X_test shape: {X_test.shape}\n")

    # Verify all saved models are available before running the test.
    for name in MODELS:
        if not (MODEL_DIR / f"{name}.joblib").is_file():
            raise FileNotFoundError(f"Missing trained model: {name}.joblib")

    # Test BM25 on the same original candidates.
    summaries = [
        save_results("bm25", test_pairs, test_pairs["bm25_score"])
    ]

    # Load frozen classifiers. No fit() or parameter search on test.
    for name in MODELS:
        model = joblib.load(MODEL_DIR / f"{name}.joblib")
        scores = predict_scores(model, X_test, name)
        summaries.append(save_results(name, test_pairs, scores))

    # Save one comparison table.
    summary = pd.DataFrame(summaries)
    summary.to_csv(RESULTS / "test_model_summary.csv", index=False)

    print("Final Test Dataset Results")
    print(summary[["model", "hits", "evaluated", "hit_at_3", "mrr"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
