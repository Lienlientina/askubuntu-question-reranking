
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from features import FEATURES
from evaluation import evaluate


# ==============================
# 1. File paths and settings
# ==============================

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODEL_DIR = ROOT / "trained_models"

SEED = 42


# ==============================
# 2. Hyperparameter settings
# ==============================

PARAMETERS = {
    "svm": {
        "C": [0.01, 0.1, 1, 10],
        "class_weight": [None, "balanced"]
    },

    "knn": {
        "n_neighbors": [3, 5, 10, 20, 50],
        "weights": ["uniform", "distance"]
    },

    "decision_tree": {
        "max_depth": [3, 5, 10, None],
        "min_samples_leaf": [1, 5, 20]
    },

    "random_forest": {
        "n_estimators": [50, 100, 200],
        "max_depth": [5, 10, None],
        "min_samples_leaf": [1, 5]
    }
}


# ==============================
# 3. Create classifiers
# ==============================

def create_model(name, params):

    # Linear SVM
    if name == "svm":
        return make_pipeline(
            StandardScaler(),
            LinearSVC(
                dual=False,
                random_state=SEED,
                max_iter=10000,
                **params
            )
        )

    # k-Nearest Neighbors
    elif name == "knn":
        return make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(
                algorithm="kd_tree",
                n_jobs=-1,
                **params
            )
        )

    # Decision Tree
    elif name == "decision_tree":
        return DecisionTreeClassifier(
            random_state=SEED,
            **params
        )

    # Random Forest
    elif name == "random_forest":
        return RandomForestClassifier(
            random_state=SEED,
            n_jobs=-1,
            **params
        )

    else:
        raise ValueError(f"Unknown model: {name}")


# ==============================
# 4. Predict relevance scores
# ==============================

def predict_scores(model, X, name):

    if name == "svm":
        return model.decision_function(X)

    else:
        positive_index = list(model.classes_).index(1)
        return model.predict_proba(X)[:, positive_index]


# ==============================
# 5. Train and tune one model
# ==============================

def train_model(name, X_train, y_train, X_dev, dev_pairs):

    print("\n" + "=" * 60)
    print(f"Training model: {name}")
    print("=" * 60)

    best_key = (-1, -1)
    best_model = None
    best_params = None
    best_metrics = None
    best_rankings = None
    best_queries = None

    trials = []

    # Generate all parameter combinations
    param_grid = list(ParameterGrid(PARAMETERS[name]))

    print(f"Total parameter combinations: {len(param_grid)}")

    for i, params in enumerate(param_grid, start=1):

        # Create model
        model = create_model(name, params)

        # Train model using training dataset
        model.fit(X_train, y_train)

        # Predict relevance scores on dev dataset
        scores = predict_scores(model, X_dev, name)

        # Evaluate ranking results
        rankings, queries, metrics = evaluate(
            dev_pairs,
            scores
        )

        # Store current experiment result
        trials.append({
            "params": json.dumps(params),
            **metrics
        })

        print(f"\nExperiment {i}/{len(param_grid)}")
        print(f"Parameters: {params}")
        print(
            f"Hit@3: {metrics['hit_at_3']:.2%}"
        )
        print(
            f"MRR: {metrics['mrr']:.6f}"
        )

        # Select by Hit@3 first, then MRR
        key = (
            metrics["hits"],
            metrics["mrr"]
        )

        if key > best_key:

            best_key = key
            best_model = model
            best_params = params
            best_metrics = metrics
            best_rankings = rankings
            best_queries = queries

    # ==============================
    # Save all experiment results
    # ==============================

    tuning_results = pd.DataFrame(trials)

    tuning_results.to_csv(
        RESULTS / f"dev_{name}_tuning.csv",
        index=False
    )

    # Save best model rankings
    best_rankings.to_csv(
        RESULTS / f"dev_{name}_rankings.csv",
        index=False
    )

    # Save best model query results
    best_queries.to_csv(
        RESULTS / f"dev_{name}_queries.csv",
        index=False
    )

    # Save trained model
    joblib.dump(
        best_model,
        MODEL_DIR / f"{name}.joblib"
    )

    # Save best parameters and metrics
    summary = {
        "model": name,
        "params": best_params,
        **best_metrics
    }

    with open(
        RESULTS / f"dev_{name}_best.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2)

    # Print best model result
    print("\n" + "-" * 60)
    print(f"Best model: {name}")
    print(f"Best parameters: {best_params}")
    print(f"Hit@3: {best_metrics['hit_at_3']:.2%}")
    print(f"MRR: {best_metrics['mrr']:.6f}")
    print("-" * 60)

    return summary


# ==============================
# 6. Main function
# ==============================

def main():

    # Choose which model to train
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=[
            "all",
            "svm",
            "knn",
            "decision_tree",
            "random_forest"
        ],
        default="all"
    )

    args = parser.parse_args()

    # Create output directories
    RESULTS.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    # ==============================
    # Load datasets
    # ==============================

    print("Loading datasets...")

    train = pd.read_csv(
        DATA / "train_features.csv"
    )

    dev = pd.read_csv(
        DATA / "dev_features.csv"
    )

    dev_pairs = pd.read_csv(
        DATA / "dev_pairs.csv"
    )

    # Check feature and pair alignment
    ids = ["query_id", "candidate_id", "label"]

    if not dev[ids].equals(dev_pairs[ids]):
        raise ValueError(
            "dev_features.csv and dev_pairs.csv "
            "are not aligned"
        )

    # Check binary training labels
    if set(train["label"].unique()) != {0, 1}:
        raise ValueError(
            "Training labels must contain both 0 and 1"
        )

    # ==============================
    # Extract features and labels
    # ==============================

    X_train = train[FEATURES].to_numpy()
    y_train = train["label"].to_numpy()

    X_dev = dev[FEATURES].to_numpy()

    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_dev shape: {X_dev.shape}")

    # ==============================
    # Evaluate BM25 baseline
    # ==============================

    print("\nEvaluating BM25 baseline...")

    _, _, bm25_metrics = evaluate(
        dev_pairs,
        dev_pairs["bm25_score"]
    )

    print(f"BM25 Hit@3: {bm25_metrics['hit_at_3']:.2%}")
    print(f"BM25 MRR: {bm25_metrics['mrr']:.6f}")

    # ==============================
    # Select models to train
    # ==============================

    if args.model == "all":

        model_names = [
            "svm",
            "knn",
            "decision_tree",
            "random_forest"
        ]

    else:
        model_names = [args.model]

    # ==============================
    # Train selected models
    # ==============================

    for name in model_names:

        train_model(
            name,
            X_train,
            y_train,
            X_dev,
            dev_pairs
        )

    # ==============================
    # Collect all model results
    # ==============================

    summaries = [
        {
            "model": "bm25",
            "params": {},
            **bm25_metrics
        }
    ]

    # Load existing best results
    for name in PARAMETERS:

        path = RESULTS / f"dev_{name}_best.json"

        if path.exists():

            with open(path, "r", encoding="utf-8") as file:
                summary = json.load(file)

            summaries.append(summary)

    # Create final comparison table
    summary_df = pd.DataFrame(summaries)

    summary_df["params"] = summary_df["params"].map(
        json.dumps
    )

    # Save comparison results
    summary_df.to_csv(
        RESULTS / "dev_model_summary.csv",
        index=False
    )

    # ==============================
    # Print final results
    # ==============================

    print("\n" + "=" * 60)
    print("Final Dev Dataset Results")
    print("=" * 60)

    print(
        summary_df[
            [
                "model",
                "hits",
                "evaluated",
                "hit_at_3",
                "mrr"
            ]
        ].to_string(index=False)
    )

    print("\nTraining completed.")

    print(f"Results saved in: {RESULTS}")
    print(f"Models saved in: {MODEL_DIR}")


if __name__ == "__main__":
    main()
