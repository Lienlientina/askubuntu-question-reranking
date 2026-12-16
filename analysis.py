"""Compare frozen test rankings with BM25; export query changes and examples."""
from pathlib import Path

import pandas as pd
from features import FEATURES

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODELS = ["svm", "knn", "decision_tree", "random_forest"]


def compare_queries(model_name, baseline):
    model = pd.read_csv(RESULTS / f"test_{model_name}_queries.csv")
    columns = ["query_id", "candidates", "positives",
               "first_relevant_rank", "hit_at_3", "reciprocal_rank"]

    merged = baseline[columns].merge(
        model[columns], on="query_id", how="outer",
        suffixes=("_bm25", "_model"), validate="one_to_one",
        indicator=True
    )

    if (not merged["_merge"].eq("both").all()
            or not merged["candidates_bm25"].eq(merged["candidates_model"]).all()
            or not merged["positives_bm25"].eq(merged["positives_model"]).all()):
        raise ValueError(f"Inconsistent test queries for {model_name}")

    # Queries without positive candidates are excluded for both methods.
    valid = merged.loc[merged["positives_bm25"] > 0].copy()
    rank_cols = ["first_relevant_rank_bm25", "first_relevant_rank_model"]
    hit_cols = ["hit_at_3_bm25", "hit_at_3_model"]

    if valid[rank_cols + hit_cols].isna().any().any():
        raise ValueError(f"Missing valid-query metrics for {model_name}")

    valid["hit_change"] = valid["hit_at_3_model"] - valid["hit_at_3_bm25"]
    valid["rank_change"] = (
        valid["first_relevant_rank_bm25"] - valid["first_relevant_rank_model"]
    )
    valid["rr_change"] = (
        valid["reciprocal_rank_model"] - valid["reciprocal_rank_bm25"]
    )

    valid["outcome"] = valid["hit_change"].map({
        1: "improved", -1: "worsened", 0: "unchanged"
    })
    valid["model"] = model_name
    return valid.drop(columns="_merge")


def show_examples(comparison, model_name, bm25_rankings, titles, features):
    model_rankings = pd.read_csv(
        RESULTS / f"test_{model_name}_rankings.csv"
    )
    examples = []

    for outcome in ["improved", "worsened"]:
        cases = comparison.loc[comparison["outcome"] == outcome]

        # Use the first three query IDs for a reproducible example choice.
        cases = cases.sort_values("query_id").head(3)

        for row in cases.itertuples(index=False):
            query_id = row.query_id

            for method, rankings in [
                ("bm25", bm25_rankings), (model_name, model_rankings)
            ]:
                group = rankings.loc[rankings["query_id"] == query_id].sort_values("rank")
                top3 = group.head(3)
                first_positive = group.loc[group["label"] == 1].head(1)
                selected = pd.concat([top3, first_positive]).drop_duplicates("candidate_id")
                selected = selected.copy()
                selected["comparison_model"] = model_name
                selected["outcome"] = outcome
                selected["method"] = method
                selected["query_title"] = selected["query_id"].map(titles)
                selected["candidate_title"] = selected["candidate_id"].map(titles)
                examples.append(selected)

    if not examples:
        return pd.DataFrame()

    return pd.concat(examples, ignore_index=True).merge(
        features, on=["query_id", "candidate_id", "label"],
        how="left", validate="many_to_one"
    )


def main():
    baseline = pd.read_csv(RESULTS / "test_bm25_queries.csv")
    bm25_rankings = pd.read_csv(RESULTS / "test_bm25_rankings.csv")

    titles = pd.read_csv(
        DATA / "questions.csv", usecols=["question_id", "title"],
        keep_default_na=False
    ).set_index("question_id")["title"]

    features = pd.read_csv(DATA / "test_features.csv")[
        ["query_id", "candidate_id", "label"] + FEATURES
    ]

    summaries, comparisons, examples = [], [], []

    for name in MODELS:
        comparison = compare_queries(name, baseline)
        comparisons.append(comparison)

        improved = int((comparison["hit_change"] == 1).sum())
        worsened = int((comparison["hit_change"] == -1).sum())
        unchanged = int((comparison["hit_change"] == 0).sum())

        summaries.append({
            "model": name,
            "evaluated": len(comparison),
            "improved": improved,
            "worsened": worsened,
            "unchanged": unchanged,
            "net_hits": improved - worsened,
            "hit_at_3_change_pp": 100 * comparison["hit_change"].mean(),
            "mrr_change": comparison["rr_change"].mean()
        })

        example = show_examples(
            comparison, name, bm25_rankings, titles, features
        )
        if not example.empty:
            examples.append(example)

    summary = pd.DataFrame(summaries)
    summary.to_csv(RESULTS / "test_case_summary.csv", index=False)

    pd.concat(comparisons, ignore_index=True).to_csv(
        RESULTS / "test_query_comparison.csv", index=False
    )

    example_columns = [
        "comparison_model", "outcome", "method", "query_id", "query_title",
        "rank", "candidate_id", "candidate_title", "label", "score", *FEATURES
    ]
    example_results = (
        pd.concat(examples, ignore_index=True)[example_columns]
        if examples else pd.DataFrame(columns=example_columns)
    )
    example_results.to_csv(RESULTS / "test_case_examples.csv", index=False)

    print("Top-three hit changes compared with BM25:")
    print(summary.to_string(index=False))
    print("\nSaved query comparisons and example rankings to results/")


if __name__ == "__main__":
    main()
