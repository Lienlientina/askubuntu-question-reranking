"""Evaluate ranked candidates. Running this file evaluates only dev BM25."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def evaluate(pairs, scores):
    """Take one score per input row, in order. Return rankings, queries and metrics."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(pairs),) or not np.isfinite(scores).all():
        raise ValueError("Supply one finite score per candidate in input order")
    if pairs.empty or not pairs.label.isin([0, 1]).all():
        raise ValueError("Expected nonempty pairs with binary labels")
    ids = ["query_id", "candidate_id"]
    ranked = pairs[ids + ["label"]].copy()
    for key in ids:
        ranked[key] = pd.to_numeric(ranked[key], errors="raise")
    if ranked[ids].isna().any().any() or ranked.duplicated(ids).any():
        raise ValueError("Missing IDs or duplicate query-candidate pairs")

    ranked["score"] = scores
    ranked["_order"] = ranked.groupby("query_id", sort=False).ngroup()
    ranked = ranked.sort_values(
        ["_order", "score", "candidate_id"], ascending=[True, False, True]
    ).drop(columns="_order").reset_index(drop=True)
    groups = ranked.groupby("query_id", sort=False)
    ranked["rank"] = groups.cumcount() + 1
    queries = groups.label.agg(candidates="size", positives="sum")
    first = ranked.loc[ranked.label == 1].groupby("query_id")["rank"].min()
    queries["first_relevant_rank"] = first.reindex(queries.index).astype("Int64")
    queries["hit_at_3"] = (queries.first_relevant_rank <= 3).astype("Int64")
    queries["reciprocal_rank"] = 1 / queries.first_relevant_rank

    # Keep excluded queries visible in the CSV with blank metrics.
    valid = queries.dropna(subset=["first_relevant_rank"])
    if valid.empty:
        raise ValueError("No query has a relevant candidate")
    metrics = {
        "queries": len(queries),
        "excluded": len(queries) - len(valid),
        "evaluated": len(valid),
        "hits": int(valid.hit_at_3.sum()),
        "hit_at_3": float(valid.hit_at_3.mean()),
        "mrr": float(valid.reciprocal_rank.mean()),
    }
    return ranked, queries.reset_index(), metrics


def main():
    pairs = pd.read_csv(ROOT / "data" / "processed" / "dev_pairs.csv")
    ranked, queries, m = evaluate(pairs, pairs.bm25_score)
    RESULTS.mkdir(exist_ok=True)
    ranked.to_csv(RESULTS / "dev_bm25_rankings.csv", index=False)
    queries.to_csv(RESULTS / "dev_bm25_queries.csv", index=False)
    print(f"Dev BM25 | {m['queries']} queries | {m['excluded']} excluded")
    print(f"Hit@3 = {m['hits']}/{m['evaluated']} ({m['hit_at_3']:.2%})")
    print(f"MRR = {m['mrr']:.6f}")
    print("First three candidates for the first query:")
    print(ranked.loc[ranked.query_id == ranked.query_id.iloc[0]].head(3).to_string(index=False))
    print(f"CSVs saved in {RESULTS}")


if __name__ == "__main__":
    main()
