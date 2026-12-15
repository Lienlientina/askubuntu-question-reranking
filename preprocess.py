"""Prepare Ask Ubuntu pairs. Run with python preprocess.py."""
from pathlib import Path
import json
import random

import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
RAW = DATA / "raw"
OUT = DATA / "processed"
SEED = 42
RATIO = 5


def read_questions():
    # Quotation marks and strings like "NA" belong to the original text.
    frame = pd.read_csv(
        RAW / "text_tokenized.txt.gz", sep="\t", quoting=3, keep_default_na=False,
        names=["question_id", "title", "body"], dtype={"question_id": int, "title": str, "body": str},
    ).set_index("question_id", verify_integrity=True)
    if frame.title.str.strip().eq("").any():
        raise ValueError("Missing title")
    frame.loc[frame.body.str.strip().eq(""), "body"] = ""
    return frame


def read_pairs(split, ids):
    train = split == "train"
    filename = "train_random.txt" if train else f"{split}.txt"
    rng = random.Random(SEED)
    seen, rows, stats = set(), [], {}
    if train:
        stats.update(raw_negatives=0, duplicate_negatives=0, self_negatives=0,
                     conflicting_negatives=0, capped_queries=0)
    with (RAW / filename).open(encoding="utf-8") as source:
        for line in source:
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != (3 if train else 4):
                raise ValueError(f"Invalid columns in {filename}")
            q = int(fields[0])
            positives = set(map(int, fields[1].split()))
            candidates = list(map(int, fields[2].split()))
            unique = set(candidates)
            if q in seen or q not in ids or not (positives | unique) <= ids:
                raise ValueError(f"{split} query {q} repeated or references unknown IDs")
            seen.add(q)
            if train:
                positives.discard(q)
                if not positives:
                    raise ValueError(f"No training positive for {q}")
                stats["raw_negatives"] += len(candidates)
                stats["duplicate_negatives"] += len(candidates) - len(unique)
                stats["self_negatives"] += int(q in unique)
                stats["conflicting_negatives"] += len(unique & positives)
                pool = sorted(unique - positives - {q})
                target = RATIO * len(positives)
                stats["capped_queries"] += int(len(pool) < target)
                negatives = rng.sample(pool, min(target, len(pool)))
                rows.extend((q, c, 1) for c in sorted(positives))
                rows.extend((q, c, 0) for c in negatives)
            else:
                scores = fields[3].split()
                if len(unique) != len(candidates) or q in unique or not positives <= unique:
                    raise ValueError(f"Invalid candidates for {q}")
                for pos, (c, score) in enumerate(zip(candidates, scores, strict=True), 1):
                    if not -float("inf") < float(score) < float("inf"):
                        raise ValueError(f"Invalid score for {q}")
                    rows.append((q, c, int(c in positives), pos, float(score)))

    columns = ["query_id", "candidate_id", "label"]
    if not train:
        columns.extend(["candidate_position", "bm25_score"])
    pairs = pd.DataFrame(rows, columns=columns)
    counts = pairs.groupby("query_id").label
    stats.update(queries=len(seen), pairs=len(pairs), positives=int(pairs.label.sum()),
                 negatives=int((pairs.label == 0).sum()), zero_positive=int((counts.sum() == 0).sum()),
                 min_pairs=int(counts.size().min()), max_pairs=int(counts.size().max()))
    return pairs, stats


def main():
    questions = read_questions()
    ids = set(questions.index)
    stats = dict(questions=len(ids), empty_body=int(questions.body.eq("").sum()),
                 seed=SEED, max_negatives_per_positive=RATIO)
    frames = {}
    seen = set()
    for split in ("train", "dev", "test"):
        frame, stats[split] = read_pairs(split, ids)
        queries = set(frame.query_id)
        if seen & queries:
            raise ValueError("Query ID shared across splits")
        seen.update(queries)
        frames[split] = frame

    OUT.mkdir(exist_ok=True)
    questions.to_csv(OUT / "questions.csv")
    for split, frame in frames.items():
        frame.to_csv(OUT / f"{split}_pairs.csv", index=False)
    report = json.dumps(stats, indent=2)
    (OUT / "statistics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
